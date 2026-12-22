"""User accounts: creation, authentication, roles, passwords, activation."""
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from kanun_mitra.auth.passwords import hash_password, validate_password, verify_password
from kanun_mitra.db.models import MemberRole, OrganizationMember, User, UserRole
from kanun_mitra.services.audit import log_event
from kanun_mitra.services.guards import require_manager
from kanun_mitra.services.errors import Conflict, NotFound, PermissionDenied, ValidationError

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")


@dataclass(frozen=True)
class UserInfo:
    id: uuid.UUID
    username: str
    role: UserRole
    is_active: bool
    last_login_at: Optional[datetime] = None
    created_at: Optional[datetime] = None

    def to_session(self) -> dict:
        """Serializable form stored in st.session_state['user']."""
        return {"id": str(self.id), "username": self.username, "role": self.role.value}


def _info(u: User) -> UserInfo:
    return UserInfo(u.id, u.username, u.role, u.is_active, u.last_login_at, u.created_at)


def _get(session: Session, user_id: uuid.UUID) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise NotFound("User not found.")
    return user


def _find_by_username(session: Session, username: str) -> Optional[User]:
    return session.scalar(select(User).where(func.lower(User.username) == username.strip().lower()))


def create_user(
    session: Session,
    username: str,
    password: str,
    role: UserRole | str,
    *,
    actor_id: Optional[uuid.UUID] = None,
) -> UserInfo:
    require_manager(session, actor_id)
    username = username.strip()
    if not USERNAME_RE.match(username):
        raise ValidationError("Username must be 3-64 characters: letters, digits, '_', '.', '-'.")
    try:
        role = UserRole(role)
        password_hash = hash_password(password)
    except ValueError as e:
        raise ValidationError(str(e)) from e
    if _find_by_username(session, username):
        raise Conflict(f"Username '{username}' is already taken.")

    user = User(username=username, password_hash=password_hash, role=role)
    session.add(user)
    session.flush()
    log_event(session, "user.create", actor_id=actor_id, target_type="user", target_id=user.id,
              details={"username": username, "role": role.value})
    return _info(user)


def authenticate(session: Session, username: str, password: str) -> Optional[UserInfo]:
    """Return the user if credentials are valid and the account is active; audit every attempt."""
    user = _find_by_username(session, username or "")
    ok = verify_password(password or "", user.password_hash if user else None)
    if not ok or not user.is_active:
        log_event(session, "auth.login_failed", actor_id=user.id if user else None,
                  details={"username": (username or "")[:64], "reason": "inactive" if ok else "bad_credentials"})
        return None
    user.last_login_at = datetime.now(timezone.utc)
    log_event(session, "auth.login", actor_id=user.id, target_type="user", target_id=user.id)
    return _info(user)


def get_user(session: Session, user_id: uuid.UUID) -> UserInfo:
    return _info(_get(session, user_id))


def list_users(session: Session, *, role: Optional[UserRole] = None, include_inactive: bool = True) -> list[UserInfo]:
    stmt = select(User).order_by(func.lower(User.username))
    if role is not None:
        stmt = stmt.where(User.role == role)
    if not include_inactive:
        stmt = stmt.where(User.is_active.is_(True))
    return [_info(u) for u in session.scalars(stmt)]


def set_role(session: Session, user_id: uuid.UUID, role: UserRole | str, *, actor_id: Optional[uuid.UUID] = None) -> UserInfo:
    """Change a user's role, removing memberships the new role can't hold."""
    require_manager(session, actor_id)
    role = UserRole(role)
    if actor_id is not None and actor_id == user_id:
        raise PermissionDenied("You can't change your own role.")
    user = _get(session, user_id)
    old = user.role
    user.role = role
    dropped_roles = [r for r, keep in ((MemberRole.OWNER, role == UserRole.ADMIN),
                                       (MemberRole.EMPLOYEE, role == UserRole.EMPLOYEE)) if not keep]
    removed = session.execute(
        delete(OrganizationMember)
        .where(OrganizationMember.user_id == user_id, OrganizationMember.member_role.in_(dropped_roles))
        .returning(OrganizationMember.organization_id, OrganizationMember.member_role)
    ).all()
    log_event(session, "user.role_change", actor_id=actor_id, target_type="user", target_id=user_id,
              details={"from": old.value, "to": role.value,
                       "removed_memberships": [{"organization_id": str(o), "member_role": r.value} for o, r in removed]})
    return _info(user)


def reset_password(session: Session, user_id: uuid.UUID, new_password: str, *, actor_id: Optional[uuid.UUID] = None) -> None:
    require_manager(session, actor_id)
    try:
        validate_password(new_password)
    except ValueError as e:
        raise ValidationError(str(e)) from e
    user = _get(session, user_id)
    user.password_hash = hash_password(new_password)
    from kanun_mitra.services import tokens  # sign out existing API sessions

    tokens.revoke_all(session, user_id)
    log_event(session, "user.password_reset", actor_id=actor_id, target_type="user", target_id=user_id)


def set_active(session: Session, user_id: uuid.UUID, active: bool, *, actor_id: Optional[uuid.UUID] = None) -> UserInfo:
    require_manager(session, actor_id)
    if actor_id is not None and actor_id == user_id and not active:
        raise PermissionDenied("You can't deactivate your own account.")
    user = _get(session, user_id)
    user.is_active = active
    if not active:
        from kanun_mitra.services import tokens

        tokens.revoke_all(session, user_id)
    log_event(session, "user.activate" if active else "user.deactivate", actor_id=actor_id,
              target_type="user", target_id=user_id)
    return _info(user)
