"""Organizations and memberships (admins own many orgs; employees belong to exactly one)."""
import re
import uuid
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from kanun_mitra.db.models import MemberRole, Organization, OrganizationMember, User, UserRole
from kanun_mitra.services.audit import log_event
from kanun_mitra.services.guards import require_manager
from kanun_mitra.services.errors import Conflict, NotFound, ValidationError


@dataclass(frozen=True)
class OrgInfo:
    id: uuid.UUID
    name: str
    slug: str
    is_active: bool


@dataclass(frozen=True)
class MemberInfo:
    user_id: uuid.UUID
    username: str
    member_role: MemberRole


def _info(o: Organization) -> OrgInfo:
    return OrgInfo(o.id, o.name, o.slug, o.is_active)


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:100] or "org"


def _get(session: Session, org_id: uuid.UUID) -> Organization:
    org = session.get(Organization, org_id)
    if org is None:
        raise NotFound("Organization not found.")
    return org


def _get_user(session: Session, user_id: uuid.UUID) -> User:
    user = session.get(User, user_id)
    if user is None:
        raise NotFound("User not found.")
    return user


# ---------------- Organizations ----------------
def create_org(session: Session, name: str, *, slug: Optional[str] = None, actor_id: Optional[uuid.UUID] = None) -> OrgInfo:
    require_manager(session, actor_id)
    name = name.strip()
    if not 2 <= len(name) <= 200:
        raise ValidationError("Organization name must be 2-200 characters.")
    slug = slugify(slug or name)
    if session.scalar(select(Organization).where((func.lower(Organization.name) == name.lower()) | (Organization.slug == slug))):
        raise Conflict(f"An organization named '{name}' (or slug '{slug}') already exists.")
    org = Organization(name=name, slug=slug)
    session.add(org)
    session.flush()
    log_event(session, "org.create", actor_id=actor_id, target_type="organization", target_id=org.id,
              details={"name": name, "slug": slug})
    return _info(org)


def rename_org(session: Session, org_id: uuid.UUID, name: str, *, actor_id: Optional[uuid.UUID] = None) -> OrgInfo:
    require_manager(session, actor_id)
    name = name.strip()
    if not 2 <= len(name) <= 200:
        raise ValidationError("Organization name must be 2-200 characters.")
    org = _get(session, org_id)
    clash = session.scalar(select(Organization).where(func.lower(Organization.name) == name.lower(), Organization.id != org_id))
    if clash:
        raise Conflict(f"An organization named '{name}' already exists.")
    old = org.name
    org.name = name
    log_event(session, "org.rename", actor_id=actor_id, target_type="organization", target_id=org_id,
              details={"from": old, "to": name})
    return _info(org)


def set_org_active(session: Session, org_id: uuid.UUID, active: bool, *, actor_id: Optional[uuid.UUID] = None) -> OrgInfo:
    require_manager(session, actor_id)
    org = _get(session, org_id)
    org.is_active = active
    log_event(session, "org.activate" if active else "org.deactivate", actor_id=actor_id,
              target_type="organization", target_id=org_id)
    return _info(org)


def get_org(session: Session, org_id: uuid.UUID) -> OrgInfo:
    return _info(_get(session, org_id))


def get_org_by_slug(session: Session, slug: str) -> OrgInfo:
    org = session.scalar(select(Organization).where(Organization.slug == slug))
    if org is None:
        raise NotFound(f"Organization '{slug}' not found.")
    return _info(org)


def list_orgs(session: Session, *, include_inactive: bool = False) -> list[OrgInfo]:
    stmt = select(Organization).order_by(func.lower(Organization.name))
    if not include_inactive:
        stmt = stmt.where(Organization.is_active.is_(True))
    return [_info(o) for o in session.scalars(stmt)]


# ---------------- Memberships ----------------
def list_members(session: Session, org_id: uuid.UUID) -> list[MemberInfo]:
    rows = session.execute(
        select(OrganizationMember.user_id, User.username, OrganizationMember.member_role)
        .join(User, User.id == OrganizationMember.user_id)
        .where(OrganizationMember.organization_id == org_id)
        .order_by(OrganizationMember.member_role, func.lower(User.username))
    ).all()
    return [MemberInfo(uid, name, role) for uid, name, role in rows]


def add_owner(session: Session, org_id: uuid.UUID, user_id: uuid.UUID, *, actor_id: Optional[uuid.UUID] = None) -> None:
    require_manager(session, actor_id)
    _get(session, org_id)
    user = _get_user(session, user_id)
    if user.role != UserRole.ADMIN:
        raise ValidationError("Only admin users can own organizations.")
    if session.get(OrganizationMember, (org_id, user_id)) is None:
        session.add(OrganizationMember(organization_id=org_id, user_id=user_id, member_role=MemberRole.OWNER))
        log_event(session, "org.owner_add", actor_id=actor_id, target_type="organization", target_id=org_id,
                  details={"user_id": str(user_id)})


def remove_owner(session: Session, org_id: uuid.UUID, user_id: uuid.UUID, *, actor_id: Optional[uuid.UUID] = None) -> None:
    require_manager(session, actor_id)
    result = session.execute(delete(OrganizationMember).where(
        OrganizationMember.organization_id == org_id,
        OrganizationMember.user_id == user_id,
        OrganizationMember.member_role == MemberRole.OWNER,
    ))
    if not result.rowcount:
        return
    log_event(session, "org.owner_remove", actor_id=actor_id, target_type="organization", target_id=org_id,
              details={"user_id": str(user_id)})


def set_employee_org(
    session: Session, user_id: uuid.UUID, org_id: Optional[uuid.UUID], *, actor_id: Optional[uuid.UUID] = None
) -> None:
    """Assign an employee to exactly one organization (None removes the assignment)."""
    require_manager(session, actor_id)
    user = _get_user(session, user_id)
    if user.role != UserRole.EMPLOYEE:
        raise ValidationError("Only employee users can be assigned as organization employees.")
    session.execute(delete(OrganizationMember).where(
        OrganizationMember.user_id == user_id, OrganizationMember.member_role == MemberRole.EMPLOYEE))
    if org_id is not None:
        _get(session, org_id)
        session.add(OrganizationMember(organization_id=org_id, user_id=user_id, member_role=MemberRole.EMPLOYEE))
    session.flush()
    log_event(session, "org.employee_assign", actor_id=actor_id, target_type="user", target_id=user_id,
              details={"organization_id": str(org_id) if org_id else None})


def orgs_for_member(session: Session, user_id: uuid.UUID, member_role: MemberRole, *, active_only: bool = True) -> list[OrgInfo]:
    stmt = (
        select(Organization)
        .join(OrganizationMember, OrganizationMember.organization_id == Organization.id)
        .where(OrganizationMember.user_id == user_id, OrganizationMember.member_role == member_role)
        .order_by(func.lower(Organization.name))
    )
    if active_only:
        stmt = stmt.where(Organization.is_active.is_(True))
    return [_info(o) for o in session.scalars(stmt)]
