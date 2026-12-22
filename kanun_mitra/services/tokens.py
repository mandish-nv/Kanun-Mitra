"""Refresh tokens for the API: opaque random values, stored hashed, rotated on every use.

Reuse of an already-rotated (revoked) token means it was copied: the whole family is revoked,
logging out both the attacker and the legitimate client.
"""
import hashlib
import logging
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from kanun_mitra.config import settings
from kanun_mitra.db.models import RefreshToken, User
from kanun_mitra.services.audit import log_event
from kanun_mitra.services.errors import PermissionDenied


@dataclass
class IssuedToken:
    raw: str
    user_id: uuid.UUID
    expires_at: datetime


def _hash(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _create(session: Session, user_id: uuid.UUID, family_id: uuid.UUID) -> tuple[RefreshToken, str]:
    raw = secrets.token_urlsafe(48)
    row = RefreshToken(
        user_id=user_id,
        token_hash=_hash(raw),
        family_id=family_id,
        expires_at=_now() + timedelta(days=settings.JWT_REFRESH_DAYS),
    )
    session.add(row)
    session.flush()
    return row, raw


def issue_refresh(session: Session, user_id: uuid.UUID) -> IssuedToken:
    """Start a new token family (a login)."""
    row, raw = _create(session, user_id, uuid.uuid4())
    return IssuedToken(raw, user_id, row.expires_at)


def rotate(session: Session, raw: str) -> IssuedToken:
    """Exchange a valid refresh token for a new one. Raises PermissionDenied otherwise."""
    row = session.scalar(select(RefreshToken).where(RefreshToken.token_hash == _hash(raw or "")).with_for_update())
    if row is None:
        raise PermissionDenied("Invalid refresh token.")
    if row.revoked_at is not None:
        revoked = _revoke_family(session, row.family_id)
        log_event(session, "auth.refresh_reuse", actor_id=row.user_id, target_type="user", target_id=row.user_id,
                  details={"family_id": str(row.family_id), "revoked": revoked})
        logging.warning(f"Refresh token reuse detected for user {row.user_id}; family revoked.")
        raise PermissionDenied("Refresh token was already used; please log in again.")
    if row.expires_at <= _now():
        row.revoked_at = _now()
        raise PermissionDenied("Refresh token expired; please log in again.")
    user = session.get(User, row.user_id)
    if user is None or not user.is_active:
        _revoke_family(session, row.family_id)
        raise PermissionDenied("Account is inactive.")

    new_row, new_raw = _create(session, row.user_id, row.family_id)
    row.revoked_at = _now()
    row.replaced_by = new_row.id
    return IssuedToken(new_raw, row.user_id, new_row.expires_at)


def _revoke_family(session: Session, family_id: uuid.UUID) -> int:
    result = session.execute(
        update(RefreshToken)
        .where(RefreshToken.family_id == family_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=_now())
    )
    return result.rowcount or 0


def revoke(session: Session, raw: str) -> Optional[uuid.UUID]:
    """Revoke the token's whole family (logout). Returns the user id, or None for unknown tokens."""
    row = session.scalar(select(RefreshToken).where(RefreshToken.token_hash == _hash(raw or "")))
    if row is None:
        return None
    _revoke_family(session, row.family_id)
    return row.user_id


def revoke_all(session: Session, user_id: uuid.UUID) -> int:
    """Revoke every active refresh token of a user (deactivation, password reset)."""
    result = session.execute(
        update(RefreshToken)
        .where(RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None))
        .values(revoked_at=_now())
    )
    return result.rowcount or 0
