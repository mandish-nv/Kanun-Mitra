"""Audit log: who did what, when."""
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from kanun_mitra.db.models import AuditEvent, User


@dataclass(frozen=True)
class AuditEventInfo:
    id: int
    created_at: datetime
    actor: Optional[str]
    action: str
    target_type: Optional[str]
    target_id: Optional[str]
    details: Optional[dict]


def log_event(
    session: Session,
    action: str,
    *,
    actor_id: Optional[uuid.UUID] = None,
    target_type: Optional[str] = None,
    target_id: Any = None,
    details: Optional[dict] = None,
) -> None:
    session.add(
        AuditEvent(
            actor_id=actor_id,
            action=action,
            target_type=target_type,
            target_id=str(target_id) if target_id is not None else None,
            details=details,
        )
    )


def list_events(session: Session, *, limit: int = 50, offset: int = 0, action: Optional[str] = None) -> list[AuditEventInfo]:
    stmt = (
        select(AuditEvent, User.username)
        .outerjoin(User, User.id == AuditEvent.actor_id)
        .order_by(AuditEvent.id.desc())
        .limit(limit)
        .offset(offset)
    )
    if action:
        stmt = stmt.where(AuditEvent.action == action)
    return [
        AuditEventInfo(e.id, e.created_at, username, e.action, e.target_type, e.target_id, e.details)
        for e, username in session.execute(stmt).all()
    ]


def count_events(session: Session, action: Optional[str] = None) -> int:
    stmt = select(func.count(AuditEvent.id))
    if action:
        stmt = stmt.where(AuditEvent.action == action)
    return session.scalar(stmt) or 0
