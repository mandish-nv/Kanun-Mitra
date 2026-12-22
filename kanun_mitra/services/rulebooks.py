"""Saved rule books (generated rules + compliance audit)."""
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from kanun_mitra.db.models import Organization, RuleBook
from kanun_mitra.services.audit import log_event
from kanun_mitra.services.errors import NotFound, PermissionDenied


@dataclass(frozen=True)
class RuleBookInfo:
    id: uuid.UUID
    industry: str
    requirements: str
    organization_name: Optional[str]
    llm_provider: Optional[str]
    created_at: datetime


def save_rule_book(
    session: Session,
    *,
    user_id: uuid.UUID,
    industry: str,
    requirements: str,
    rules_md: str,
    audit_md: str,
    sources: Optional[list] = None,
    organization_id: Optional[uuid.UUID] = None,
    llm_provider: Optional[str] = None,
) -> uuid.UUID:
    if organization_id is not None:
        from kanun_mitra.services import authz

        if not authz.can_query_org(session, user_id, "", organization_id):
            raise PermissionDenied("You can't file rule books under this organization.")
    book = RuleBook(user_id=user_id, organization_id=organization_id, industry=industry, requirements=requirements,
                    rules_md=rules_md, audit_md=audit_md, sources=sources, llm_provider=llm_provider)
    session.add(book)
    session.flush()
    log_event(session, "rulebook.generate", actor_id=user_id, target_type="rule_book", target_id=book.id,
              details={"industry": industry})
    return book.id


def list_rule_books(session: Session, user_id: uuid.UUID, *, limit: int = 20) -> list[RuleBookInfo]:
    rows = session.execute(
        select(RuleBook, Organization.name)
        .outerjoin(Organization, Organization.id == RuleBook.organization_id)
        .where(RuleBook.user_id == user_id)
        .order_by(RuleBook.created_at.desc())
        .limit(limit)
    ).all()
    return [RuleBookInfo(b.id, b.industry, b.requirements, org, b.llm_provider, b.created_at) for b, org in rows]


def get_rule_book(session: Session, book_id: uuid.UUID, user_id: uuid.UUID) -> dict:
    book = session.get(RuleBook, book_id)
    if book is None or book.user_id != user_id:
        raise NotFound("Rule book not found.")
    return {"rules": book.rules_md, "audit": book.audit_md, "sources": book.sources or [],
            "industry": book.industry, "created_at": book.created_at}
