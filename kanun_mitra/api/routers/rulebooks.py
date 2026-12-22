"""Rule books: generate (runs in the threadpool; can take minutes with a local model), list, open."""
import uuid
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from kanun_mitra.api import schemas
from kanun_mitra.api.chat_stream import serializable_sources
from kanun_mitra.api.deps import CurrentUser, get_db, llm_override, require_roles
from kanun_mitra.config.industry_rules import INDUSTRY_MANDATORY_RULES
from kanun_mitra.db import session_scope
from kanun_mitra.rag.rule_generator import generate_compliant_rules
from kanun_mitra.services import authz
from kanun_mitra.services import rulebooks as rulebook_svc

router = APIRouter(prefix="/rulebooks", tags=["rulebooks"])
_rule_users = require_roles("admin", "developer")


@router.post("", response_model=schemas.RuleBookOut)
def generate(body: schemas.RuleBookIn, user: CurrentUser = Depends(_rule_users)):
    if body.industry not in INDUSTRY_MANDATORY_RULES:
        raise HTTPException(422, "Unknown industry.")
    if body.organization_id is not None:
        with session_scope() as session:  # check before the (expensive) generation
            if not authz.can_query_org(session, user.id, user.role, body.organization_id):
                raise HTTPException(status.HTTP_403_FORBIDDEN, "You can't file rule books under this organization.")

    meta: dict = {}
    rules, audit, sources = generate_compliant_rules(
        body.industry, body.requirements, llm_provider=llm_override(user, body.llm_provider), meta=meta,
    )
    sources = serializable_sources(sources)
    ok = bool(sources) and not rules.startswith("Error generating rules")
    book_id = None
    if ok:
        with session_scope() as session:
            book_id = rulebook_svc.save_rule_book(
                session, user_id=user.id, industry=body.industry, requirements=body.requirements,
                rules_md=rules, audit_md=audit,
                sources=[{k: s.get(k) for k in ("page_number", "chunk", "legal_act_name")} for s in sources],
                organization_id=body.organization_id, llm_provider=meta.get("llm_provider"),
            )
    return schemas.RuleBookOut(id=book_id, industry=body.industry, rules=rules, audit=audit, sources=sources,
                               llm_provider=meta.get("llm_provider"), saved=book_id is not None)


@router.get("", response_model=list[schemas.RuleBookSummaryOut])
def list_books(user: CurrentUser = Depends(_rule_users), db: Session = Depends(get_db, scope="function")):
    return [schemas.RuleBookSummaryOut(**asdict(b)) for b in rulebook_svc.list_rule_books(db, user.id, limit=50)]


@router.get("/{book_id}", response_model=schemas.RuleBookOut)
def get_book(book_id: uuid.UUID, user: CurrentUser = Depends(_rule_users), db: Session = Depends(get_db, scope="function")):
    book = rulebook_svc.get_rule_book(db, book_id, user.id)  # NotFound for other users' books
    return schemas.RuleBookOut(id=book_id, industry=book["industry"], rules=book["rules"], audit=book["audit"],
                               sources=book["sources"], saved=True, created_at=book["created_at"])
