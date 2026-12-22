"""The current user: profile + allowed pages, queryable organizations, ingest targets."""
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from kanun_mitra.api import schemas
from kanun_mitra.api.deps import LLM_SELECTOR_ROLES, CurrentUser, current_user, get_db
from kanun_mitra.services import authz
from kanun_mitra.services.audit import log_event

router = APIRouter(prefix="/me", tags=["me"])


def _org(o) -> schemas.OrgOut:
    return schemas.OrgOut(id=o.id, name=o.name, slug=o.slug, is_active=o.is_active)


@router.get("", response_model=schemas.MeOut)
def me(
    page: Optional[str] = Query(None, max_length=200, description="Page the client is about to render, e.g. "
                                "'pages/Rule_Generator.py': reports `page_allowed` and audits denials"),
    user: CurrentUser = Depends(current_user),
    db: Session = Depends(get_db, scope="function"),
):
    page_allowed = None
    if page is not None:
        page_allowed = authz.can_access_page(user.role, page)
        if not page_allowed:
            log_event(db, "auth.page_denied", actor_id=user.id, details={"page": page, "role": user.role})
    return schemas.MeOut(
        id=user.id, username=user.username, role=user.role,
        pages=[schemas.PageOut(path=p, label=label) for p, label in authz.allowed_pages(user.role)],
        can_select_llm=user.role in LLM_SELECTOR_ROLES,
        page_allowed=page_allowed,
    )


@router.get("/orgs", response_model=list[schemas.OrgOut])
def my_orgs(user: CurrentUser = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    return [_org(o) for o in authz.queryable_orgs(db, user.id, user.role)]


@router.get("/ingest-targets", response_model=schemas.IngestTargetsOut)
def my_ingest_targets(user: CurrentUser = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    legal, orgs = authz.ingest_targets(db, user.id, user.role)
    return schemas.IngestTargetsOut(legal=legal, organizations=[_org(o) for o in orgs])
