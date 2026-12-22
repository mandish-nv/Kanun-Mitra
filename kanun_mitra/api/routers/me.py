"""The current user: profile + allowed pages, queryable organizations, ingest targets."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from kanun_mitra.api import schemas
from kanun_mitra.api.deps import LLM_SELECTOR_ROLES, CurrentUser, current_user, get_db
from kanun_mitra.services import authz

router = APIRouter(prefix="/me", tags=["me"])


def _org(o) -> schemas.OrgOut:
    return schemas.OrgOut(id=o.id, name=o.name, slug=o.slug, is_active=o.is_active)


@router.get("", response_model=schemas.MeOut)
def me(user: CurrentUser = Depends(current_user)):
    return schemas.MeOut(
        id=user.id, username=user.username, role=user.role,
        pages=[schemas.PageOut(path=p, label=label) for p, label in authz.allowed_pages(user.role)],
        can_select_llm=user.role in LLM_SELECTOR_ROLES,
    )


@router.get("/orgs", response_model=list[schemas.OrgOut])
def my_orgs(user: CurrentUser = Depends(current_user), db: Session = Depends(get_db)):
    return [_org(o) for o in authz.queryable_orgs(db, user.id, user.role)]


@router.get("/ingest-targets", response_model=schemas.IngestTargetsOut)
def my_ingest_targets(user: CurrentUser = Depends(current_user), db: Session = Depends(get_db)):
    legal, orgs = authz.ingest_targets(db, user.id, user.role)
    return schemas.IngestTargetsOut(legal=legal, organizations=[_org(o) for o in orgs])
