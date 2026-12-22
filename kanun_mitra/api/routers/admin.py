"""Developer administration: organizations + owners, users + roles, employee memberships, audit log.

Every route requires an active developer; the services re-check (`require_manager`) and audit."""
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from kanun_mitra.api import schemas
from kanun_mitra.api.deps import CurrentUser, get_db, require_roles
from kanun_mitra.db.models import MemberRole, UserRole
from kanun_mitra.services import audit as audit_svc
from kanun_mitra.services import organizations as org_svc
from kanun_mitra.services import users as user_svc

_developer = require_roles("developer")
router = APIRouter(prefix="/admin", tags=["admin"])


def _org_out(db: Session, o) -> schemas.AdminOrgOut:
    members = [schemas.MemberOut(user_id=m.user_id, username=m.username, member_role=m.member_role.value)
               for m in org_svc.list_members(db, o.id)]
    return schemas.AdminOrgOut(id=o.id, name=o.name, slug=o.slug, is_active=o.is_active, members=members)


def _user_out(u) -> schemas.AdminUserOut:
    return schemas.AdminUserOut(id=u.id, username=u.username, role=u.role.value, is_active=u.is_active,
                                last_login_at=u.last_login_at, created_at=u.created_at)


# ---------------- organizations ----------------
@router.get("/orgs", response_model=list[schemas.AdminOrgOut])
def list_orgs(include_inactive: bool = True, user: CurrentUser = Depends(_developer), db: Session = Depends(get_db, scope="function")):
    return [_org_out(db, o) for o in org_svc.list_orgs(db, include_inactive=include_inactive)]


@router.post("/orgs", response_model=schemas.AdminOrgOut, status_code=201)
def create_org(body: schemas.OrgCreateIn, user: CurrentUser = Depends(_developer), db: Session = Depends(get_db, scope="function")):
    return _org_out(db, org_svc.create_org(db, body.name, actor_id=user.id))


@router.patch("/orgs/{org_id}", response_model=schemas.AdminOrgOut)
def update_org(org_id: uuid.UUID, body: schemas.OrgUpdateIn, user: CurrentUser = Depends(_developer),
               db: Session = Depends(get_db, scope="function")):
    org = org_svc.get_org(db, org_id)
    if body.name is not None and body.name != org.name:
        org = org_svc.rename_org(db, org_id, body.name, actor_id=user.id)
    if body.is_active is not None and body.is_active != org.is_active:
        org = org_svc.set_org_active(db, org_id, body.is_active, actor_id=user.id)
    return _org_out(db, org)


@router.put("/orgs/{org_id}/owners", response_model=schemas.AdminOrgOut)
def set_owners(org_id: uuid.UUID, body: schemas.OwnersIn, user: CurrentUser = Depends(_developer),
               db: Session = Depends(get_db, scope="function")):
    """Replace the owner set (admins only; an admin may own several organizations)."""
    org = org_svc.get_org(db, org_id)
    current = {m.user_id for m in org_svc.list_members(db, org_id) if m.member_role == MemberRole.OWNER}
    wanted = set(body.user_ids)
    for uid in wanted - current:
        org_svc.add_owner(db, org_id, uid, actor_id=user.id)
    for uid in current - wanted:
        org_svc.remove_owner(db, org_id, uid, actor_id=user.id)
    return _org_out(db, org)


# ---------------- users ----------------
@router.get("/users", response_model=list[schemas.AdminUserOut])
def list_users(role: Optional[UserRole] = None, user: CurrentUser = Depends(_developer), db: Session = Depends(get_db, scope="function")):
    return [_user_out(u) for u in user_svc.list_users(db, role=role)]


@router.post("/users", response_model=schemas.AdminUserOut, status_code=201)
def create_user(body: schemas.UserCreateIn, user: CurrentUser = Depends(_developer), db: Session = Depends(get_db, scope="function")):
    return _user_out(user_svc.create_user(db, body.username, body.password, body.role, actor_id=user.id))


@router.patch("/users/{user_id}", response_model=schemas.AdminUserOut)
def update_user(user_id: uuid.UUID, body: schemas.UserUpdateIn, user: CurrentUser = Depends(_developer),
                db: Session = Depends(get_db, scope="function")):
    target = user_svc.get_user(db, user_id)
    if body.role is not None and body.role != target.role.value:
        target = user_svc.set_role(db, user_id, body.role, actor_id=user.id)
    if body.is_active is not None and body.is_active != target.is_active:
        target = user_svc.set_active(db, user_id, body.is_active, actor_id=user.id)
    return _user_out(target)


@router.put("/users/{user_id}/password", status_code=204)
def reset_password(user_id: uuid.UUID, body: schemas.PasswordIn, user: CurrentUser = Depends(_developer),
                   db: Session = Depends(get_db, scope="function")):
    user_svc.reset_password(db, user_id, body.password, actor_id=user.id)


# ---------------- memberships ----------------
@router.get("/memberships", response_model=list[schemas.MembershipOut])
def list_memberships(user: CurrentUser = Depends(_developer), db: Session = Depends(get_db, scope="function")):
    out = []
    for e in user_svc.list_users(db, role=UserRole.EMPLOYEE):
        org = next(iter(org_svc.orgs_for_member(db, e.id, MemberRole.EMPLOYEE, active_only=False)), None)
        out.append(schemas.MembershipOut(user_id=e.id, username=e.username,
                                         organization_id=org.id if org else None,
                                         organization_name=org.name if org else None))
    return out


@router.put("/memberships/{user_id}", response_model=schemas.MembershipOut)
def set_membership(user_id: uuid.UUID, body: schemas.MembershipIn, user: CurrentUser = Depends(_developer),
                   db: Session = Depends(get_db, scope="function")):
    org_svc.set_employee_org(db, user_id, body.organization_id, actor_id=user.id)
    target = user_svc.get_user(db, user_id)
    org = org_svc.get_org(db, body.organization_id) if body.organization_id else None
    return schemas.MembershipOut(user_id=user_id, username=target.username,
                                 organization_id=org.id if org else None, organization_name=org.name if org else None)


# ---------------- audit ----------------
@router.get("/audit", response_model=schemas.AuditPageOut)
def audit_log(page: int = Query(1, ge=1), page_size: int = Query(50, ge=1, le=200),
              user: CurrentUser = Depends(_developer), db: Session = Depends(get_db, scope="function")):
    total = audit_svc.count_events(db)
    events = audit_svc.list_events(db, limit=page_size, offset=(page - 1) * page_size)
    return schemas.AuditPageOut(total=total, page=page, page_size=page_size,
                                events=[schemas.AuditEventOut(**e.__dict__) for e in events])
