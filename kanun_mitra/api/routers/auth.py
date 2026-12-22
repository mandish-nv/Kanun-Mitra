"""OAuth2 password login, refresh-token rotation and logout."""
from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.security import OAuth2PasswordRequestForm

from kanun_mitra.api import schemas
from kanun_mitra.api.security import access_token_ttl, create_access_token
from kanun_mitra.db import session_scope
from kanun_mitra.db.models import User
from kanun_mitra.services import tokens
from kanun_mitra.services import users as user_svc
from kanun_mitra.services.audit import log_event
from kanun_mitra.services.errors import PermissionDenied

router = APIRouter(prefix="/auth", tags=["auth"])
_UNAUTHORIZED = {"WWW-Authenticate": "Bearer"}


def _pair(user_id, username: str, role: str, refresh_raw: str) -> schemas.TokenPair:
    return schemas.TokenPair(
        access_token=create_access_token(user_id),
        refresh_token=refresh_raw,
        expires_in=int(access_token_ttl().total_seconds()),
        user=schemas.UserOut(id=user_id, username=username, role=role),
    )


# Explicit transactions here (not get_db): failed logins and refresh-token reuse must still commit
# their audit events / revocations before the 401 is returned.

@router.post("/token", response_model=schemas.TokenPair)
def login(form: OAuth2PasswordRequestForm = Depends()):
    with session_scope() as session:
        user = user_svc.authenticate(session, form.username, form.password)  # audits success/failure
        issued = tokens.issue_refresh(session, user.id) if user else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials.", headers=_UNAUTHORIZED)
    return _pair(user.id, user.username, user.role.value, issued.raw)


@router.post("/refresh", response_model=schemas.TokenPair)
def refresh(body: schemas.RefreshIn):
    error = None
    with session_scope() as session:
        try:
            issued = tokens.rotate(session, body.refresh_token)
            user = session.get(User, issued.user_id)
            result = (user.id, user.username, user.role.value, issued.raw)
        except PermissionDenied as e:
            error = str(e)
    if error:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, error, headers=_UNAUTHORIZED)
    return _pair(*result)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(body: schemas.RefreshIn):
    with session_scope() as session:
        user_id = tokens.revoke(session, body.refresh_token)
        if user_id is not None:
            log_event(session, "auth.logout", actor_id=user_id, target_type="user", target_id=user_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
