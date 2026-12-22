"""Request dependencies: DB session, current user (from the JWT, re-checked in Postgres), role gates."""
from dataclasses import dataclass
from typing import Iterator, Optional
import uuid

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from kanun_mitra.api.security import InvalidToken, decode_access_token
from kanun_mitra.config import settings
from kanun_mitra.db import session_scope
from kanun_mitra.db.models import User

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token", auto_error=False)

LLM_SELECTOR_ROLES = {"admin", "developer"}


def get_db() -> Iterator[Session]:
    """One transaction per handler: commit on success, roll back on any exception.

    Always use it as `Depends(get_db, scope="function")`: the session then closes (and commits) when
    the handler returns, BEFORE the response is sent. With the default scope FastAPI keeps it open
    until the response (including a streamed body or background tasks) has finished, which pins
    a pool connection for minutes and lets the client see success before the commit.
    """
    with session_scope() as session:
        yield session


@dataclass(frozen=True)
class CurrentUser:
    id: uuid.UUID
    username: str
    role: str

    def session_dict(self) -> dict:
        return {"id": str(self.id), "username": self.username, "role": self.role}


_UNAUTHORIZED = {"WWW-Authenticate": "Bearer"}


def current_user(token: Optional[str] = Depends(oauth2_scheme)) -> CurrentUser:
    """Decode the access token and re-load the user in a short transaction of its own (never held
    for the rest of the request: streamed answers and background jobs must not pin a connection)."""
    if not token:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated.", headers=_UNAUTHORIZED)
    try:
        user_id = decode_access_token(token)
    except InvalidToken:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token.", headers=_UNAUTHORIZED) from None
    with session_scope() as db:
        user = db.get(User, user_id)
        if user is None or not user.is_active:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Account is inactive.", headers=_UNAUTHORIZED)
        return CurrentUser(user.id, user.username, user.role.value)  # role from the DB, never from the token


def require_roles(*roles: str):
    allowed = set(roles)

    def _check(user: CurrentUser = Depends(current_user)) -> CurrentUser:
        if user.role not in allowed:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "You don't have permission for this action.")
        return user

    return _check


def llm_override(user: CurrentUser, requested: Optional[str]) -> Optional[str]:
    """A per-request provider override, honoured only for admin/developer."""
    if not requested or user.role not in LLM_SELECTOR_ROLES:
        return None
    requested = requested.strip().lower()
    return requested if requested in settings.LLM_PROVIDERS else None
