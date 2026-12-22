"""Access tokens: short-lived HS256 JWTs. The role is NOT trusted from the token; every request
re-loads the user from Postgres (see deps.current_user)."""
import logging
import secrets
import threading
import uuid
from datetime import datetime, timedelta, timezone

import jwt

from kanun_mitra.config import settings

ALGORITHM = "HS256"
_ephemeral_secret: str | None = None
_secret_lock = threading.Lock()
_warned_short = False


def _warn_short() -> None:
    global _warned_short
    _warned_short = True
    logging.warning("JWT_SECRET is shorter than 32 bytes; use a long random value "
                    "(e.g. `python -c \"import secrets; print(secrets.token_urlsafe(48))\"`).")


def _secret() -> str:
    global _ephemeral_secret
    if settings.JWT_SECRET:
        if len(settings.JWT_SECRET.encode()) < 32 and not _warned_short:
            _warn_short()
        return settings.JWT_SECRET
    with _secret_lock:  # two threads must not mint two different secrets
        if _ephemeral_secret is None:
            _ephemeral_secret = secrets.token_urlsafe(48)
            logging.warning("JWT_SECRET is not set: using a random per-process secret (development only; "
                            "tokens become invalid on restart and across workers).")
    return _ephemeral_secret


def access_token_ttl() -> timedelta:
    return timedelta(minutes=settings.JWT_ACCESS_MINUTES)


def create_access_token(user_id: uuid.UUID) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "type": "access",
        "iat": now,
        "exp": now + access_token_ttl(),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, _secret(), algorithm=ALGORITHM)


class InvalidToken(Exception):
    pass


def decode_access_token(token: str) -> uuid.UUID:
    """Return the user id of a valid access token; raise InvalidToken otherwise."""
    try:
        payload = jwt.decode(token, _secret(), algorithms=[ALGORITHM], options={"require": ["sub", "exp", "type"]})
    except jwt.PyJWTError as e:
        raise InvalidToken(str(e)) from e
    if payload.get("type") != "access":
        raise InvalidToken("not an access token")
    try:
        return uuid.UUID(payload["sub"])
    except (ValueError, TypeError) as e:
        raise InvalidToken("bad subject") from e
