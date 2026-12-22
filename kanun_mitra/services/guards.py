"""Low-level permission guards shared by services (no service imports, so no import cycles)."""
import uuid
from typing import Optional

from sqlalchemy.orm import Session

from kanun_mitra.db.models import User, UserRole
from kanun_mitra.services.errors import PermissionDenied


def effective_role(session: Session, user_id: Optional[uuid.UUID], claimed_role: str = "") -> Optional[str]:
    """The user's CURRENT role from the database, or None if the user is missing or inactive.

    A role cached in a session/token is only a hint; the database always wins, so demotions and
    deactivations take effect immediately.
    """
    if user_id is None:
        return None
    user = session.get(User, user_id)
    if user is None or not user.is_active:
        return None
    return user.role.value


def require_manager(session: Session, actor_id: Optional[uuid.UUID]) -> None:
    """Raise unless the actor is an active developer. `actor_id=None` means a trusted system caller (CLI)."""
    if actor_id is None:
        return
    if effective_role(session, actor_id) != UserRole.DEVELOPER.value:
        raise PermissionDenied("Only active developers can perform this action.")
