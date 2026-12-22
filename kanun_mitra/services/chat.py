"""Persistent chat sessions and messages (per user, assistant and organization)."""
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from kanun_mitra.db.models import AssistantKind, ChatMessage, ChatSession
from kanun_mitra.services.errors import NotFound, PermissionDenied, ValidationError


@dataclass(frozen=True)
class ChatSessionInfo:
    id: uuid.UUID
    title: str
    assistant: AssistantKind
    organization_id: Optional[uuid.UUID]


def _info(s: ChatSession) -> ChatSessionInfo:
    return ChatSessionInfo(s.id, s.title, s.assistant, s.organization_id)


def _org_cond(organization_id):
    return ChatSession.organization_id.is_(None) if organization_id is None else ChatSession.organization_id == organization_id


def _owned(session: Session, session_id: uuid.UUID, user_id: uuid.UUID) -> ChatSession:
    chat = session.get(ChatSession, session_id)
    if chat is None or chat.user_id != user_id:
        raise NotFound("Chat session not found.")
    return chat


def _check_scope(session: Session, user_id: uuid.UUID, assistant: AssistantKind,
                 organization_id: Optional[uuid.UUID]) -> None:
    """Organization chats need an organization the user may currently query (checked live)."""
    from kanun_mitra.services import authz  # local import: authz -> organizations -> ... (no cycle at runtime)

    assistant = AssistantKind(assistant)
    if assistant == AssistantKind.ORGANIZATION:
        if organization_id is None:
            raise ValidationError("An organization chat needs an organization.")
        if not authz.can_query_org(session, user_id, "", organization_id):
            raise PermissionDenied("You don't have access to this organization.")
    elif organization_id is not None:
        raise ValidationError("Legal chats are not scoped to an organization.")


def create_session(
    session: Session, user_id: uuid.UUID, assistant: AssistantKind, organization_id: Optional[uuid.UUID] = None
) -> ChatSessionInfo:
    _check_scope(session, user_id, assistant, organization_id)
    chat = ChatSession(user_id=user_id, assistant=assistant, organization_id=organization_id, title="New chat")
    session.add(chat)
    session.flush()
    return _info(chat)


def get_or_create_latest_session(
    session: Session, user_id: uuid.UUID, assistant: AssistantKind, organization_id: Optional[uuid.UUID] = None
) -> ChatSessionInfo:
    _check_scope(session, user_id, assistant, organization_id)
    chat = session.scalar(
        select(ChatSession)
        .where(ChatSession.user_id == user_id, ChatSession.assistant == assistant, _org_cond(organization_id))
        .order_by(ChatSession.updated_at.desc())
        .limit(1)
    )
    return _info(chat) if chat else create_session(session, user_id, assistant, organization_id)


def start_new_session(
    session: Session, user_id: uuid.UUID, assistant: AssistantKind, organization_id: Optional[uuid.UUID] = None
) -> ChatSessionInfo:
    """Start a new chat, reusing the newest one if it has no messages yet (no empty-chat pile-up)."""
    _check_scope(session, user_id, assistant, organization_id)
    latest = session.scalar(
        select(ChatSession)
        .where(ChatSession.user_id == user_id, ChatSession.assistant == assistant, _org_cond(organization_id))
        .order_by(ChatSession.updated_at.desc())
        .limit(1)
    )
    if latest is not None and count_messages(session, latest.id) == 0:
        return _info(latest)
    return create_session(session, user_id, assistant, organization_id)


def list_sessions(
    session: Session, user_id: uuid.UUID, assistant: AssistantKind, organization_id: Optional[uuid.UUID] = None, limit: int = 20
) -> list[ChatSessionInfo]:
    rows = session.scalars(
        select(ChatSession)
        .where(ChatSession.user_id == user_id, ChatSession.assistant == assistant, _org_cond(organization_id))
        .order_by(ChatSession.updated_at.desc())
        .limit(limit)
    )
    return [_info(s) for s in rows]


def get_session(session: Session, session_id: uuid.UUID, user_id: uuid.UUID) -> ChatSessionInfo:
    """A chat session owned by `user_id` (NotFound otherwise)."""
    return _info(_owned(session, session_id, user_id))


def add_message(
    session: Session,
    session_id: uuid.UUID,
    user_id: uuid.UUID,
    role: str,
    content: str,
    *,
    sources: Optional[list] = None,
    meta: Optional[dict[str, Any]] = None,
) -> int:
    """Append a message; returns its id."""
    chat = _owned(session, session_id, user_id)
    message = ChatMessage(session_id=session_id, role=role, content=content, sources=sources, meta=meta)
    session.add(message)
    if role == "user" and chat.title == "New chat":
        chat.title = (content.strip().splitlines() or ["New chat"])[0][:60] or "New chat"
    chat.updated_at = func.now()
    session.flush()
    return message.id


def get_messages(
    session: Session, session_id: uuid.UUID, user_id: uuid.UUID, *, last: Optional[int] = None
) -> list[dict[str, Any]]:
    """Messages in chronological order; `last=N` returns only the most recent N."""
    _owned(session, session_id, user_id)
    stmt = select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id.desc())
    if last is not None:
        stmt = stmt.limit(last)
    rows = list(session.scalars(stmt))[::-1]
    return [{"role": m.role, "content": m.content, "sources": m.sources, "meta": m.meta} for m in rows]


def count_messages(session: Session, session_id: uuid.UUID) -> int:
    return session.scalar(select(func.count(ChatMessage.id)).where(ChatMessage.session_id == session_id)) or 0
