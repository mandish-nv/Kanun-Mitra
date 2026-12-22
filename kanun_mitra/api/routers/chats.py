"""Chats: open/list sessions, read messages, ask a question (SSE stream or JSON)."""
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from kanun_mitra.api import schemas
from kanun_mitra.api.chat_stream import answer_events, history_for_prompt, sse
from kanun_mitra.api.deps import CurrentUser, current_user, get_db, llm_override
from kanun_mitra.config import settings
from kanun_mitra.db import session_scope
from kanun_mitra.db.models import AssistantKind
from kanun_mitra.services import authz
from kanun_mitra.services import chat as chat_svc

router = APIRouter(prefix="/chats", tags=["chats"])

_ASSISTANT_PAGE = {
    AssistantKind.LEGAL: "pages/Legal_Assistant.py",
    AssistantKind.ORGANIZATION: "pages/Organization_Assistant.py",
}


def _require_assistant(user: CurrentUser, assistant: AssistantKind) -> None:
    if not authz.can_access_page(user.role, _ASSISTANT_PAGE[assistant]):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You don't have access to this assistant.")


def _authorize_chat(session: Session, user: CurrentUser, chat) -> AssistantKind:
    """Live check that the owner may still use this chat: page access, and for organization chats
    current access to that organization (revoked membership/ownership, deactivated org, demotion)."""
    kind = AssistantKind(chat.assistant)
    _require_assistant(user, kind)
    if kind == AssistantKind.ORGANIZATION and not (
        chat.organization_id and authz.can_query_org(session, user.id, user.role, chat.organization_id)
    ):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You no longer have access to this organization.")
    return kind


def _chat_out(c) -> schemas.ChatOut:
    return schemas.ChatOut(id=c.id, title=c.title, assistant=AssistantKind(c.assistant).value,
                           organization_id=c.organization_id)


def _collection(assistant: AssistantKind) -> str:
    return settings.ORGANIZATION_COLLECTION_NAME if assistant == AssistantKind.ORGANIZATION else settings.COLLECTION_NAME


@router.get("", response_model=list[schemas.ChatOut])
def list_chats(
    assistant: schemas.AssistantLiteral,
    org_id: Optional[uuid.UUID] = None,
    user: CurrentUser = Depends(current_user),
    db: Session = Depends(get_db, scope="function"),
):
    kind = AssistantKind(assistant)
    _require_assistant(user, kind)
    if kind == AssistantKind.ORGANIZATION and (org_id is None or not authz.can_query_org(db, user.id, user.role, org_id)):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You don't have access to this organization.")
    return [_chat_out(c) for c in chat_svc.list_sessions(db, user.id, kind, org_id)]


@router.post("", response_model=schemas.ChatOut)
def open_chat(body: schemas.ChatOpenIn, user: CurrentUser = Depends(current_user), db: Session = Depends(get_db, scope="function")):
    kind = AssistantKind(body.assistant)
    _require_assistant(user, kind)
    opener = chat_svc.get_or_create_latest_session if body.mode == "latest" else chat_svc.start_new_session
    return _chat_out(opener(db, user.id, kind, body.organization_id))  # services check the org scope


@router.get("/{chat_id}/messages", response_model=schemas.MessagesOut)
def get_messages(
    chat_id: uuid.UUID,
    last: Optional[int] = Query(None, ge=1, le=1000),
    user: CurrentUser = Depends(current_user),
    db: Session = Depends(get_db, scope="function"),
):
    chat = chat_svc.get_session(db, chat_id, user.id)  # ownership (404 otherwise)
    _authorize_chat(db, user, chat)  # stored answers include organization chunks
    messages = chat_svc.get_messages(db, chat_id, user.id, last=last)
    return schemas.MessagesOut(messages=messages, total=chat_svc.count_messages(db, chat_id))


@router.post(
    "/{chat_id}/messages",
    response_model=schemas.AnswerOut,
    responses={200: {"content": {"text/event-stream": {}},
                     "description": "SSE (default): meta, token…, [error], sources, done. JSON with stream=false."}},
)
def ask(chat_id: uuid.UUID, body: schemas.AskIn, user: CurrentUser = Depends(current_user)):
    # Short transaction: authorize live, read history, persist the question. Generation runs afterwards.
    with session_scope() as session:
        chat = chat_svc.get_session(session, chat_id, user.id)
        kind = _authorize_chat(session, user, chat)
        history = history_for_prompt(session, chat_id, user.id)
        chat_svc.add_message(session, chat_id, user.id, "user", body.content)

    events = answer_events(
        chat_id=chat_id, user_id=user.id, question=body.content, history=history,
        collection_name=_collection(kind), organization_id=chat.organization_id,
        llm_provider=llm_override(user, body.llm_provider),
    )
    if body.stream:
        return StreamingResponse(
            (sse(event, data) for event, data in events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    answer, sources, done = [], [], {}
    for event, data in events:
        if event == "token":
            answer.append(data)
        elif event == "sources":
            sources = data
        elif event == "done":
            done = data
    return schemas.AnswerOut(
        answer="".join(answer), sources=sources, refined_queries=done.get("refined_queries", []),
        timings=done.get("timings", {}), llm_provider=done.get("llm_provider"), message_id=done.get("message_id"),
    )
