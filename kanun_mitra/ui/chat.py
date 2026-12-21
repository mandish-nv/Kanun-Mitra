"""Reusable, persistent chat page used by the Legal and Organization assistants.

Messages are stored in Postgres (services.chat); `st.session_state[session_key]` only caches the
most recent CHAT_RENDER_LIMIT messages so reruns stay cheap. Older messages load on demand.
"""
import logging
import uuid
from typing import Optional

import streamlit as st

from kanun_mitra.config import settings
from kanun_mitra.db import session_scope
from kanun_mitra.db.models import AssistantKind
from kanun_mitra.rag.graph import run_rag_with_graph
from kanun_mitra.services import chat as chat_svc
from kanun_mitra.ui.components import get_llm_provider_override

_HIDE_FIRST_NAV_ITEM_CSS = """
    <style>
        [data-testid="stSidebarNav"] ul li:first-child {
            display: none;
        }
    </style>
"""

_SOURCE_FIELDS = ("chunk", "page_number", "source_file", "legal_act_name", "score")


def _serializable_sources(docs: Optional[list]) -> list:
    return [{k: d.get(k) for k in _SOURCE_FIELDS} for d in (docs or [])]


def _load_state(user_id: uuid.UUID, assistant: AssistantKind, org_id: Optional[str], *, new: bool = False) -> dict:
    """Open (or create) the chat session and cache its most recent messages."""
    org_uuid = uuid.UUID(org_id) if org_id else None
    limit = settings.CHAT_RENDER_LIMIT
    with session_scope() as session:
        chat = (chat_svc.create_session(session, user_id, assistant, org_uuid) if new
                else chat_svc.get_or_create_latest_session(session, user_id, assistant, org_uuid))
        total = chat_svc.count_messages(session, chat.id)
        messages = chat_svc.get_messages(session, chat.id, user_id, last=limit)
    return {"chat_id": str(chat.id), "org_id": org_id, "messages": messages, "has_earlier": total > len(messages)}


def _get_state(session_key: str, user_id: uuid.UUID, assistant: AssistantKind, org_id: Optional[str]) -> Optional[dict]:
    state = st.session_state.get(session_key)
    if not isinstance(state, dict) or state.get("org_id") != org_id:
        try:
            state = _load_state(user_id, assistant, org_id)
        except Exception as e:
            logging.error(f"Could not load chat history: {e}")
            st.warning("Chat history is unavailable right now; this conversation won't be saved.")
            state = {"chat_id": None, "org_id": org_id, "messages": [], "has_earlier": False}
        st.session_state[session_key] = state
    return state


def _persist(state: dict, user_id: uuid.UUID, role: str, content: str, **kwargs) -> None:
    if not state.get("chat_id"):
        return
    try:
        with session_scope() as session:
            chat_svc.add_message(session, uuid.UUID(state["chat_id"]), user_id, role, content, **kwargs)
    except Exception as e:
        logging.error(f"Could not save chat message: {e}")
        st.toast("⚠️ This message could not be saved to history.")


def render_chat_page(
    user: dict,
    *,
    title: str,
    info: str,
    collection_name: str,
    session_key: str,
    input_placeholder: str,
    spinner_text: str,
    assistant: AssistantKind = AssistantKind.LEGAL,
    organization_id: Optional[str] = None,
) -> None:
    """Render a RAG chat over `collection_name` (scoped to `organization_id` when given)."""
    st.title(title)
    st.info(info)

    st.markdown(_HIDE_FIRST_NAV_ITEM_CSS, unsafe_allow_html=True)

    user_id = uuid.UUID(user["id"])
    state = _get_state(session_key, user_id, assistant, organization_id)

    if st.button("🆕 New chat", key=f"{session_key}_new"):
        try:
            st.session_state[session_key] = state = _load_state(user_id, assistant, organization_id, new=True)
        except Exception as e:
            logging.error(f"Could not start a new chat: {e}")
            st.session_state[session_key] = state = {"chat_id": None, "org_id": organization_id, "messages": [], "has_earlier": False}

    # Older messages are only fetched (and rendered) on request
    if state.get("has_earlier") and state.get("chat_id"):
        if st.button("⬆️ Show earlier messages", key=f"{session_key}_earlier"):
            with session_scope() as session:
                state["messages"] = chat_svc.get_messages(session, uuid.UUID(state["chat_id"]), user_id)
            state["has_earlier"] = False

    messages = state["messages"]

    # Display chat history
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_query := st.chat_input(input_placeholder):
        history = [{"role": m["role"], "content": m["content"]} for m in messages]
        messages.append({"role": "user", "content": user_query})
        _persist(state, user_id, "user", user_query)
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner(spinner_text):
                answer, docs, timings, refined_queries = run_rag_with_graph(
                    user_query,
                    history,
                    collection_name=collection_name,
                    llm_provider=get_llm_provider_override(user),
                    organization_id=organization_id,
                )
                st.markdown(answer)

                with st.expander("Search Transparency"):
                    st.write("**Refined Queries:**", refined_queries)
                    st.json(timings)

                if docs:
                    with st.expander("Source Context"):
                        for d in docs:
                            st.markdown(f"**Page {d['page_number']}** (Score: {d['score']:.2f})")
                            st.caption(d["chunk"])

        messages.append({"role": "assistant", "content": answer})
        _persist(state, user_id, "assistant", answer or "",
                 sources=_serializable_sources(docs),
                 meta={"timings": timings, "refined_queries": refined_queries})

        # Keep only the most recent messages cached/rendered
        if len(messages) > settings.CHAT_RENDER_LIMIT:
            del messages[: len(messages) - settings.CHAT_RENDER_LIMIT]
            state["has_earlier"] = True
