"""Reusable chat page for the Legal and Organization assistants (talks to the API only).

`st.session_state[session_key]` caches only the most recent CHAT_RENDER_LIMIT messages of the open
chat, so reruns stay cheap; older messages load on demand. Answers stream token by token.
"""
from typing import Optional

import streamlit as st

from kanun_mitra.config import settings
from kanun_mitra.ui import api_client
from kanun_mitra.ui.components import end_session, get_llm_provider_override

EARLIER_MESSAGES_LIMIT = 200  # "Show earlier" loads at most this many messages
MAX_QUESTION_CHARS = 4000  # matches the API's AskIn limit

_HIDE_FIRST_NAV_ITEM_CSS = """
    <style>
        [data-testid="stSidebarNav"] ul li:first-child {
            display: none;
        }
    </style>
"""


def _load_state(assistant: str, org_id: Optional[str], *, mode: str = "latest") -> dict:
    """Open (or start) the chat and cache its most recent messages."""
    chat = api_client.post("/chats", {"assistant": assistant, "organization_id": org_id, "mode": mode})
    page = api_client.get(f"/chats/{chat['id']}/messages", last=settings.CHAT_RENDER_LIMIT)
    messages = [{"role": m["role"], "content": m["content"]} for m in page["messages"]]
    return {"chat_id": str(chat["id"]), "org_id": org_id, "messages": messages, "has_earlier": page["total"] > len(messages)}


def _no_access(session_key: str) -> None:
    st.session_state.pop(session_key, None)
    st.error("⛔ You no longer have access to this organization.")
    st.stop()


def _call(session_key: str, fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except api_client.SessionExpired:
        end_session()
    except api_client.ApiError as e:
        if e.status == 403:
            _no_access(session_key)
        st.error(f"⚠️ {e.detail}")
        st.stop()


def _get_state(session_key: str, assistant: str, org_id: Optional[str]) -> dict:
    state = st.session_state.get(session_key)
    if not isinstance(state, dict) or state.get("org_id") != org_id or not state.get("chat_id"):
        state = _call(session_key, _load_state, assistant, org_id)
        st.session_state[session_key] = state
    return state


def render_chat_page(
    user: dict,
    *,
    title: str,
    info: str,
    session_key: str,
    input_placeholder: str,
    spinner_text: str,
    assistant: str = "legal",
    organization_id: Optional[str] = None,
) -> None:
    """Render a RAG chat (`assistant` = legal | organization; organization chats need `organization_id`)."""
    st.title(title)
    st.info(info)
    st.markdown(_HIDE_FIRST_NAV_ITEM_CSS, unsafe_allow_html=True)

    state = _get_state(session_key, assistant, organization_id)

    # The API reuses the newest chat if it is still empty (no pile-up of empty chats).
    if st.button("🆕 New chat", key=f"{session_key}_new") and state["messages"]:
        state = _call(session_key, _load_state, assistant, organization_id, mode="new")
        st.session_state[session_key] = state

    # Older messages are only fetched (and rendered) on request
    if state.get("has_earlier"):
        if st.button("⬆️ Show earlier messages", key=f"{session_key}_earlier"):
            page = _call(session_key, api_client.get, f"/chats/{state['chat_id']}/messages", last=EARLIER_MESSAGES_LIMIT)
            state["messages"] = [{"role": m["role"], "content": m["content"]} for m in page["messages"]]
            state["has_earlier"] = False
            if page["total"] > len(state["messages"]):
                st.caption(f"Showing the latest {len(state['messages'])} of {page['total']} messages.")

    messages = state["messages"]
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_query := st.chat_input(input_placeholder, max_chars=MAX_QUESTION_CHARS):
        messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        result: dict = {"sources": [], "done": {}, "refined": []}

        def _tokens():
            for event, data in api_client.stream_events(
                f"/chats/{state['chat_id']}/messages",
                {"content": user_query, "llm_provider": get_llm_provider_override(user), "stream": True},
            ):
                if event == "token":
                    yield data
                elif event == "meta":
                    result["refined"] = data.get("refined_queries", [])
                elif event == "sources":
                    result["sources"] = data
                elif event == "done":
                    result["done"] = data
                elif event == "error":
                    st.toast(f"⚠️ {data.get('detail', 'The model stopped responding.')}")

        with st.chat_message("assistant"):
            with st.spinner(spinner_text):
                answer = _call(session_key, st.write_stream, _tokens())
            answer = answer if isinstance(answer, str) else "".join(map(str, answer or []))

            with st.expander("Search Transparency"):
                st.write("**Refined Queries:**", result["refined"])
                st.json(result["done"].get("timings", {}))
            if result["sources"]:
                with st.expander("Source Context"):
                    for d in result["sources"]:
                        st.markdown(f"**Page {d['page_number']}** (Score: {d.get('score') or 0:.2f})")
                        st.caption(d["chunk"])

        messages.append({"role": "assistant", "content": answer})
        # Keep only the most recent messages cached/rendered
        if len(messages) > settings.CHAT_RENDER_LIMIT:
            del messages[: len(messages) - settings.CHAT_RENDER_LIMIT]
            state["has_earlier"] = True
