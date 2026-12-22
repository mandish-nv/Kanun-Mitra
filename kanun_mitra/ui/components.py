"""Shared page scaffolding: page config, login + role guard (via the API), sidebar navigation."""
import time
from pathlib import Path
from typing import Optional

import streamlit as st

from kanun_mitra.ui import api_client
from kanun_mitra.ui.auth import Authentication

_ORG_CACHE_KEY = "_orgs_cache"
_ORG_CACHE_TTL = 30  # seconds; the API re-checks access on every request anyway
_PROVIDERS_KEY = "_llm_providers"


def _page_key(page: Optional[str]) -> Optional[str]:
    """Normalise a page's __file__ (or 'pages/X.py') to the 'pages/X.py' key used by the API."""
    if not page:
        return None
    return f"pages/{Path(page).name}"


def end_session(message: str = "Your session has ended. Please log in again.") -> None:
    st.session_state.clear()
    st.warning(message)
    st.page_link("app.py", label="Go to login")
    st.stop()


def api_call(fn, *args, **kwargs):
    """Run an API call; an expired login ends the session, other errors are shown and stop the page."""
    try:
        return fn(*args, **kwargs)
    except api_client.SessionExpired:
        end_session()
    except api_client.ApiError as e:
        st.error(f"⚠️ {e.detail}")
        st.stop()


def init_page(title, page: Optional[str] = None):
    """Page config, login guard, role guard (when `page` is given) and the role-based sidebar.

    Every run asks the API who the user is (`GET /me`), so deactivation and role changes apply
    immediately; the API also decides (and audits) whether `page` may be opened.
    """
    # MUST be first Streamlit call
    st.set_page_config(page_title=f"⚖️ Kanun Mitra - {title}", layout="wide")

    # ---- Hide Streamlit default navigation ----
    st.markdown("<style>[data-testid='stSidebarNav'] {display: none;}</style>", unsafe_allow_html=True)

    auth = Authentication()
    if not auth.check_session():
        st.warning("Please login to access this page.")
        st.stop()

    page_key = _page_key(page)
    me = api_call(api_client.get, "/me", page=page_key)
    previous = st.session_state.get("user") or {}
    user = {"id": str(me["id"]), "username": me["username"], "role": me["role"]}
    if user != previous:
        st.session_state["user"] = user
        if user["role"] != previous.get("role"):
            st.session_state.pop("llm_provider", None)
            clear_org_caches()

    with st.sidebar:
        st.title("⚖️ Kanun Mitra")
        st.markdown(f"**User:** {user['username']}")
        st.markdown(f"**Role:** `{user['role'].upper()}`")
        if st.button("Logout", type="secondary", use_container_width=True):
            auth.logout()
        st.divider()
        st.caption("Navigation")
        for p in me["pages"]:
            st.page_link(p["path"], label=p["label"])
        if me["can_select_llm"]:
            _render_llm_provider_selector()

    if page_key and not me.get("page_allowed", True):
        st.error("⛔ You don't have permission to access this page.")
        st.stop()
    return user


def queryable_orgs(user: dict) -> list[dict]:
    """Organizations the user may query, cached briefly in the session to keep reruns cheap."""
    cached = st.session_state.get(_ORG_CACHE_KEY)
    if cached and cached[0] == user["id"] and time.monotonic() - cached[1] < _ORG_CACHE_TTL:
        return cached[2]
    orgs = [{"id": str(o["id"]), "name": o["name"]} for o in api_call(api_client.get, "/me/orgs")]
    st.session_state[_ORG_CACHE_KEY] = (user["id"], time.monotonic(), orgs)
    return orgs


def clear_org_caches() -> None:
    st.session_state.pop(_ORG_CACHE_KEY, None)


# ---- LLM provider override (admin/developer only; the API ignores it for other roles) ----
_DEFAULT_OPTION = "default"
_WIDGET_KEY = "_llm_provider_widget"


def _sync_llm_provider():
    choice = st.session_state.get(_WIDGET_KEY, _DEFAULT_OPTION)
    st.session_state["llm_provider"] = None if choice == _DEFAULT_OPTION else choice


def _providers() -> dict:
    if _PROVIDERS_KEY not in st.session_state:
        st.session_state[_PROVIDERS_KEY] = api_call(api_client.get, "/meta/llm-providers")
    return st.session_state[_PROVIDERS_KEY]


def _render_llm_provider_selector():
    st.divider()
    st.caption("LLM")
    info = _providers()
    options = [_DEFAULT_OPTION, *info["options"]]
    # `llm_provider` is the source of truth; seed the keyed widget from it on every run so the
    # choice survives page switches (widget state is dropped when a page doesn't render it).
    current = st.session_state.get("llm_provider") or _DEFAULT_OPTION
    st.session_state[_WIDGET_KEY] = current if current in options else _DEFAULT_OPTION
    st.selectbox(
        "LLM provider",
        options=options,
        key=_WIDGET_KEY,
        on_change=_sync_llm_provider,
        format_func=lambda o: f"Default (server: {info['default']})" if o == _DEFAULT_OPTION else o,
        help="auto = Gemini, falling back to local Ollama when Gemini is unavailable.",
    )


def get_llm_provider_override(user: Optional[dict]) -> Optional[str]:
    """The session's provider choice (the API honours it only for admin/developer)."""
    if not user:
        return None
    return st.session_state.get("llm_provider")
