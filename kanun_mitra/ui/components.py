"""Shared page scaffolding: page config, auth guard, role-based sidebar navigation."""
from typing import Optional

import streamlit as st

from kanun_mitra.auth import Authentication
from kanun_mitra.config import settings

ROLE_PAGES = {
    "user": [
        ("pages/Legal_Assistant.py", "📜 Legal Assistant"),
    ],
    "admin": [
        ("pages/Legal_Assistant.py", "📜 Legal Assistant"),
        ("pages/Organization_Assistant.py", "🏢 Organization Assistant"),
        ("pages/Document_Ingestion.py", "📄 Document Ingestion"),
        ("pages/Rule_Generator.py", "⚙️ Rule Generator"),
    ],
    "developer": [
        ("pages/Legal_Assistant.py", "📜 Legal Assistant"),
        ("pages/Organization_Assistant.py", "🏢 Organization Assistant"),
        ("pages/Document_Ingestion.py", "📄 Document Ingestion"),
        ("pages/Rule_Generator.py", "⚙️ Rule Generator"),
    ],
    "employee": [
        ("pages/Legal_Assistant.py", "📜 Legal Assistant"),
        ("pages/Organization_Assistant.py", "🏢 Organization Assistant"),
    ],
}


def init_page(title):
    # MUST be first Streamlit call
    st.set_page_config(
        page_title=f"⚖️ Kanun Mitra - {title}",
        layout="wide"
    )

    # ---- Hide Streamlit default navigation ----
    st.markdown(
        """
        <style>
            [data-testid="stSidebarNav"] {
                display: none;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

    auth = Authentication()
    if not auth.check_session():
        st.warning("Please login to access this page.")
        st.stop()

    user = auth.get_current_user()
    role = user["role"].lower()

    allowed_pages = ROLE_PAGES.get(role, [])

    # ---- Custom Sidebar ----
    with st.sidebar:
        st.title("⚖️ Kanun Mitra")

        st.markdown(f"**User:** {user['username']}")
        st.markdown(f"**Role:** `{role.upper()}`")

        if st.button("Logout", type="secondary", use_container_width=True):
            auth.logout()
            st.rerun()

        st.divider()
        st.caption("Navigation")

        for page_path, label in allowed_pages:
            st.page_link(page_path, label=label)

        if role in LLM_SELECTOR_ROLES:
            _render_llm_provider_selector()

    return user


# ---- LLM provider override (admin/developer only) ----
LLM_SELECTOR_ROLES = {"admin", "developer"}
_DEFAULT_OPTION = "default"


_WIDGET_KEY = "_llm_provider_widget"


def _sync_llm_provider():
    choice = st.session_state.get(_WIDGET_KEY, _DEFAULT_OPTION)
    st.session_state["llm_provider"] = None if choice == _DEFAULT_OPTION else choice


def _render_llm_provider_selector():
    st.divider()
    st.caption("LLM")
    options = [_DEFAULT_OPTION, *settings.LLM_PROVIDERS]
    # `llm_provider` is the source of truth; seed the keyed widget from it on every run so the
    # choice survives page switches (widget state is dropped when a page doesn't render it).
    current = st.session_state.get("llm_provider") or _DEFAULT_OPTION
    st.session_state[_WIDGET_KEY] = current if current in options else _DEFAULT_OPTION
    st.selectbox(
        "LLM provider",
        options=options,
        key=_WIDGET_KEY,
        on_change=_sync_llm_provider,
        format_func=lambda o: f"Default (.env: {settings.LLM_PROVIDER})" if o == _DEFAULT_OPTION else o,
        help="auto = Gemini, falling back to local Ollama when Gemini is unavailable.",
    )


def get_llm_provider_override(user: Optional[dict]) -> Optional[str]:
    """Return the session's provider override, honoured only for admin/developer roles."""
    if not user or user.get("role", "").lower() not in LLM_SELECTOR_ROLES:
        return None
    return st.session_state.get("llm_provider")
