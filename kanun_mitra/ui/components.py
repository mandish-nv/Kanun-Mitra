"""Shared page scaffolding: page config, auth guard, role-based sidebar navigation."""
import logging
import uuid
from pathlib import Path
from typing import Optional

import streamlit as st

from kanun_mitra.auth import Authentication
from kanun_mitra.config import settings
from kanun_mitra.db import session_scope

from kanun_mitra.services import audit as audit_svc
from kanun_mitra.services import authz
from kanun_mitra.services import users as user_svc
from kanun_mitra.services.errors import NotFound

# Derived from the single source of truth (services.authz.PAGE_ACCESS); kept for compatibility
ROLE_PAGES = {role: authz.allowed_pages(role) for role in sorted(authz.ALL_ROLES)}


def _page_key(page: Optional[str]) -> Optional[str]:
    """Normalise a page's __file__ (or 'pages/X.py') to the 'pages/X.py' key used by PAGE_ACCESS."""
    if not page:
        return None
    return f"pages/{Path(page).name}"


def init_page(title, page: Optional[str] = None):
    """Page config, login guard, role guard (when `page` is given) and the role-based sidebar.

    Pages call `init_page("Title", page=__file__)`; users whose role may not open the page are
    stopped here, even when they navigate by URL.
    """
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

    user = _refresh_session_user(auth.get_current_user())
    role = user["role"].lower()

    allowed_pages = authz.allowed_pages(role)

    # ---- Custom Sidebar ----
    with st.sidebar:
        st.title("⚖️ Kanun Mitra")

        st.markdown(f"**User:** {user['username']}")
        st.markdown(f"**Role:** `{role.upper()}`")

        if st.button("Logout", type="secondary", use_container_width=True):
            auth.logout()

        st.divider()
        st.caption("Navigation")

        for page_path, label in allowed_pages:
            st.page_link(page_path, label=label)

        if role in LLM_SELECTOR_ROLES:
            _render_llm_provider_selector()

    page_key = _page_key(page)
    if page_key and not authz.can_access_page(role, page_key):
        _audit_safely("auth.page_denied", user, {"page": page_key, "role": role})
        st.error("⛔ You don't have permission to access this page.")
        st.stop()

    return user


def _refresh_session_user(user: dict) -> dict:
    """Re-validate the session against the database on every run.

    Deactivated or deleted accounts are logged out immediately; role changes apply on the next
    interaction (the session's role is only a cache of the database).
    """
    try:
        user_id = uuid.UUID(str(user.get("id")))
        with session_scope() as session:
            current = user_svc.get_user(session, user_id)
    except NotFound:
        current = None
    except (ValueError, TypeError):  # malformed / legacy session without an id
        current = None
    except Exception as e:  # database unreachable: fail closed
        logging.error(f"Could not verify session user: {e}")
        st.error("Can't verify your session right now (database unavailable). Please try again shortly.")
        st.stop()

    if current is None or not current.is_active:
        st.session_state.clear()
        st.warning("Your session has ended. Please log in again.")
        st.page_link("app.py", label="Go to login")
        st.stop()

    fresh = current.to_session()
    if fresh != user:
        st.session_state["user"] = fresh
        if fresh["role"] != user.get("role"):
            st.session_state.pop("llm_provider", None)
            clear_org_caches()
    return fresh


def _audit_safely(action: str, user: dict, details: dict) -> None:
    try:
        with session_scope() as session:
            audit_svc.log_event(session, action, actor_id=uuid.UUID(user["id"]), details=details)
    except Exception as e:
        logging.warning(f"Could not write audit event {action}: {e}")


def current_user_id(user: dict) -> uuid.UUID:
    return uuid.UUID(user["id"])


@st.cache_data(ttl=30, show_spinner=False)
def _cached_queryable_orgs(user_id: str, role: str) -> list[dict]:
    with session_scope() as session:
        return [{"id": str(o.id), "name": o.name} for o in authz.queryable_orgs(session, uuid.UUID(user_id), role)]


def queryable_orgs(user: dict) -> list[dict]:
    """Organizations the user may query (cached briefly to keep reruns cheap)."""
    return _cached_queryable_orgs(user["id"], user["role"].lower())


def clear_org_caches() -> None:
    _cached_queryable_orgs.clear()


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
