"""Streamlit login/logout on top of the API (tokens kept in st.session_state)."""
from typing import Optional

import streamlit as st

from kanun_mitra.ui import api_client


class Authentication:
    """Session user: {"id", "username", "role"} (a cache; the API re-checks every request)."""

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        try:
            return api_client.login(username, password)
        except api_client.ApiError as e:
            st.error(f"Login is unavailable: {e.detail}")
            return None

    def check_session(self) -> bool:
        return "user" in st.session_state and "auth" in st.session_state

    def get_current_user(self) -> Optional[dict]:
        return st.session_state.get("user")

    def logout(self):
        """Revoke the refresh token, then clear ALL per-session data."""
        api_client.logout()
        st.session_state.clear()
        st.switch_page("app.py")
