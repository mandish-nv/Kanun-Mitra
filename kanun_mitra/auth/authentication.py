"""Postgres-backed authentication with role-based session handling (bcrypt-hashed passwords)."""
import logging
import uuid
from typing import Optional

import streamlit as st

from kanun_mitra.db import session_scope
from kanun_mitra.services import users as user_svc
from kanun_mitra.services.audit import log_event


class Authentication:
    """Thin Streamlit adapter over `services.users`. Session user: {"id", "username", "role"}."""

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        """Return the session-safe user dict for valid, active credentials; otherwise None."""
        try:
            with session_scope() as session:
                user = user_svc.authenticate(session, username, password)
                return user.to_session() if user else None
        except Exception as e:
            logging.error(f"Authentication failed due to a database error: {e}")
            st.error("Login is unavailable: cannot reach the user database.")
            return None

    def check_session(self) -> bool:
        """Check if user is logged in"""
        return 'user' in st.session_state

    def get_current_user(self) -> Optional[dict]:
        """Get current logged in user"""
        return st.session_state.get('user')

    @staticmethod
    def current_user_id() -> Optional[uuid.UUID]:
        user = st.session_state.get('user')
        return uuid.UUID(user["id"]) if user and user.get("id") else None

    def logout(self):
        """Logout user and clear ALL per-session data (chats, rule books, provider override, ...)."""
        user_id = self.current_user_id()
        if user_id is not None:
            try:
                with session_scope() as session:
                    log_event(session, "auth.logout", actor_id=user_id, target_type="user", target_id=user_id)
            except Exception as e:
                logging.warning(f"Could not audit logout: {e}")
        st.session_state.clear()
        # Redirecting to the main entry point (app.py)
        st.switch_page("app.py")
