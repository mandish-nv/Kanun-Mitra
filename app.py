"""Kanun Mitra entrypoint: login screen. Run with `streamlit run app.py`."""
import time

import streamlit as st

from kanun_mitra.ui.auth import Authentication
from kanun_mitra.config.settings import ASSETS_DIR

# Global Page Config for the Login Screen
st.set_page_config(
    page_title="Kanun Mitra",
    page_icon="⚖️",
    layout="wide"
)

auth = Authentication()
is_logged_in = auth.check_session()

# Logic to hide sidebar on login
if not is_logged_in:
    st.markdown("<style>[data-testid='stSidebar'] {display: none;}</style>", unsafe_allow_html=True)
else:
    # This CSS finds the navigation list and hides the first item (app.py)
    st.markdown("""
        <style>
            [data-testid="stSidebarNav"] ul li:first-child {
                display: none;
            }
        </style>
    """, unsafe_allow_html=True)
    

def main():
    if is_logged_in:
        # Redirect to the main functional page after login
        st.switch_page("pages/Legal_Assistant.py")
    else:
        # Login Form logic
        left_col, right_col = st.columns([2, 1])
        with left_col:
            try:
                st.image(str(ASSETS_DIR / "images" / "RobotLaw.png"), width=580)
            except Exception:
                st.info("Legal AI System Ready")
        with right_col:
            st.markdown('<h1 style="text-align: center; color: #ffffff;">⚖️ Kanun Mitra</h1>', unsafe_allow_html=True)
            st.markdown('<h3 style="text-align: center; color: #ffffff;">Legal Assistance Portal</h3>', unsafe_allow_html=True)
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter your username", key="login_username")
                password = st.text_input("Password", type="password", placeholder="Enter your password", key="login_password")
                if st.form_submit_button("LOGIN", use_container_width=True, type="primary"):
                    user = auth.authenticate(username, password)
                    if user:
                        st.session_state['user'] = user
                        st.success(f"Welcome, {user['username']}!")
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error("Invalid credentials!")

if __name__ == "__main__":
    main()