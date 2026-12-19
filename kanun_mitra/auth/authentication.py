"""Simple JSON-file based authentication with role-based session handling."""
import json
import os

import streamlit as st

from kanun_mitra.config.settings import USERS_FILE


class Authentication:
    def __init__(self, users_file: str | os.PathLike = USERS_FILE):
        # Resolved relative to the project root (resources/users.json), not the CWD
        self.users_file = users_file
        self.users = self.load_users()
    
    def load_users(self) -> list:
        """Load users from JSON file"""
        try:
            with open(self.users_file, 'r') as f:
                data = json.load(f)
                return data.get('users', [])
        except FileNotFoundError:
            # Create default users file
            default_users = {
                "users": [
                    {
                        "username": "user1",
                        "password": "user123",
                        "role": "user"
                    },
                    {
                        "username": "admin1",
                        "password": "admin123",
                        "role": "admin"
                    },
                    {
                        "username": "employee1",
                        "password": "employee123",
                        "role": "employee"
                    },
                    {
                        "username": "developer",
                        "password": "developer123",
                        "role": "developer"
                    }
                ]
            }
            with open(self.users_file, 'w') as f:
                json.dump(default_users, f, indent=2)
            return default_users['users']
        except json.JSONDecodeError:
            st.error("Error reading user database!")
            return []
    
    def authenticate(self, username: str, password: str):
        """Authenticate user credentials"""
        for user in self.users:
            if user['username'] == username and user['password'] == password:
                # Don't return password in user data
                user_copy = user.copy()
                if 'password' in user_copy:
                    del user_copy['password']
                return user_copy
        return None
    
    def check_session(self) -> bool:
        """Check if user is logged in"""
        return 'user' in st.session_state
    
    def get_current_user(self):
        """Get current logged in user"""
        return st.session_state.get('user')
    
    def logout(self):
        """Logout user"""
        if 'user' in st.session_state:
            del st.session_state['user']
        # Clear any other session data (like chat history)
        if 'messages' in st.session_state:
            st.session_state.messages = []
        # Drop any per-session LLM provider override (admin/developer only)
        st.session_state.pop('llm_provider', None)
        st.session_state.pop('_llm_provider_widget', None)
        
        # Redirecting to the main entry point (app.py)
        st.switch_page("app.py")