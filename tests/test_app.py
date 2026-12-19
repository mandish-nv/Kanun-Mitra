from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _login(username, password):
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.text_input(key="login_username").input(username)
    at.text_input(key="login_password").input(password)
    at.button[0].click().run()
    return at


def test_login_form_renders():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.text_input(key="login_username") is not None


def test_bad_credentials_show_error():
    at = _login("admin1", "wrong")
    assert any("Invalid credentials" in e.value for e in at.error)
    assert "user" not in at.session_state


def test_good_credentials_set_session():
    at = _login("admin1", "admin123")
    assert at.session_state["user"] == {"username": "admin1", "role": "admin"}
