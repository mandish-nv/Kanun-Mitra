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


def _page_as(role):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["user"] = {"username": role, "role": role}
    at.switch_page("pages/Legal_Assistant.py")
    return at.run()


def test_llm_selector_only_for_admin_and_developer():
    for role, expected in [("user", 0), ("employee", 0), ("admin", 1), ("developer", 1)]:
        at = _page_as(role)
        assert not at.exception
        assert len(at.sidebar.selectbox) == expected, role


def test_llm_selector_consecutive_changes_and_page_switch():
    at = _page_as("developer")
    at.sidebar.selectbox[0].select("ollama").run()
    assert at.session_state["llm_provider"] == "ollama"
    at.sidebar.selectbox[0].select("auto").run()  # immediately after, no intervening rerun
    assert at.session_state["llm_provider"] == "auto"
    assert at.sidebar.selectbox[0].value == "auto"

    at.switch_page("pages/Rule_Generator.py")
    at.run()
    assert at.sidebar.selectbox[0].value == "auto"

    at.sidebar.selectbox[0].select("default").run()
    assert at.session_state["llm_provider"] is None
