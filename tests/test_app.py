"""Streamlit pages driven by AppTest. The UI talks to a real in-process API (TestClient) backed by the
test Postgres database, an in-memory Qdrant and a fake LLM."""
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from tests.api.conftest import PASSWORDS
from tests.fakes import install_fake_backend

APP = str(Path(__file__).resolve().parents[1] / "app.py")

PAGES = {
    "pages/Legal_Assistant.py": {"user", "employee", "admin", "developer"},
    "pages/Organization_Assistant.py": {"employee", "admin", "developer"},
    "pages/Document_Ingestion.py": {"admin", "developer"},
    "pages/Rule_Generator.py": {"admin", "developer"},
    "pages/Developer_Dashboard.py": {"developer"},
}
ROLE_USERS = {"user": "user1", "employee": "employee1", "admin": "admin1", "developer": "developer"}


@pytest.fixture(autouse=True)
def ui_api(monkeypatch):
    """Route the UI's HTTP client to an in-process API."""
    from kanun_mitra.api.app import create_app
    from kanun_mitra.ui import api_client

    _, llm = install_fake_backend(monkeypatch)
    client = TestClient(create_app(warm_models=False))
    api_client.set_client_factory(lambda: client)
    yield client
    api_client.set_client_factory(None)


def _login(username, password):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input(key="login_username").input(username)
    at.text_input(key="login_password").input(password)
    at.button[0].click().run()
    return at


def _page_as(session_user, page="pages/Legal_Assistant.py", client=None):
    """Open `page` as an already logged-in user (tokens obtained from the API)."""
    from kanun_mitra.ui import api_client

    http = client or api_client._http()
    r = http.post("/api/v1/auth/token", data={"username": session_user["username"],
                                              "password": PASSWORDS[session_user["username"]]})
    assert r.status_code == 200, r.text
    pair = r.json()
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["auth"] = {"access_token": pair["access_token"], "refresh_token": pair["refresh_token"]}
    at.session_state["user"] = {k: str(v) for k, v in pair["user"].items()}
    at.switch_page(page)
    return at.run()


def _denied(at):
    return any("permission" in e.value for e in at.error)


def test_login_form_renders():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert at.text_input(key="login_username") is not None


def test_bad_credentials_show_error(seeded):
    at = _login("admin1", "wrong-password")
    assert any("Invalid credentials" in e.value for e in at.error)
    assert "user" not in at.session_state


def test_good_credentials_set_session(seeded):
    at = _login("admin1", "admin123")
    user = at.session_state["user"]
    assert user["username"] == "admin1" and user["role"] == "admin" and user["id"] == seeded["admin1"]["id"]
    assert "password" not in user
    assert set(at.session_state["auth"]) == {"access_token", "refresh_token"}


@pytest.mark.parametrize("role", list(ROLE_USERS))
def test_page_access_matrix(seeded, role):
    user = seeded[ROLE_USERS[role]]
    for page, roles in PAGES.items():
        at = _page_as(user, page)
        assert not at.exception, (role, page, at.exception)
        assert _denied(at) == (role not in roles), (role, page)


def test_logout_clears_everything_and_revokes_the_refresh_token(seeded, ui_api):
    at = _page_as(seeded["admin1"])
    refresh = at.session_state["auth"]["refresh_token"]
    at.session_state["organization_messages"] = {"messages": ["secret"]}
    at.session_state["generated_rules"] = {"rules": "secret"}
    at.sidebar.button[0].click().run()  # Logout
    for key in ("user", "auth", "organization_messages", "generated_rules", "messages", "llm_provider"):
        assert key not in at.session_state
    assert ui_api.post("/api/v1/auth/refresh", json={"refresh_token": refresh}).status_code == 401


def test_llm_selector_only_for_admin_and_developer(seeded):
    for role, expected in [("user", 0), ("employee", 0), ("admin", 1), ("developer", 1)]:
        at = _page_as(seeded[ROLE_USERS[role]])
        assert not at.exception
        assert len(at.sidebar.selectbox) == expected, role


def test_llm_selector_consecutive_changes_and_page_switch(seeded):
    at = _page_as(seeded["developer"])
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


def test_dashboard_creates_org_and_assigns_owner(seeded, db):
    from kanun_mitra.db.models import MemberRole
    from kanun_mitra.services import organizations as org_svc

    at = _page_as(seeded["developer"], "pages/Developer_Dashboard.py")
    at.text_input(key="new_org_name").input("Gamma Hospital")
    at.button(key="FormSubmitter:create_org-Create").click().run()
    assert not at.exception
    assert any("Gamma Hospital" in s.value for s in at.success)

    with db() as s:
        gamma = next(o for o in org_svc.list_orgs(s) if o.name == "Gamma Hospital")
    at.selectbox(key="edit_org").select(str(gamma.id)).run()
    at.multiselect(key=f"owners_{gamma.id}").select(seeded["admin1"]["id"]).run()
    at.button(key=f"save_owners_{gamma.id}").click().run()
    assert not at.exception
    with db() as s:
        owners = [m.username for m in org_svc.list_members(s, gamma.id) if m.member_role == MemberRole.OWNER]
    assert owners == ["admin1"]


def test_admin_ingestion_lists_only_owned_orgs(seeded, db):
    from kanun_mitra.services import organizations as org_svc

    with db() as s:
        org_svc.create_org(s, "Not Mine Ltd")
    at = _page_as(seeded["admin1"], "pages/Document_Ingestion.py")
    assert not at.exception and not _denied(at)
    assert len(at.radio) == 0  # admins can't choose the legal knowledge base
    org_select = [sb for sb in at.selectbox if sb.label == "Organization"][0]
    assert org_select.options == ["Default Organization"]

    dev = _page_as(seeded["developer"], "pages/Document_Ingestion.py")
    assert dev.radio[0].options == ["⚖️ Legal knowledge base", "🏢 Organization"]


def test_chat_renders_at_most_limit_messages(seeded, db):
    from kanun_mitra.config import settings
    from kanun_mitra.db.models import AssistantKind
    from kanun_mitra.services import chat as chat_svc
    from kanun_mitra.services import organizations as org_svc

    emp_id = uuid.UUID(seeded["employee1"]["id"])
    with db() as s:
        org = org_svc.get_org_by_slug(s, "default-organization")
        chat = chat_svc.get_or_create_latest_session(s, emp_id, AssistantKind.ORGANIZATION, org.id)
        for i in range(30):
            chat_svc.add_message(s, chat.id, emp_id, "user" if i % 2 == 0 else "assistant", f"message {i}")

    at = _page_as(seeded["employee1"], "pages/Organization_Assistant.py")
    assert not at.exception
    assert len(at.chat_message) == settings.CHAT_RENDER_LIMIT
    assert at.chat_message[-1].markdown[0].value == "message 29"
    earlier = at.button(key="organization_messages_earlier")
    earlier.click().run()
    assert len(at.chat_message) == 30


def test_deactivated_user_is_logged_out_on_next_run(seeded, db):
    from kanun_mitra.services import users as user_svc

    at = _page_as(seeded["employee1"], "pages/Organization_Assistant.py")
    assert not at.exception and not _denied(at)
    with db() as s:
        user_svc.set_active(s, uuid.UUID(seeded["employee1"]["id"]), False)
    at.run()
    assert "user" not in at.session_state
    assert any("session has ended" in w.value for w in at.warning)
    assert not at.chat_input


def test_demoted_developer_loses_dashboard_immediately(seeded, db):
    from kanun_mitra.services import users as user_svc

    at = _page_as(seeded["developer"], "pages/Developer_Dashboard.py")
    assert not at.exception and not _denied(at)
    with db() as s:
        user_svc.set_role(s, uuid.UUID(seeded["developer"]["id"]), "user")
    at.run()
    assert _denied(at)
    assert at.session_state["user"]["role"] == "user"


def test_new_chat_reuses_an_empty_session(seeded, db):
    from kanun_mitra.db.models import AssistantKind
    from kanun_mitra.services import chat as chat_svc

    user_id = uuid.UUID(seeded["user1"]["id"])
    at = _page_as(seeded["user1"])
    for _ in range(3):
        at.button(key="messages_new").click().run()
    with db() as s:
        assert len(chat_svc.list_sessions(s, user_id, AssistantKind.LEGAL)) == 1


def test_chat_streams_answer_and_persists(seeded, db):
    from kanun_mitra.db.models import AssistantKind
    from kanun_mitra.services import chat as chat_svc

    at = _page_as(seeded["user1"])
    at.chat_input[0].set_value("What is the notice period?").run()
    assert not at.exception
    assert at.chat_message[-1].markdown[0].value.startswith("No matching content")  # empty knowledge base
    with db() as s:
        (chat,) = chat_svc.list_sessions(s, uuid.UUID(seeded["user1"]["id"]), AssistantKind.LEGAL)
        msgs = chat_svc.get_messages(s, chat.id, uuid.UUID(seeded["user1"]["id"]))
    assert [m["role"] for m in msgs] == ["user", "assistant"]


def test_expired_access_token_is_refreshed_transparently(seeded):
    at = _page_as(seeded["user1"])
    old_refresh = at.session_state["auth"]["refresh_token"]
    at.session_state["auth"] = {**at.session_state["auth"], "access_token": "expired.or.garbage"}
    at.run()
    assert not at.exception and "user" in at.session_state
    assert at.session_state["auth"]["refresh_token"] != old_refresh  # rotated


def test_api_unreachable_shows_error(seeded, monkeypatch):
    import httpx

    from kanun_mitra.ui import api_client

    at = _page_as(seeded["user1"])
    api_client.set_client_factory(lambda: httpx.Client(base_url="http://127.0.0.1:9", timeout=1))
    at.run()
    assert any("unreachable" in e.value for e in at.error)
