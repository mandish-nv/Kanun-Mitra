"""Chats (SSE), documents, rule books, admin endpoints, error mapping, OpenAPI contract."""
import json
import os
import uuid
from pathlib import Path

import pytest

from tests.api.conftest import parse_sse

API = "/api/v1"
SNAPSHOT = Path(__file__).with_name("openapi_snapshot.json")


@pytest.fixture
def legal_doc(api, as_user, make_pdf):
    pdf = make_pdf(["# Labour Act\nOvertime is paid at one and a half times the normal wage.",
                    "# Labour Act\nAnnual leave is eighteen days per year."], name="labour.pdf")
    r = api.post(f"{API}/documents", headers=as_user("developer"), data={"target": "legal"},
                 files=[("files", ("labour.pdf", pdf.read_bytes(), "application/pdf"))])
    return r.json()["files"][0]["document_id"]


# ---------------- chats ----------------
def test_sse_event_order_history_and_persistence(api, as_user, backend, legal_doc):
    _, llm = backend
    h = as_user("user1")
    chat = api.post(f"{API}/chats", headers=h, json={"assistant": "legal"}).json()
    first = parse_sse(api.post(f"{API}/chats/{chat['id']}/messages", headers=h,
                               json={"content": "How is overtime paid?"}).text)
    assert [e for e, _ in first][0] == "meta" and [e for e, _ in first][-2:] == ["sources", "done"]
    done = first[-1][1]
    assert done["message_id"] and done["llm_provider"] == "ollama" and "total_ms" in done["timings"]
    assert first[0][1]["refined_queries"][0] == "How is overtime paid?"

    # the follow-up's prompts include the previous turn as conversation history
    parse_sse(api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": "And leave?"}).text)
    assert any("CONVERSATION HISTORY" in p and "How is overtime paid?" in p for p in llm.prompts)
    assert any("Conversation so far" in p for p in llm.prompts)  # query refinement saw it too

    msgs = api.get(f"{API}/chats/{chat['id']}/messages", headers=h).json()
    assert msgs["total"] == 4 and [m["role"] for m in msgs["messages"]] == ["user", "assistant"] * 2
    assert msgs["messages"][1]["sources"][0]["source_file"] == "labour.pdf"
    last = api.get(f"{API}/chats/{chat['id']}/messages", headers=h, params={"last": 1}).json()
    assert len(last["messages"]) == 1 and last["total"] == 4


def test_json_mode_and_provider_override_only_for_privileged_roles(api, as_user, monkeypatch, legal_doc):
    from kanun_mitra.api import chat_stream

    seen = []
    real = chat_stream.prepare_answer

    def spy(q, history, collection, provider, org):
        seen.append(provider)
        return real(q, history, collection, provider, org)

    monkeypatch.setattr(chat_stream, "prepare_answer", spy)
    for user, expected in (("user1", None), ("developer", "ollama")):
        h = as_user(user)
        chat = api.post(f"{API}/chats", headers=h, json={"assistant": "legal"}).json()
        r = api.post(f"{API}/chats/{chat['id']}/messages", headers=h,
                     json={"content": "overtime?", "llm_provider": "ollama", "stream": False})
        assert r.status_code == 200 and r.json()["answer"].startswith("ANSWER to")
        assert seen[-1] == expected


def test_stream_failure_mid_answer_keeps_partial_answer(api, as_user, backend, legal_doc):
    _, llm = backend
    llm.fail_stream_after = 2
    h = as_user("user1")
    chat = api.post(f"{API}/chats", headers=h, json={"assistant": "legal"}).json()
    events = parse_sse(api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": "overtime?"}).text)
    names = [e for e, _ in events]
    assert "error" in names and names[-1] == "done"
    saved = api.get(f"{API}/chats/{chat['id']}/messages", headers=h).json()["messages"][-1]["content"]
    assert saved.startswith("ANSWER to") and "interrupted" in saved


def test_new_chat_mode_reuses_an_empty_chat(api, as_user):
    h = as_user("user1")
    a = api.post(f"{API}/chats", headers=h, json={"assistant": "legal", "mode": "new"}).json()
    b = api.post(f"{API}/chats", headers=h, json={"assistant": "legal", "mode": "new"}).json()
    assert a["id"] == b["id"]
    assert len(api.get(f"{API}/chats", headers=h, params={"assistant": "legal"}).json()) == 1


def test_question_validation(api, as_user):
    h = as_user("user1")
    chat = api.post(f"{API}/chats", headers=h, json={"assistant": "legal"}).json()
    assert api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": ""}).status_code == 422
    assert api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": "x" * 4001}).status_code == 422


# ---------------- documents ----------------
def test_upload_duplicates_rejections_and_size_limit(api, as_user, monkeypatch, make_pdf):
    from kanun_mitra.config import settings

    h = as_user("developer")
    data = make_pdf(["# Labour Act\nOvertime is paid at one and a half times the normal wage."]).read_bytes()
    first = api.post(f"{API}/documents", headers=h, data={"target": "legal"},
                     files=[("files", ("labour.pdf", data, "application/pdf"))]).json()["files"]
    r = api.post(f"{API}/documents", headers=h, data={"target": "legal"},
                 files=[("files", ("again.pdf", data, "application/pdf")),
                        ("files", ("notes.txt", b"plain text", "text/plain"))]).json()["files"]
    assert first[0]["status"] == "processing"
    assert [f["status"] for f in r] == ["duplicate", "rejected"]

    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 0)
    big = api.post(f"{API}/documents", headers=h, data={"target": "legal"},
                   files=[("files", ("big.pdf", b"%PDF" + b"x" * 10, "application/pdf"))])
    assert big.status_code == 413

    bad_target = api.post(f"{API}/documents", headers=h, data={"target": "organization"},
                          files=[("files", ("x.pdf", b"%PDF", "application/pdf"))])
    assert bad_target.status_code == 422


def test_failed_background_ingestion_is_reported_and_clean(api, as_user, backend):
    client, _ = backend
    h = as_user("developer")
    r = api.post(f"{API}/documents", headers=h, data={"target": "legal"},
                 files=[("files", ("broken.pdf", b"%PDF-1.4 but not really a pdf", "application/pdf"))])
    doc_id = r.json()["files"][0]["document_id"]
    doc = api.get(f"{API}/documents/{doc_id}", headers=h).json()
    assert doc["status"] == "failed" and doc["error"]
    from kanun_mitra.config import settings

    if client.collection_exists(settings.COLLECTION_NAME):
        assert client.count(settings.COLLECTION_NAME).count == 0


def test_delete_document(api, as_user, backend, legal_doc):
    client, _ = backend
    from kanun_mitra.config import settings

    h = as_user("developer")
    assert client.count(settings.COLLECTION_NAME).count > 0
    assert api.delete(f"{API}/documents/{legal_doc}", headers=h).status_code == 204
    assert client.count(settings.COLLECTION_NAME).count == 0
    assert api.get(f"{API}/documents/{legal_doc}", headers=h).json()["status"] == "deleted"
    assert api.delete(f"{API}/documents/{uuid.uuid4()}", headers=h).status_code == 404


# ---------------- rule books ----------------
def test_rule_book_generate_list_open(api, as_user, legal_doc):
    h = as_user("admin1")
    industries = api.get(f"{API}/meta/industries", headers=h).json()
    book = api.post(f"{API}/rulebooks", headers=h, json={"industry": industries[0], "requirements": "overtime"}).json()
    assert book["saved"] and book["rules"].startswith("# Rule Book") and book["audit"] == "AUDIT: compliant"
    listed = api.get(f"{API}/rulebooks", headers=h).json()
    assert [b["id"] for b in listed] == [book["id"]]
    opened = api.get(f"{API}/rulebooks/{book['id']}", headers=h).json()
    assert opened["rules"] == book["rules"]
    assert api.get(f"{API}/rulebooks/{book['id']}", headers=as_user("developer")).status_code == 404  # not theirs
    assert api.post(f"{API}/rulebooks", headers=h, json={"industry": "Nope", "requirements": "x"}).status_code == 422


def test_rule_book_without_laws_is_not_saved(api, as_user):
    h = as_user("developer")
    industry = api.get(f"{API}/meta/industries", headers=h).json()[0]
    book = api.post(f"{API}/rulebooks", headers=h, json={"industry": industry, "requirements": "x"}).json()
    assert not book["saved"] and book["id"] is None


# ---------------- admin + error mapping ----------------
def test_admin_flow_and_error_mapping(api, as_user, seeded):
    h = as_user("developer")
    org = api.post(f"{API}/admin/orgs", headers=h, json={"name": "Gamma Hospital"})
    assert org.status_code == 201
    org = org.json()
    assert api.post(f"{API}/admin/orgs", headers=h, json={"name": "Gamma Hospital"}).status_code == 409
    assert api.patch(f"{API}/admin/orgs/{uuid.uuid4()}", headers=h, json={"name": "x"}).status_code == 404

    owners = api.put(f"{API}/admin/orgs/{org['id']}/owners", headers=h, json={"user_ids": [seeded["admin1"]["id"]]})
    assert [m["username"] for m in owners.json()["members"]] == ["admin1"]
    # a non-admin can't own (service ValidationError -> 422)
    assert api.put(f"{API}/admin/orgs/{org['id']}/owners", headers=h,
                   json={"user_ids": [seeded["user1"]["id"]]}).status_code == 422
    assert api.put(f"{API}/admin/orgs/{org['id']}/owners", headers=h, json={"user_ids": []}).json()["members"] == []

    renamed = api.patch(f"{API}/admin/orgs/{org['id']}", headers=h, json={"name": "Gamma Clinic", "is_active": False})
    assert renamed.json()["name"] == "Gamma Clinic" and renamed.json()["is_active"] is False

    user = api.post(f"{API}/admin/users", headers=h, json={"username": "emp2", "password": "short", "role": "employee"})
    assert user.status_code == 422
    user = api.post(f"{API}/admin/users", headers=h,
                    json={"username": "emp2", "password": "long-enough", "role": "employee"}).json()
    member = api.put(f"{API}/admin/memberships/{user['id']}", headers=h, json={"organization_id": org["id"]}).json()
    assert member["organization_name"] == "Gamma Clinic"
    assert any(m["username"] == "emp2" for m in api.get(f"{API}/admin/memberships", headers=h).json())
    promoted = api.patch(f"{API}/admin/users/{user['id']}", headers=h, json={"role": "admin"}).json()
    assert promoted["role"] == "admin"
    assert api.put(f"{API}/admin/users/{user['id']}/password", headers=h, json={"password": "another-pass"}).status_code == 204
    # developers can't change or deactivate themselves (PermissionDenied -> 403)
    assert api.patch(f"{API}/admin/users/{seeded['developer']['id']}", headers=h,
                     json={"is_active": False}).status_code == 403

    audit = api.get(f"{API}/admin/audit", headers=h, params={"page_size": 5}).json()
    assert audit["total"] > 5 and len(audit["events"]) == 5


def test_unexpected_errors_do_not_leak_details(api, as_user, monkeypatch):
    from kanun_mitra.services import organizations as org_svc

    def boom(*a, **kw):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(org_svc, "list_orgs", boom)
    from fastapi.testclient import TestClient

    from kanun_mitra.api.app import create_app

    with TestClient(create_app(warm_models=False), raise_server_exceptions=False) as quiet:
        r = quiet.get(f"{API}/admin/orgs", headers=as_user("developer"))
    assert r.status_code == 500 and "secret" not in r.text


# ---------------- contract ----------------
def test_openapi_contract_snapshot():
    """Breaking API changes must be deliberate: refresh with UPDATE_OPENAPI_SNAPSHOT=1."""
    from kanun_mitra.api.app import create_app

    spec = create_app(warm_models=False).openapi()
    current = json.dumps(spec, indent=1, sort_keys=True)
    if os.environ.get("UPDATE_OPENAPI_SNAPSHOT") or not SNAPSHOT.exists():
        SNAPSHOT.write_text(current + "\n")
    assert json.loads(SNAPSHOT.read_text()) == spec
