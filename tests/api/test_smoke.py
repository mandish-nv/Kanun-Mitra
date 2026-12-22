from tests.api.conftest import parse_sse


def test_login_me_and_chat_roundtrip(api, as_user, make_pdf):
    h = as_user("developer")
    me = api.get("/api/v1/me", headers=h).json()
    assert me["role"] == "developer" and me["can_select_llm"]
    assert "pages/Developer_Dashboard.py" in [p["path"] for p in me["pages"]]

    pdf = make_pdf(["# Labour Act\nOvertime must be paid at one and a half times the wage."], name="labour.pdf")
    r = api.post("/api/v1/documents", headers=h, data={"target": "legal"},
                 files=[("files", ("labour.pdf", pdf.read_bytes(), "application/pdf"))])
    assert r.status_code == 202, r.text
    (f,) = r.json()["files"]
    assert f["status"] == "processing"
    doc = api.get(f"/api/v1/documents/{f['document_id']}", headers=h).json()
    assert doc["status"] == "ready", doc  # TestClient runs background tasks before returning

    chat = api.post("/api/v1/chats", headers=h, json={"assistant": "legal"}).json()
    r = api.post(f"/api/v1/chats/{chat['id']}/messages", headers=h, json={"content": "How is overtime paid?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    names = [e for e, _ in events]
    assert names[0] == "meta" and names[-2:] == ["sources", "done"] and "token" in names
    answer = "".join(d for e, d in events if e == "token")
    assert answer == "ANSWER to How is overtime paid?"
    msgs = api.get(f"/api/v1/chats/{chat['id']}/messages", headers=h).json()
    assert msgs["total"] == 2 and msgs["messages"][1]["content"] == answer
