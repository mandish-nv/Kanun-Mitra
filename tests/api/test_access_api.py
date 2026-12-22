"""Role matrix per endpoint and cross-tenant isolation."""
import uuid

import pytest

API = "/api/v1"
ROLES = ["user1", "employee1", "admin1", "developer"]

# (method, path, body, roles allowed)
MATRIX = [
    ("GET", "/me", None, set(ROLES)),
    ("GET", "/me/orgs", None, set(ROLES)),
    ("GET", "/meta/industries", None, set(ROLES)),
    ("GET", "/documents", None, {"admin1", "developer"}),
    ("GET", "/rulebooks", None, {"admin1", "developer"}),
    ("GET", "/admin/orgs", None, {"developer"}),
    ("GET", "/admin/users", None, {"developer"}),
    ("GET", "/admin/memberships", None, {"developer"}),
    ("GET", "/admin/audit", None, {"developer"}),
    ("POST", "/admin/orgs", {"name": "Matrix Org"}, {"developer"}),
    ("POST", "/chats", {"assistant": "legal"}, set(ROLES)),
]


@pytest.mark.parametrize("method,path,body,allowed", MATRIX, ids=[f"{m} {p}" for m, p, *_ in MATRIX])
def test_role_matrix(api, as_user, method, path, body, allowed):
    assert api.request(method, f"{API}{path}", json=body).status_code == 401  # no token
    for username in ROLES:
        r = api.request(method, f"{API}{path}", json=body, headers=as_user(username))
        expected_ok = username in allowed
        assert (r.status_code < 400) == expected_ok, (username, r.status_code, r.text)
        if not expected_ok:
            assert r.status_code == 403
        if method == "POST" and path == "/admin/orgs" and expected_ok:
            body = {"name": f"Matrix Org {uuid.uuid4().hex[:6]}"}


def test_org_chat_requires_access(api, as_user):
    me_orgs = api.get(f"{API}/me/orgs", headers=as_user("employee1")).json()
    assert [o["slug"] for o in me_orgs] == ["default-organization"]
    org_id = me_orgs[0]["id"]
    assert api.post(f"{API}/chats", headers=as_user("user1"),
                    json={"assistant": "organization", "organization_id": org_id}).status_code == 403
    assert api.post(f"{API}/chats", headers=as_user("employee1"),
                    json={"assistant": "organization", "organization_id": org_id}).status_code == 200
    assert api.post(f"{API}/chats", headers=as_user("employee1"),
                    json={"assistant": "organization"}).status_code == 422


@pytest.fixture
def two_tenants(api, as_user, db, make_pdf):
    """Org A (= Default Organization, owned by admin1) and org B (owned by admin2), one document each."""
    from kanun_mitra.services import organizations as org_svc
    from kanun_mitra.services import users as user_svc

    with db() as s:
        org_a = org_svc.get_org_by_slug(s, "default-organization")
        org_b = org_svc.create_org(s, "Beta Bank")
        admin2 = user_svc.create_user(s, "admin2", "admin2pass", "admin")
        org_svc.add_owner(s, org_b.id, admin2.id)
    from tests.api.conftest import login

    h_b = {"Authorization": f"Bearer {login(api, 'admin2', 'admin2pass')['access_token']}"}
    docs = {}
    for name, org, headers in (("alpha", org_a, as_user("admin1")), ("beta", org_b, h_b)):
        pdf = make_pdf([f"# {name.title()} Handbook\n{name} secret policy: {name}-only content."], name=f"{name}.pdf")
        r = api.post(f"{API}/documents", headers=headers, data={"target": "organization", "organization_id": str(org.id)},
                     files=[("files", (f"{name}.pdf", pdf.read_bytes(), "application/pdf"))])
        assert r.status_code == 202, r.text
        docs[name] = r.json()["files"][0]["document_id"]
    return {"a": org_a, "b": org_b, "h_b": h_b, "docs": docs}


def test_admin_cannot_reach_another_tenant(api, as_user, two_tenants):
    h_a, org_b, docs = as_user("admin1"), two_tenants["b"], two_tenants["docs"]
    # upload into org B
    r = api.post(f"{API}/documents", headers=h_a, data={"target": "organization", "organization_id": str(org_b.id)},
                 files=[("files", ("x.pdf", b"%PDF-1.4 x", "application/pdf"))])
    assert r.status_code == 403
    # legal target is developer-only
    assert api.post(f"{API}/documents", headers=h_a, data={"target": "legal"},
                    files=[("files", ("x.pdf", b"%PDF-1.4 x", "application/pdf"))]).status_code == 403
    # list / detail
    listed = api.get(f"{API}/documents", headers=h_a).json()
    assert [d["filename"] for d in listed] == ["alpha.pdf"]
    assert api.get(f"{API}/documents", headers=h_a, params={"org_id": str(org_b.id)}).status_code == 403
    assert api.get(f"{API}/documents/{docs['beta']}", headers=h_a).status_code == 404
    assert api.get(f"{API}/documents", headers=h_a, params={"target": "legal"}).json() == []
    # chat in org B
    assert api.post(f"{API}/chats", headers=h_a,
                    json={"assistant": "organization", "organization_id": str(org_b.id)}).status_code == 403
    # rule book filed under org B
    assert api.post(f"{API}/rulebooks", headers=h_a, json={"industry": "IT and Software Companies",
                                                            "requirements": "x", "organization_id": str(org_b.id)}
                    ).status_code == 403
    # delete is developer-only
    assert api.delete(f"{API}/documents/{docs['alpha']}", headers=h_a).status_code == 403


def test_answers_only_use_the_chats_own_tenant(api, as_user, two_tenants):
    from tests.api.conftest import parse_sse

    h = as_user("employee1")  # member of org A
    chat = api.post(f"{API}/chats", headers=h,
                    json={"assistant": "organization", "organization_id": str(two_tenants["a"].id)}).json()
    r = api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": "beta secret policy"})
    sources = next(d for e, d in parse_sse(r.text) if e == "sources")
    assert sources and all(s["source_file"] == "alpha.pdf" for s in sources)


def test_moved_employee_loses_old_org_immediately(api, as_user, db, seeded, two_tenants):
    from kanun_mitra.services import organizations as org_svc

    h = as_user("employee1")
    chat = api.post(f"{API}/chats", headers=h,
                    json={"assistant": "organization", "organization_id": str(two_tenants["a"].id)}).json()
    with db() as s:
        org_svc.set_employee_org(s, uuid.UUID(seeded["employee1"]["id"]), two_tenants["b"].id)
    r = api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": "anything"})
    assert r.status_code == 403
    # nor can they still read that chat's stored answers (which embed the org's chunks)
    assert api.get(f"{API}/chats/{chat['id']}/messages", headers=h).status_code == 403
    assert [o["name"] for o in api.get(f"{API}/me/orgs", headers=h).json()] == ["Beta Bank"]


def test_chats_are_private_to_their_owner(api, as_user):
    chat = api.post(f"{API}/chats", headers=as_user("developer"), json={"assistant": "legal"}).json()
    other = as_user("user1")
    assert api.get(f"{API}/chats/{chat['id']}/messages", headers=other).status_code == 404
    assert api.post(f"{API}/chats/{chat['id']}/messages", headers=other, json={"content": "hi"}).status_code == 404
