import uuid
from datetime import datetime, timedelta, timezone

import jwt
import pytest

from tests.api.conftest import login

API = "/api/v1"


def test_login_success_and_failure_are_audited(api, db):
    from kanun_mitra.services import audit as audit_svc

    assert api.post(f"{API}/auth/token", data={"username": "admin1", "password": "nope"}).status_code == 401
    pair = login(api, "admin1")
    assert pair["token_type"] == "bearer" and pair["user"]["role"] == "admin" and pair["expires_in"] == 15 * 60
    with db() as s:
        actions = [e.action for e in audit_svc.list_events(s)]
    assert "auth.login_failed" in actions and "auth.login" in actions  # the failure survived the 401


def test_missing_tampered_wrong_type_and_expired_tokens(api, monkeypatch):
    from kanun_mitra.api import security

    assert api.get(f"{API}/me").status_code == 401
    assert api.get(f"{API}/me", headers={"Authorization": "Bearer garbage"}).status_code == 401
    pair = login(api, "user1")
    good = pair["access_token"]
    assert api.get(f"{API}/me", headers={"Authorization": f"Bearer {good}"}).status_code == 200
    # signed with another secret
    forged = jwt.encode({"sub": pair["user"]["id"], "type": "access",
                         "exp": datetime.now(timezone.utc) + timedelta(minutes=5)}, "another-secret-that-is-at-least-32-bytes-long", algorithm="HS256")
    assert api.get(f"{API}/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401
    # right secret, wrong token type / expired
    secret = security._secret()
    for claims in ({"type": "refresh", "exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
                   {"type": "access", "exp": datetime.now(timezone.utc) - timedelta(seconds=1)}):
        token = jwt.encode({"sub": pair["user"]["id"], **claims}, secret, algorithm="HS256")
        assert api.get(f"{API}/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401


def test_role_comes_from_the_database_not_the_token(api, db, seeded):
    from kanun_mitra.services import users as user_svc

    pair = login(api, "developer")
    h = {"Authorization": f"Bearer {pair['access_token']}"}
    assert api.get(f"{API}/admin/users", headers=h).status_code == 200
    with db() as s:
        user_svc.set_role(s, uuid.UUID(seeded["developer"]["id"]), "user")
    assert api.get(f"{API}/admin/users", headers=h).status_code == 403  # same token, demoted
    assert api.get(f"{API}/me", headers=h).json()["role"] == "user"


def test_refresh_rotation_and_reuse_detection(api, db):
    from kanun_mitra.services import audit as audit_svc

    first = login(api, "user1")
    second = api.post(f"{API}/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert second.status_code == 200
    second = second.json()
    assert second["refresh_token"] != first["refresh_token"]
    # replaying the rotated token revokes the whole family, including the newest token
    assert api.post(f"{API}/auth/refresh", json={"refresh_token": first["refresh_token"]}).status_code == 401
    assert api.post(f"{API}/auth/refresh", json={"refresh_token": second["refresh_token"]}).status_code == 401
    with db() as s:
        assert any(e.action == "auth.refresh_reuse" for e in audit_svc.list_events(s))
    # a separate login (another family) is unaffected
    assert api.post(f"{API}/auth/refresh", json={"refresh_token": login(api, "user1")["refresh_token"]}).status_code == 200


def test_logout_revokes_and_is_audited(api, db):
    from kanun_mitra.services import audit as audit_svc

    pair = login(api, "user1")
    assert api.post(f"{API}/auth/logout", json={"refresh_token": pair["refresh_token"]}).status_code == 204
    assert api.post(f"{API}/auth/refresh", json={"refresh_token": pair["refresh_token"]}).status_code == 401
    assert api.post(f"{API}/auth/logout", json={"refresh_token": "unknown"}).status_code == 204  # idempotent
    with db() as s:
        assert any(e.action == "auth.logout" for e in audit_svc.list_events(s))


@pytest.mark.parametrize("change", ["deactivate", "password"])
def test_deactivation_and_password_reset_end_api_sessions(api, db, seeded, change):
    from kanun_mitra.services import users as user_svc

    pair = login(api, "employee1")
    uid = uuid.UUID(seeded["employee1"]["id"])
    with db() as s:
        if change == "deactivate":
            user_svc.set_active(s, uid, False)
        else:
            user_svc.reset_password(s, uid, "a-new-password")
    assert api.post(f"{API}/auth/refresh", json={"refresh_token": pair["refresh_token"]}).status_code == 401
    me = api.get(f"{API}/me", headers={"Authorization": f"Bearer {pair['access_token']}"})
    assert me.status_code == (401 if change == "deactivate" else 200)


def test_expired_refresh_token_is_rejected(api, db):
    from sqlalchemy import text

    pair = login(api, "user1")
    with db() as s:
        s.execute(text("UPDATE refresh_tokens SET expires_at = now() - interval '1 minute'"))
    assert api.post(f"{API}/auth/refresh", json={"refresh_token": pair["refresh_token"]}).status_code == 401


def test_health_and_ready(api):
    assert api.get(f"{API}/health").json() == {"status": "ok"}
    r = api.get(f"{API}/ready")
    assert r.status_code in (200, 503) and r.json()["checks"]["postgres"] is True
