import json

from kanun_mitra.auth import Authentication
from kanun_mitra.config import settings


def test_default_users_file_is_project_resource():
    auth = Authentication()
    assert auth.users_file == settings.USERS_FILE
    assert {u["username"] for u in auth.users} >= {"user1", "admin1", "employee1", "developer"}


def test_authenticate_hides_password(tmp_path):
    f = tmp_path / "users.json"
    f.write_text(json.dumps({"users": [{"username": "a", "password": "p", "role": "admin"}]}))
    auth = Authentication(users_file=f)
    user = auth.authenticate("a", "p")
    assert user == {"username": "a", "role": "admin"}
    assert auth.authenticate("a", "wrong") is None


def test_missing_users_file_creates_defaults(tmp_path):
    f = tmp_path / "users.json"
    auth = Authentication(users_file=f)
    assert f.exists()
    assert len(auth.users) == 4
