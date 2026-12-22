import json

import pytest
from fastapi.testclient import TestClient

from tests.fakes import install_fake_backend

PASSWORDS = {"user1": "user1234", "admin1": "admin123", "employee1": "employee123", "developer": "developer123"}


@pytest.fixture
def backend(monkeypatch):
    return install_fake_backend(monkeypatch)


@pytest.fixture
def api(seeded, backend):
    from kanun_mitra.api.app import create_app

    with TestClient(create_app(warm_models=False)) as client:
        yield client


def login(api, username, password=None):
    r = api.post("/api/v1/auth/token", data={"username": username, "password": password or PASSWORDS[username]})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def tokens(api):
    """Lazily logs in demo users: tokens["admin1"] -> TokenPair json."""
    cache = {}

    class _Tokens(dict):
        def __missing__(self, username):
            cache[username] = login(api, username)
            return cache[username]

    return _Tokens()


@pytest.fixture
def as_user(api, tokens):
    """as_user("admin1") -> headers dict."""
    return lambda username: {"Authorization": f"Bearer {tokens[username]['access_token']}"}


def parse_sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events
