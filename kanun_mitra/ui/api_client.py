"""HTTP client for the Kanun Mitra API, used by every Streamlit page.

Tokens live server-side in `st.session_state["auth"]` (never in the browser). A 401 triggers one
refresh-token rotation and a retry; if that fails the session is over (`SessionExpired`).
Tests inject a transport with `set_client_factory(lambda: TestClient(app))`.
"""
import json
import logging
import threading
from typing import Any, Callable, Iterator, Optional

import httpx
import streamlit as st

from kanun_mitra.config import settings

API = "/api/v1"
_AUTH_KEY = "auth"

_client_factory: Optional[Callable[[], httpx.Client]] = None
_shared_client: Optional[httpx.Client] = None
_lock = threading.Lock()


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class SessionExpired(ApiError):
    """The login is no longer valid (expired/revoked refresh token or deactivated account)."""


def set_client_factory(factory: Optional[Callable[[], httpx.Client]]) -> None:
    """Override how the HTTP client is created (tests). `None` restores the default."""
    global _client_factory, _shared_client
    _client_factory = factory
    _shared_client = None


def _http() -> httpx.Client:
    global _shared_client
    if _client_factory is not None:
        if _shared_client is None:
            _shared_client = _client_factory()
        return _shared_client
    with _lock:
        if _shared_client is None:
            _shared_client = httpx.Client(base_url=settings.API_BASE_URL, timeout=settings.API_TIMEOUT_SECONDS)
        return _shared_client


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except Exception:
        detail = None
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(str(d.get("msg", d)) for d in detail)
    return str(detail or response.reason_phrase or f"HTTP {response.status_code}")


def _send(method: str, path: str, *, auth: bool = True, **kwargs) -> httpx.Response:
    headers = kwargs.pop("headers", {}) or {}
    tokens = st.session_state.get(_AUTH_KEY) if auth else None
    if tokens:
        headers["Authorization"] = f"Bearer {tokens['access_token']}"
    try:
        return _http().request(method, f"{API}{path}", headers=headers, **kwargs)
    except httpx.HTTPError as e:
        logging.error(f"API request failed: {method} {path}: {e}")
        raise ApiError(503, f"The Kanun Mitra API is unreachable ({settings.API_BASE_URL}). Please try again.") from e


def _refresh() -> bool:
    tokens = st.session_state.get(_AUTH_KEY)
    if not tokens:
        return False
    r = _send("POST", "/auth/refresh", auth=False, json={"refresh_token": tokens["refresh_token"]})
    if r.status_code != 200:
        return False
    _store(r.json())
    return True


def _store(pair: dict) -> dict:
    st.session_state[_AUTH_KEY] = {"access_token": pair["access_token"], "refresh_token": pair["refresh_token"]}
    st.session_state["user"] = {k: str(v) for k, v in pair["user"].items()}
    return st.session_state["user"]


def request(method: str, path: str, **kwargs) -> Any:
    """Authenticated JSON request. Raises ApiError (SessionExpired when the login is over)."""
    r = _send(method, path, **kwargs)
    if r.status_code == 401 and _refresh():
        r = _send(method, path, **kwargs)
    if r.status_code == 401:
        raise SessionExpired(401, _detail(r))
    if r.status_code >= 400:
        raise ApiError(r.status_code, _detail(r))
    if r.status_code == 204 or not r.content:
        return None
    return r.json()


def get(path: str, **params) -> Any:
    return request("GET", path, params={k: v for k, v in params.items() if v is not None})


def post(path: str, json: Any = None, **kwargs) -> Any:
    return request("POST", path, json=json, **kwargs)


def put(path: str, json: Any = None) -> Any:
    return request("PUT", path, json=json)


def patch(path: str, json: Any = None) -> Any:
    return request("PATCH", path, json=json)


def delete(path: str) -> Any:
    return request("DELETE", path)


def stream_events(path: str, json_body: dict) -> Iterator[tuple[str, Any]]:
    """POST and iterate server-sent events as (event, data)."""
    for attempt in (1, 2):
        tokens = st.session_state.get(_AUTH_KEY) or {}
        headers = {"Authorization": f"Bearer {tokens.get('access_token', '')}", "Accept": "text/event-stream"}
        try:
            with _http().stream("POST", f"{API}{path}", json=json_body, headers=headers) as r:
                if r.status_code == 401 and attempt == 1 and _refresh():
                    continue
                if r.status_code == 401:
                    raise SessionExpired(401, "Your session has ended.")
                if r.status_code >= 400:
                    r.read()
                    raise ApiError(r.status_code, _detail(r))
                event, data_lines = None, []
                for line in r.iter_lines():
                    if line.startswith("event: "):
                        event = line[7:]
                    elif line.startswith("data: "):
                        data_lines.append(line[6:])
                    elif line == "" and event is not None:
                        yield event, json.loads("\n".join(data_lines)) if data_lines else None
                        event, data_lines = None, []
                if event is not None:
                    yield event, json.loads("\n".join(data_lines)) if data_lines else None
                return
        except httpx.HTTPError as e:
            raise ApiError(503, f"The Kanun Mitra API is unreachable ({settings.API_BASE_URL}).") from e


# ---------------- authentication ----------------
def login(username: str, password: str) -> Optional[dict]:
    """Returns the session user on success, None on bad credentials. Raises ApiError otherwise."""
    r = _send("POST", "/auth/token", auth=False, data={"username": username, "password": password})
    if r.status_code == 401:
        return None
    if r.status_code >= 400:
        raise ApiError(r.status_code, _detail(r))
    return _store(r.json())


def logout() -> None:
    """Revoke the refresh token server-side (best effort)."""
    tokens = st.session_state.get(_AUTH_KEY)
    if tokens:
        try:
            _send("POST", "/auth/logout", auth=False, json={"refresh_token": tokens["refresh_token"]})
        except ApiError:
            pass
