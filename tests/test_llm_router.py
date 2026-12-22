import pytest

from kanun_mitra.config import settings
from kanun_mitra.llm import client


@pytest.fixture
def providers(monkeypatch):
    """Fake both providers; returns a dict controlling their behaviour."""
    state = {"gemini_available": True, "gemini_error": None, "ollama_configured": True, "calls": []}

    def gemini_generate(prompt, **kw):
        state["calls"].append("gemini")
        if state["gemini_error"]:
            raise state["gemini_error"]
        return "from-gemini"

    def ollama_generate(prompt, **kw):
        state["calls"].append("ollama")
        return "from-ollama"

    monkeypatch.setattr(client.gemini, "is_available", lambda respect_cooldown=True: state["gemini_available"])
    monkeypatch.setattr(client.gemini, "generate", gemini_generate)
    monkeypatch.setattr(client.ollama_provider, "is_configured", lambda: state["ollama_configured"])
    monkeypatch.setattr(client.ollama_provider, "generate", ollama_generate)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    return state


def test_auto_prefers_gemini(providers):
    r = client.generate("hi")
    assert (r.text, r.provider) == ("from-gemini", "gemini")


def test_auto_without_gemini_key_uses_ollama(providers):
    providers["gemini_available"] = False
    r = client.generate("hi")
    assert r.provider == "ollama"
    assert providers["calls"] == ["ollama"]


def test_auto_falls_back_when_gemini_call_fails(providers):
    providers["gemini_error"] = RuntimeError("429 RESOURCE_EXHAUSTED")
    r = client.generate("hi")
    assert r.provider == "ollama"
    assert providers["calls"] == ["gemini", "ollama"]


def test_auto_reraises_when_no_fallback(providers):
    providers["gemini_error"] = RuntimeError("boom")
    providers["ollama_configured"] = False
    with pytest.raises(RuntimeError, match="boom"):
        client.generate("hi")


def test_auto_with_nothing_configured(providers):
    providers["gemini_available"] = False
    providers["ollama_configured"] = False
    with pytest.raises(client.LLMUnavailableError):
        client.generate("hi")


def test_gemini_mode_does_not_fall_back(providers):
    providers["gemini_error"] = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        client.generate("hi", provider="gemini")
    assert providers["calls"] == ["gemini"]


def test_explicit_override_beats_env(providers, monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    assert client.generate("hi", provider="ollama").provider == "ollama"


def test_unknown_provider_resolves_to_auto():
    assert client.resolve_provider("nonsense") == "auto"


def test_gemini_empty_response_raises(monkeypatch):
    from types import SimpleNamespace

    from kanun_mitra.llm import gemini

    fake = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=None)))
    monkeypatch.setattr(gemini, "get_client", lambda: fake)
    with pytest.raises(RuntimeError, match="empty response"):
        gemini.generate("hi")


def test_gemini_breaker_skips_after_auth_error(monkeypatch):
    from types import SimpleNamespace

    from google.genai import errors

    from kanun_mitra.llm import gemini, ollama_provider

    calls = []

    def bad_call(**kw):
        calls.append("gemini")
        raise errors.ClientError(401, {"error": {"message": "API key not valid"}})

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=bad_call)))
    monkeypatch.setattr(ollama_provider, "is_configured", lambda: True)
    monkeypatch.setattr(ollama_provider, "generate", lambda prompt, **kw: calls.append("ollama") or "local")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    gemini.reset_breaker()
    try:
        assert client.generate("q1").provider == "ollama"
        assert client.generate("q2").provider == "ollama"
        assert calls == ["gemini", "ollama", "ollama"]  # second call skipped Gemini entirely
        assert not gemini.is_available()
    finally:
        gemini.reset_breaker()


def test_gemini_breaker_ignores_unrelated_errors(monkeypatch):
    from types import SimpleNamespace

    from kanun_mitra.llm import gemini

    def boom(**kw):
        raise RuntimeError("context has 4000 tokens")

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=boom)))
    gemini.reset_breaker()
    with pytest.raises(RuntimeError):
        gemini.generate("x")
    assert gemini.is_available()


def test_gemini_breaker_ignores_bad_request(monkeypatch):
    """A 400 is request-specific (e.g. one oversized prompt) and must not disable Gemini for everyone."""
    from types import SimpleNamespace

    from google.genai import errors

    from kanun_mitra.llm import gemini

    def bad_request(**kw):
        raise errors.ClientError(400, {"error": {"message": "INVALID_ARGUMENT"}})

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=bad_request)))
    gemini.reset_breaker()
    with pytest.raises(errors.ClientError):
        gemini.generate("x")
    assert gemini.is_available() and not gemini.in_cooldown()


def test_cooldown_ignored_without_ollama_fallback(monkeypatch):
    """With no Ollama configured, a tripped breaker must not turn every request into an error."""
    from types import SimpleNamespace

    from google.genai import errors

    from kanun_mitra.llm import gemini, ollama_provider

    outcomes = iter([errors.ClientError(401, {"error": {"message": "key"}}), "recovered"])

    def call(**kw):
        nxt = next(outcomes)
        if isinstance(nxt, Exception):
            raise nxt
        return SimpleNamespace(text=nxt)

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content=call)))
    monkeypatch.setattr(ollama_provider, "is_configured", lambda: False)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    gemini.reset_breaker()
    try:
        with pytest.raises(errors.ClientError):
            client.generate("q1")
        assert gemini.in_cooldown()
        assert client.generate("q2").text == "recovered"  # still tried Gemini
    finally:
        gemini.reset_breaker()


# ---------------- streaming ----------------
def _stream_of(*items):
    def gen(prompt, **kw):
        for item in items:
            if isinstance(item, Exception):
                raise item
            yield item
    return gen


def test_stream_falls_back_before_first_token(monkeypatch):
    from kanun_mitra.llm import gemini, ollama_provider

    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(gemini, "is_available", lambda respect_cooldown=True: True)
    monkeypatch.setattr(gemini, "generate_stream", _stream_of(RuntimeError("quota")))
    monkeypatch.setattr(ollama_provider, "is_configured", lambda: True)
    monkeypatch.setattr(ollama_provider, "generate_stream", _stream_of("local", " answer"))
    s = client.generate_stream("q")
    assert s.provider == "ollama" and "".join(s.chunks) == "local answer"


def test_stream_empty_gemini_response_falls_back(monkeypatch):
    from kanun_mitra.llm import gemini, ollama_provider

    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(gemini, "is_available", lambda respect_cooldown=True: True)
    monkeypatch.setattr(gemini, "generate_stream", _stream_of())
    monkeypatch.setattr(ollama_provider, "is_configured", lambda: True)
    monkeypatch.setattr(ollama_provider, "generate_stream", _stream_of("ok"))
    assert client.generate_stream("q").provider == "ollama"


def test_stream_error_after_first_token_propagates(monkeypatch):
    from kanun_mitra.llm import gemini, ollama_provider

    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(gemini, "is_available", lambda respect_cooldown=True: True)
    monkeypatch.setattr(gemini, "generate_stream", _stream_of("partial", RuntimeError("cut")))
    monkeypatch.setattr(ollama_provider, "is_configured", lambda: True)
    s = client.generate_stream("q")
    assert s.provider == "gemini"
    assert next(s.chunks) == "partial"
    with pytest.raises(RuntimeError, match="cut"):
        next(s.chunks)


def test_stream_without_fallback_raises(monkeypatch):
    from kanun_mitra.llm import gemini, ollama_provider

    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    monkeypatch.setattr(gemini, "is_available", lambda respect_cooldown=True: False)
    monkeypatch.setattr(ollama_provider, "is_configured", lambda: False)
    with pytest.raises(client.LLMUnavailableError):
        client.generate_stream("q")


def test_gemini_stream_trips_breaker_on_auth_error(monkeypatch):
    from types import SimpleNamespace

    from google.genai import errors

    from kanun_mitra.llm import gemini

    def opener(**kw):
        raise errors.ClientError(401, {"error": {"message": "bad key"}})

    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content_stream=opener)))
    gemini.reset_breaker()
    try:
        with pytest.raises(errors.ClientError):
            list(gemini.generate_stream("x"))
        assert gemini.in_cooldown()
    finally:
        gemini.reset_breaker()


def test_gemini_stream_retries_a_429_on_the_first_chunk(monkeypatch):
    """generate_content_stream is lazy: the 429 surfaces on the first next(), which must be retried."""
    from types import SimpleNamespace

    from kanun_mitra.llm import gemini, retry

    attempts = []

    def opener(**kw):
        attempts.append(1)
        first_try = len(attempts) == 1

        def gen():
            if first_try:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            yield SimpleNamespace(text="hello")
            yield SimpleNamespace(text=" world")

        return gen()

    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    monkeypatch.setattr(gemini, "get_client", lambda: SimpleNamespace(models=SimpleNamespace(generate_content_stream=opener)))
    gemini.reset_breaker()
    try:
        assert "".join(gemini.generate_stream("x")) == "hello world"
        assert len(attempts) == 2 and not gemini.in_cooldown()
    finally:
        gemini.reset_breaker()
