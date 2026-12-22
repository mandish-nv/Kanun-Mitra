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

    monkeypatch.setattr(client.gemini, "is_available", lambda: state["gemini_available"])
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
