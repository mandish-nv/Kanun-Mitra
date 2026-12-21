"""
Google Gemini provider (google-genai SDK) with a simple circuit breaker.

After an auth/client error (400/401/403) Gemini is skipped for GEMINI_COOLDOWN_SECONDS;
after rate limits survive all retries, for GEMINI_RATE_LIMIT_COOLDOWN_SECONDS. While cooling
down `is_available()` is False, so "auto" mode goes straight to Ollama instead of paying
for a doomed Gemini call on every request.
"""
import logging
import time
from typing import Optional

from google import genai
from google.genai import types

from kanun_mitra.config import settings
from kanun_mitra.llm.retry import _execute_with_retry

_client = None
_init_attempted = False
_cooldown_until = 0.0


def get_client():
    """Return a lazily-initialised Gemini client, or None if no API key / init failed."""
    global _client, _init_attempted
    if not _init_attempted:
        _init_attempted = True
        try:
            if settings.GEMINI_API_KEY:
                _client = genai.Client(api_key=settings.GEMINI_API_KEY)
            else:
                logging.warning("GEMINI_API_KEY not found in environment variables.")
        except Exception as e:
            logging.error(f"Failed to initialize Google GenAI Client: {e}")
            _client = None
    return _client


def is_available() -> bool:
    return get_client() is not None and time.monotonic() >= _cooldown_until


def _status_code(exc: Exception) -> Optional[int]:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    # SDK errors carry .code; only fall back to text matching for rate limits (as the retry helper does)
    text = str(exc)
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return 429
    return None


def _trip_breaker(exc: Exception) -> None:
    """Start a cooldown for errors that won't fix themselves on the next call."""
    global _cooldown_until
    code = _status_code(exc)
    if code in (400, 401, 403):
        seconds = settings.GEMINI_COOLDOWN_SECONDS
    elif code == 429 or "RESOURCE_EXHAUSTED" in str(exc):
        seconds = settings.GEMINI_RATE_LIMIT_COOLDOWN_SECONDS
    else:
        return
    _cooldown_until = time.monotonic() + seconds
    logging.warning(f"Gemini disabled for {seconds}s after {type(exc).__name__} ({code}).")


def reset_breaker() -> None:
    global _cooldown_until
    _cooldown_until = 0.0


def generate(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> str:
    """Generate text with Gemini (retries on 429). Raises on failure."""
    client = get_client()
    if client is None:
        raise RuntimeError("Gemini client is not available (missing or invalid GEMINI_API_KEY).")

    def _api_call():
        return client.models.generate_content(
            model=settings.LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            ),
        )

    try:
        response = _execute_with_retry(_api_call)
    except Exception as e:
        _trip_breaker(e)
        raise
    if not response.text:
        # e.g. safety block / empty candidate: treat as failure so auto mode can fall back
        raise RuntimeError("Gemini returned an empty response (possibly blocked).")
    return response.text
