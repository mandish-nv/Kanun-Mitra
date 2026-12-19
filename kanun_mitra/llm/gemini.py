"""Google Gemini provider (google-genai SDK)."""
import logging
from typing import Optional

from google import genai
from google.genai import types

from kanun_mitra.config import settings
from kanun_mitra.llm.retry import _execute_with_retry

_client = None
_init_attempted = False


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
    return get_client() is not None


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

    response = _execute_with_retry(_api_call)
    if not response.text:
        # e.g. safety block / empty candidate: treat as failure so auto mode can fall back
        raise RuntimeError("Gemini returned an empty response (possibly blocked).")
    return response.text
