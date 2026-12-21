"""
Provider-agnostic LLM entry point.

Provider modes (`LLM_PROVIDER` in .env, or a per-call `provider` override):
  * "gemini": Gemini only.
  * "ollama": local Ollama only.
  * "auto":   Gemini when available. Falls back to Ollama if the Gemini key is missing,
              the client fails to start, a call still fails after retries, or Gemini is in a
              circuit-breaker cooldown (only when Ollama is configured).
"""
import logging
from dataclasses import dataclass
from typing import Optional

from kanun_mitra.config import settings
from kanun_mitra.llm import gemini
from kanun_mitra.llm import ollama_provider
from kanun_mitra.llm.retry import _execute_with_retry  # noqa: F401  (re-export)


class LLMUnavailableError(RuntimeError):
    """Raised when no configured LLM provider can serve the request."""


@dataclass
class LLMResponse:
    text: str
    provider: str


def resolve_provider(provider: Optional[str] = None) -> str:
    """Return the effective provider mode: explicit override, else LLM_PROVIDER."""
    mode = (provider or settings.LLM_PROVIDER or "auto").strip().lower()
    if mode not in settings.LLM_PROVIDERS:
        logging.warning(f"Unknown LLM provider '{mode}'; using 'auto'.")
        mode = "auto"
    return mode


def generate(
    prompt: str,
    *,
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    provider: Optional[str] = None,
) -> LLMResponse:
    """Generate text with the selected provider; see module docstring for fallback rules."""
    kwargs = dict(system_instruction=system_instruction, temperature=temperature, top_p=top_p, top_k=top_k)
    mode = resolve_provider(provider)

    if mode == "gemini":
        return LLMResponse(gemini.generate(prompt, **kwargs), "gemini")

    if mode == "ollama":
        return LLMResponse(ollama_provider.generate(prompt, **kwargs), "ollama")

    # ---- auto ----
    # Honour the Gemini cooldown only if Ollama can take over; otherwise keep trying Gemini.
    if gemini.is_available(respect_cooldown=ollama_provider.is_configured()):
        try:
            return LLMResponse(gemini.generate(prompt, **kwargs), "gemini")
        except Exception as e:
            if not ollama_provider.is_configured():
                raise
            logging.warning(
                f"Gemini call failed ({type(e).__name__}: {e}); falling back to Ollama '{settings.OLLAMA_MODEL}'."
            )
    elif ollama_provider.is_configured():
        logging.info("Gemini unavailable; using Ollama.")
    else:
        raise LLMUnavailableError(
            "No LLM provider available: set GEMINI_API_KEY and/or OLLAMA_MODEL in .env."
        )

    return LLMResponse(ollama_provider.generate(prompt, **kwargs), "ollama")
