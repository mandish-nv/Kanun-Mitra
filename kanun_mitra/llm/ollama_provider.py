"""Local Ollama provider (fallback when Gemini is unavailable)."""
from typing import Iterator, Optional

import ollama

from kanun_mitra.config import settings

_client = None


def get_client() -> ollama.Client:
    global _client
    if _client is None:
        _client = ollama.Client(host=settings.OLLAMA_BASE_URL, timeout=settings.OLLAMA_TIMEOUT)
    return _client


def is_configured() -> bool:
    """Ollama is usable only when a model name is configured (OLLAMA_MODEL)."""
    return bool(settings.OLLAMA_MODEL)


def generate(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> str:
    """Generate text with a local Ollama model. Raises on failure."""
    messages, options = _request(prompt, system_instruction, temperature, top_p, top_k)
    response = get_client().chat(model=settings.OLLAMA_MODEL, messages=messages, options=options)
    return response.message.content


def generate_stream(
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
) -> Iterator[str]:
    """Stream text deltas from the local Ollama model."""
    messages, options = _request(prompt, system_instruction, temperature, top_p, top_k)
    for part in get_client().chat(model=settings.OLLAMA_MODEL, messages=messages, options=options, stream=True):
        text = part.message.content if part.message else ""
        if text:
            yield text


def _request(prompt, system_instruction, temperature, top_p, top_k) -> tuple[list, dict]:
    if not is_configured():
        raise RuntimeError("Ollama is not configured: set OLLAMA_MODEL in .env.")

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    options = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        # Ollama's default context window is small and would silently truncate RAG context.
        "num_ctx": settings.OLLAMA_NUM_CTX,
    }
    options = {k: v for k, v in options.items() if v is not None}
    return messages, options
