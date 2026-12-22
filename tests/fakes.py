"""Shared fakes: in-memory Qdrant, deterministic embedders and a scripted LLM (no network, no models)."""
import numpy as np
from qdrant_client import QdrantClient

from kanun_mitra.config import settings


class FakeDense:
    def embed_query(self, text):
        v = [0.0] * settings.VECTOR_SIZE
        for w in text.lower().split():
            v[hash(w) % settings.VECTOR_SIZE] += 1.0
        return v

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class _Sparse:
    def __init__(self, text):
        idx = sorted({hash(w) % 10000 for w in text.lower().split()})
        self.indices = np.array(idx)
        self.values = np.ones(len(idx))

    def as_object(self):
        return {"indices": self.indices.tolist(), "values": self.values.tolist()}


class FakeSparse:
    def embed(self, texts, **kw):
        return (_Sparse(t) for t in texts)


class FakeLLM:
    """Scripted provider: answers echo the question; records every prompt it saw."""

    def __init__(self):
        self.prompts: list[str] = []
        self.fail_stream_after: int | None = None

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        if "User Question:" in prompt:          # query refinement
            return "refined variant query"
        if "DRAFTED RULE BOOK" in prompt:        # compliance audit
            return "AUDIT: compliant"
        if "TASK: Generate a structured Rule Book" in prompt:
            return "# Rule Book\nArticle 1: follow the law."
        question = prompt.rsplit("USER QUESTION:", 1)[-1].strip()
        return f"ANSWER to {question}"

    def generate_stream(self, prompt, **kw):
        words = self.generate(prompt, **kw).split(" ")
        for i, w in enumerate(words):
            if self.fail_stream_after is not None and i >= self.fail_stream_after:
                raise RuntimeError("model crashed")
            yield w if i == 0 else " " + w


def install_fake_backend(monkeypatch):
    """Patch the shared resources + LLM provider. Returns (qdrant_client, fake_llm)."""
    from kanun_mitra.core import resources
    from kanun_mitra.llm import gemini, ollama_provider

    client = QdrantClient(":memory:")
    monkeypatch.setattr(resources, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(resources, "get_dense_model", lambda: FakeDense())
    monkeypatch.setattr(resources, "get_sparse_model", lambda: FakeSparse())
    monkeypatch.setattr(resources, "get_rerank_model", lambda: None)

    llm = FakeLLM()
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "OLLAMA_MODEL", "fake-model")
    monkeypatch.setattr(ollama_provider, "generate", llm.generate)
    monkeypatch.setattr(ollama_provider, "generate_stream", llm.generate_stream)
    monkeypatch.setattr(gemini, "get_client", lambda: None)
    return client, llm
