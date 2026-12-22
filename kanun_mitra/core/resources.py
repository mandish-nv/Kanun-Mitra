"""
Heavy shared resources: Qdrant client, dense/sparse embedding models and the re-ranker.

Framework-agnostic, thread-safe lazy singletons (the API serves requests from a threadpool).
Each loader returns `None` (and logs the error) instead of raising, as callers check for it.
"""
import logging
import threading
from typing import Any, Callable, Optional

from kanun_mitra.config import settings

_LOCKS: dict[str, threading.Lock] = {name: threading.Lock() for name in ("qdrant", "dense", "sparse", "rerank")}
_INSTANCES: dict[str, Any] = {}


def _lazy(name: str, factory: Callable[[], Any], label: str) -> Optional[Any]:
    instance = _INSTANCES.get(name)
    if instance is not None:
        return instance
    with _LOCKS[name]:
        instance = _INSTANCES.get(name)  # another thread may have finished loading meanwhile
        if instance is None:
            try:
                instance = factory()
            except Exception as e:
                logging.error(f"Error loading {label}: {e}")
                return None
            _INSTANCES[name] = instance
    return instance


def _make_qdrant():
    from qdrant_client import QdrantClient

    if settings.QDRANT_PATH:
        return QdrantClient(path=settings.QDRANT_PATH)
    return QdrantClient(url=settings.QDRANT_URL)


def _make_dense():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.DENSE_MODEL_NAME)


def _make_sparse():
    from fastembed import SparseTextEmbedding

    return SparseTextEmbedding(model_name=settings.SPARSE_MODEL_NAME)


def _make_rerank():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(settings.RERANK_MODEL_NAME)


def get_qdrant_client():
    """Shared Qdrant client (embedded mode if QDRANT_PATH is set)."""
    return _lazy("qdrant", _make_qdrant, "Qdrant client")


def get_dense_model():
    """Dense embeddings model (LangChain wrapper)."""
    return _lazy("dense", _make_dense, "dense model")


def get_sparse_model():
    """Sparse embeddings model (FastEmbed BM25)."""
    return _lazy("sparse", _make_sparse, "sparse model (fastembed)")


def get_rerank_model():
    """CrossEncoder used for re-ranking."""
    return _lazy("rerank", _make_rerank, "re-rank model")


def warm_up() -> dict[str, bool]:
    """Load everything up front (API startup). Returns which resources are available."""
    return {
        "qdrant": get_qdrant_client() is not None,
        "dense": get_dense_model() is not None,
        "sparse": get_sparse_model() is not None,
        "rerank": get_rerank_model() is not None,
    }


def status() -> dict[str, bool]:
    """Which resources are loaded right now (no loading)."""
    return {name: _INSTANCES.get(name) is not None for name in _LOCKS}


def reset() -> None:
    """Drop cached instances (tests)."""
    _INSTANCES.clear()
