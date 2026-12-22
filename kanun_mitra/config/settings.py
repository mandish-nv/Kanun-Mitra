"""
Runtime settings for Kanun Mitra.

Every value can be overridden through environment variables (loaded from `.env`).
Defaults match the original hard-coded configuration.
"""
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------- PATHS ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESOURCES_DIR = PROJECT_ROOT / "resources"
ASSETS_DIR = PROJECT_ROOT / "assets"
RULES_DIR = RESOURCES_DIR / "rules"

# Setup Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Load environment variables (project-root .env, regardless of CWD)
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        logging.warning(f"Invalid integer for {name}; using default {default}.")
        return default


# ---------------- API KEYS ----------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# ---------------- QDRANT CONFIG ----------------
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "pdf_rag_hybrid_collection")
ORGANIZATION_COLLECTION_NAME = os.getenv("ORGANIZATION_COLLECTION_NAME", "organization_collection")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = _env_int("QDRANT_PORT", 6333)
QDRANT_URL = os.getenv("QDRANT_URL") or f"http://{QDRANT_HOST}:{QDRANT_PORT}"
# Optional: path for embedded/local Qdrant (no server needed). Takes precedence over QDRANT_URL.
QDRANT_PATH = os.getenv("QDRANT_PATH") or None

# Dense Configuration (all-MiniLM-L6-v2)
DENSE_MODEL_NAME = os.getenv("DENSE_MODEL_NAME", "all-MiniLM-L6-v2")
VECTOR_SIZE = 384
DENSE_VECTOR_NAME = "dense_vector"

# Sparse Configuration
SPARSE_MODEL_NAME = "Qdrant/bm25"
SPARSE_VECTOR_NAME = "sparse_vector"

# ---------------- RERANKING CONFIG ----------------
# Using a standard Cross-Encoder for high-accuracy re-ranking
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
TOP_K_RERANK = 10  # Number of docs to pass to LLM after re-ranking

# ---------------- LLM CONFIG ----------------
# Provider selection: "auto" (Gemini, falling back to Ollama), "gemini", or "ollama"
LLM_PROVIDERS = ("auto", "gemini", "ollama")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto").strip().lower()
if LLM_PROVIDER not in LLM_PROVIDERS:
    logging.warning(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}'; falling back to 'auto'.")
    LLM_PROVIDER = "auto"

# Gemini
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-flash-lite")

# Ollama (local fallback)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# No default model: set OLLAMA_MODEL in .env to any model you have pulled (`ollama list`).
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip()
OLLAMA_NUM_CTX = _env_int("OLLAMA_NUM_CTX", 8192)
OLLAMA_TIMEOUT = _env_int("OLLAMA_TIMEOUT", 300)

# Generation Configs exposed for control
GEN_CONFIG = {
    "temperature": 0.2,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 8192, # not used
}

# ---------------- DATABASE (Postgres) ----------------
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://localhost/kanun_mitra")
# Server URL used by tests to create/drop throwaway databases (database name is replaced)
TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "postgresql+psycopg://localhost/postgres")

# ---------------- APP BEHAVIOUR ----------------
CHAT_HISTORY_TURNS = _env_int("CHAT_HISTORY_TURNS", 3)      # messages fed back into prompts
CHAT_HISTORY_CHARS = _env_int("CHAT_HISTORY_CHARS", 600)    # per-message truncation for prompts
CHAT_RENDER_LIMIT = _env_int("CHAT_RENDER_LIMIT", 20)       # messages rendered before "show earlier"
INGEST_BATCH_SIZE = _env_int("INGEST_BATCH_SIZE", 64)       # chunks per embedding/upsert batch
GEMINI_COOLDOWN_SECONDS = _env_int("GEMINI_COOLDOWN_SECONDS", 600)          # after auth/client errors
GEMINI_RATE_LIMIT_COOLDOWN_SECONDS = _env_int("GEMINI_RATE_LIMIT_COOLDOWN_SECONDS", 60)  # after exhausted 429s
INGEST_STALE_MINUTES = _env_int("INGEST_STALE_MINUTES", 10)  # 'processing' rows without heartbeat -> failed
INGEST_KEEPALIVE_SECONDS = _env_int("INGEST_KEEPALIVE_SECONDS", 60)  # live jobs (queued or running) heartbeat this often

# ---------------- API (FastAPI backend) ----------------
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")  # used by the Streamlit UI
API_TIMEOUT_SECONDS = _env_int("API_TIMEOUT_SECONDS", 600)
JWT_SECRET = os.getenv("JWT_SECRET", "")          # empty -> random per process (development only)
JWT_ACCESS_MINUTES = _env_int("JWT_ACCESS_MINUTES", 15)
JWT_REFRESH_DAYS = _env_int("JWT_REFRESH_DAYS", 7)
MAX_UPLOAD_MB = _env_int("MAX_UPLOAD_MB", 50)
API_CORS_ORIGINS = [o.strip() for o in os.getenv("API_CORS_ORIGINS", "").split(",") if o.strip()]
