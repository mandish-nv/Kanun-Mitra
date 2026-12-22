"""Liveness and readiness probes."""
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from kanun_mitra.core import resources
from kanun_mitra.db import session_scope

router = APIRouter(tags=["health"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/ready")
def ready():
    checks = {}
    try:
        with session_scope() as session:
            session.execute(text("SELECT 1"))
        checks["postgres"] = True
    except Exception:
        checks["postgres"] = False
    loaded = resources.status()
    checks["qdrant"] = False
    if loaded["qdrant"]:
        try:
            resources.get_qdrant_client().get_collections()  # a constructed client is not a reachable server
            checks["qdrant"] = True
        except Exception:
            pass
    checks["models"] = all(loaded[k] for k in ("dense", "sparse", "rerank"))
    ok = all(checks.values())
    return JSONResponse(status_code=200 if ok else 503, content={"ready": ok, "checks": checks})
