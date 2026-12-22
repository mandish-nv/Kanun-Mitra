"""FastAPI application: `uvicorn kanun_mitra.api.app:app --port 8000`.

Run ONE worker per process group: model singletons and background ingestion jobs live in-process.
"""
import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from kanun_mitra.api.errors import install_error_handlers
from kanun_mitra.api.routers import admin, auth, chats, documents, health, me, meta, rulebooks
from kanun_mitra.config import settings

API_PREFIX = "/api/v1"


def _startup_housekeeping(warm_models: bool) -> None:
    from kanun_mitra.core import resources
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import documents as doc_svc

    try:
        with session_scope() as session:
            expired = doc_svc.expire_stale_processing(session)
        if expired:
            logging.warning(f"Marked {expired} interrupted ingestion(s) as failed.")
    except Exception as e:
        logging.error(f"Startup DB check failed: {e}")
    if warm_models:
        loaded = resources.warm_up()
        logging.info(f"Resources loaded: {loaded}")


def create_app(*, warm_models: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load models in the background so the server starts accepting /health immediately.
        threading.Thread(target=_startup_housekeeping, args=(warm_models,), daemon=True).start()
        yield

    app = FastAPI(
        title="Kanun Mitra API",
        version="1.0.0",
        description="Nepal legal Q&A and compliance rule-book generation (hybrid RAG).",
        lifespan=lifespan,
    )
    if settings.API_CORS_ORIGINS:
        app.add_middleware(
            CORSMiddleware, allow_origins=settings.API_CORS_ORIGINS, allow_credentials=False,
            allow_methods=["*"], allow_headers=["Authorization", "Content-Type"],
        )
    install_error_handlers(app)
    for module in (health, auth, me, meta, chats, documents, rulebooks, admin):
        app.include_router(module.router, prefix=API_PREFIX)
    return app


app = create_app()
