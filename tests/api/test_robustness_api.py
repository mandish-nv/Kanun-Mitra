"""Regression tests for the full-system review: connection scope, stale/queued ingestion,
orphaned vectors, stream failures, stranded uploads, readiness."""
import threading
import time
import uuid

import pytest
from qdrant_client import models

from tests.api.conftest import parse_sse

API = "/api/v1"


def _pool_checked_out() -> int:
    from kanun_mitra.db.engine import get_engine

    return get_engine().pool.checkedout()


@pytest.fixture
def legal_doc(api, as_user, make_pdf):
    pdf = make_pdf(["# Labour Act\nOvertime is paid at one and a half times the normal wage."], name="labour.pdf")
    r = api.post(f"{API}/documents", headers=as_user("developer"), data={"target": "legal"},
                 files=[("files", ("labour.pdf", pdf.read_bytes(), "application/pdf"))])
    return r.json()["files"][0]["document_id"]


# ---------------- 1. no DB connection is held while answers stream / rules generate / files ingest -------------
def test_no_db_connection_held_during_streamed_answer(api, as_user, monkeypatch, legal_doc):
    from kanun_mitra.api import chat_stream

    seen = []
    real = chat_stream.generate_stream

    def spy(*a, **kw):
        stream = real(*a, **kw)

        def chunks():
            for c in stream.chunks:
                seen.append(_pool_checked_out())
                yield c

        return type(stream)(stream.provider, chunks())

    monkeypatch.setattr(chat_stream, "generate_stream", spy)
    h = as_user("user1")
    chat = api.post(f"{API}/chats", headers=h, json={"assistant": "legal"}).json()
    parse_sse(api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": "overtime?"}).text)
    assert seen and max(seen) == 0, seen


def test_no_db_connection_held_during_rule_generation_or_ingestion(api, as_user, monkeypatch, make_pdf, legal_doc):
    from kanun_mitra.api.routers import rulebooks
    from kanun_mitra.ingestion import pipeline

    seen = {}
    real_rules, real_chunk = rulebooks.generate_compliant_rules, pipeline.chunk_pdf

    def rules_spy(*a, **kw):
        seen["rules"] = _pool_checked_out()
        return real_rules(*a, **kw)

    def chunk_spy(*a, **kw):
        seen["ingest"] = _pool_checked_out()
        return real_chunk(*a, **kw)

    monkeypatch.setattr(rulebooks, "generate_compliant_rules", rules_spy)
    monkeypatch.setattr(pipeline, "chunk_pdf", chunk_spy)
    h = as_user("developer")
    industry = api.get(f"{API}/meta/industries", headers=h).json()[0]
    assert api.post(f"{API}/rulebooks", headers=h, json={"industry": industry, "requirements": "x"}).status_code == 200
    pdf = make_pdf(["# Other Act\nSomething else entirely."], name="other.pdf")
    api.post(f"{API}/documents", headers=h, data={"target": "legal"},
             files=[("files", ("other.pdf", pdf.read_bytes(), "application/pdf"))])
    assert seen == {"rules": 0, "ingest": 0}


# ---------------- 2. a queued upload is kept alive and never expired as stale ----------------
def test_queued_upload_is_kept_alive_while_waiting_for_the_lock(api, as_user, db, monkeypatch, make_pdf):
    from sqlalchemy import text

    from kanun_mitra.db.models import DocumentTarget
    from kanun_mitra.ingestion import pipeline
    from kanun_mitra.services.authz import IngestTarget

    monkeypatch.setattr(pipeline.config, "INGEST_KEEPALIVE_SECONDS", 0.05)  # pipeline reads config.*
    target = IngestTarget(DocumentTarget.LEGAL)
    data = make_pdf(["# Queue Act\nQueued content."], name="queued.pdf").read_bytes()
    doc_id = pipeline.register_upload(data, "queued.pdf", target, uploaded_by=None)

    result = {}
    pipeline.INGEST_LOCK.acquire()  # another (long) ingestion is running
    try:
        worker = threading.Thread(target=lambda: result.update(
            r=pipeline.process_registered_document(doc_id, data, "queued.pdf", target)))
        worker.start()
        with db() as s:  # it has waited "too long" already...
            s.execute(text("UPDATE documents SET updated_at = now() - interval '1 day' WHERE id = :i"), {"i": doc_id})
        time.sleep(0.3)  # ...but the keepalive refreshes it
        assert pipeline.expire_stale_documents() == 0
    finally:
        pipeline.INGEST_LOCK.release()
    worker.join(timeout=30)
    assert result["r"].status == "ingested"
    doc = api.get(f"{API}/documents/{doc_id}", headers=as_user("developer")).json()
    assert doc["status"] == "ready"


# ---------------- 3. expiring a dead job removes its partial vectors ----------------
def test_expired_job_vectors_are_removed(api, as_user, db, backend, make_pdf):
    from sqlalchemy import text

    from kanun_mitra.config import settings
    from kanun_mitra.db.models import DocumentTarget
    from kanun_mitra.ingestion import pipeline
    from kanun_mitra.services.authz import IngestTarget

    client, _ = backend
    data = make_pdf(["# Crash Act\nHalf written."], name="crash.pdf").read_bytes()
    doc_id = pipeline.register_upload(data, "crash.pdf", IngestTarget(DocumentTarget.LEGAL), uploaded_by=None)
    # the process "died" after writing a batch
    pipeline.ensure_collection(client, settings.COLLECTION_NAME)
    client.upsert(settings.COLLECTION_NAME, points=[models.PointStruct(
        id=str(uuid.uuid4()),
        vector={settings.DENSE_VECTOR_NAME: [0.1] * settings.VECTOR_SIZE,
                settings.SPARSE_VECTOR_NAME: models.SparseVector(indices=[1], values=[1.0])},
        payload={"chunk": "half", "document_id": str(doc_id)})])
    with db() as s:
        s.execute(text("UPDATE documents SET updated_at = now() - interval '1 day' WHERE id = :i"), {"i": doc_id})

    # any later upload (or an API restart) expires it and drops its vectors; re-upload is allowed
    again = api.post(f"{API}/documents", headers=as_user("developer"), data={"target": "legal"},
                     files=[("files", ("crash.pdf", data, "application/pdf"))]).json()["files"][0]
    assert again["status"] == "processing"
    old = api.get(f"{API}/documents/{doc_id}", headers=as_user("developer")).json()
    assert old["status"] == "failed" and "Interrupted" in old["error"]
    leftover = client.count(settings.COLLECTION_NAME, count_filter=models.Filter(must=[
        models.FieldCondition(key="document_id", match=models.MatchValue(value=str(doc_id)))])).count
    assert leftover == 0


# ---------------- 6. unexpected failures inside the stream are reported in-band ----------------
def test_unexpected_stream_failure_ends_with_error_and_done(api, as_user, monkeypatch):
    from kanun_mitra.api import chat_stream

    def boom(*a, **kw):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(chat_stream, "prepare_answer", boom)
    h = as_user("user1")
    chat = api.post(f"{API}/chats", headers=h, json={"assistant": "legal"}).json()
    r = api.post(f"{API}/chats/{chat['id']}/messages", headers=h, json={"content": "anything"})
    events = parse_sse(r.text)
    assert [e for e, _ in events] == ["error", "token", "done"] and "secret" not in r.text
    msgs = api.get(f"{API}/chats/{chat['id']}/messages", headers=h).json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]  # the question is answered, not left dangling


# ---------------- 8. a failing multi-file upload doesn't strand earlier files ----------------
def test_failed_upload_request_does_not_strand_registered_files(api, as_user, monkeypatch, make_pdf):
    from fastapi.testclient import TestClient

    from kanun_mitra.api.app import create_app
    from kanun_mitra.ingestion import pipeline

    real = pipeline.register_upload
    calls = []

    def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("database hiccup")
        return real(*a, **kw)

    monkeypatch.setattr(pipeline, "register_upload", flaky)
    h = as_user("developer")
    one = make_pdf(["# One\nfirst"], name="one.pdf").read_bytes()
    two = make_pdf(["# Two\nsecond"], name="two.pdf").read_bytes()
    with TestClient(create_app(warm_models=False), raise_server_exceptions=False) as quiet:
        r = quiet.post(f"{API}/documents", headers=h, data={"target": "legal"},
                       files=[("files", ("one.pdf", one, "application/pdf")),
                              ("files", ("two.pdf", two, "application/pdf"))])
    assert r.status_code == 500
    docs = api.get(f"{API}/documents", headers=h).json()
    assert [(d["filename"], d["status"]) for d in docs] == [("one.pdf", "failed")]
    # and the same file can be uploaded again right away
    monkeypatch.setattr(pipeline, "register_upload", real)
    again = api.post(f"{API}/documents", headers=h, data={"target": "legal"},
                     files=[("files", ("one.pdf", one, "application/pdf"))]).json()["files"][0]
    assert again["status"] == "processing"


# ---------------- 9. readiness actually contacts Qdrant ----------------
def test_ready_reports_unreachable_qdrant(api, monkeypatch):
    from kanun_mitra.core import resources

    class Unreachable:
        def get_collections(self):
            raise ConnectionError("refused")

    monkeypatch.setattr(resources, "status", lambda: {"qdrant": True, "dense": True, "sparse": True, "rerank": True})
    monkeypatch.setattr(resources, "get_qdrant_client", lambda: Unreachable())
    r = api.get(f"{API}/ready")
    assert r.status_code == 503 and r.json()["checks"]["qdrant"] is False
