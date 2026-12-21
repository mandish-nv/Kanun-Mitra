import re
import uuid

import numpy as np
import pytest
from qdrant_client import QdrantClient

from kanun_mitra.config import settings
from kanun_mitra.db.models import DocumentTarget
from kanun_mitra.ingestion import pipeline
from kanun_mitra.retrieval import search
from kanun_mitra.services.authz import IngestTarget

LEGAL = IngestTarget(DocumentTarget.LEGAL)


def _org(org_id=None):
    return IngestTarget(DocumentTarget.ORGANIZATION, org_id or uuid.uuid4())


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


@pytest.fixture
def qdrant(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(pipeline.resources, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(pipeline.resources, "get_dense_model", lambda: FakeDense())
    monkeypatch.setattr(pipeline.resources, "get_sparse_model", lambda: FakeSparse())
    monkeypatch.setattr(search.resources, "get_rerank_model", lambda: None)
    return client


def _pages(n, lines=12):
    return [
        "\n".join(f"P{p}MARK line {i} of the employment rules on page {p}." for i in range(lines))
        for p in range(1, n + 1)
    ]


def _all_points(client, collection):
    points, _ = client.scroll(collection, limit=1000, with_payload=True)
    return [p.payload for p in points]


def test_locate_and_page_mapping():
    starts, numbers = [0, 10, 25], [1, 2, 3]
    assert pipeline.page_for_offset(starts, numbers, 0) == 1
    assert pipeline.page_for_offset(starts, numbers, 12) == 2
    assert pipeline.page_for_offset(starts, numbers, 99) == 3
    assert pipeline.page_for_offset(starts, numbers, -1) == 0
    assert pipeline.locate_chunk("aaa\nbbb ccc", "  bbb ccc") == 4
    assert pipeline.locate_chunk("aaa", "zzz") == -1


def test_pdf_to_markdown_with_pages(make_pdf):
    md, starts, numbers = pipeline.pdf_to_markdown_with_pages(str(make_pdf(_pages(3))))
    assert numbers == [1, 2, 3]
    assert starts[0] == 0 and starts == sorted(starts)
    assert "P2MARK" in md[starts[1]:starts[2]]


def test_ingest_sets_page_numbers_source_and_offsets(qdrant, make_pdf):
    pdf_a = make_pdf(_pages(3), name="labour_act.pdf")
    pdf_b = make_pdf(_pages(2), name="tax_act.pdf")

    pipeline.ingest_documents_to_qdrant([str(pdf_a)], LEGAL, use_registry=False)
    first = _all_points(qdrant, settings.COLLECTION_NAME)
    assert first, "nothing ingested"
    assert {p["source_file"] for p in first} == {"labour_act.pdf"}
    for p in first:
        marker = int(re.search(r"P(\d+)MARK", p["chunk"]).group(1))
        assert p["page_number"] == marker
    assert {p["page_number"] for p in first} == {1, 2, 3}

    # Second ingestion continues the id sequences
    pipeline.ingest_documents_to_qdrant([str(pdf_b)], LEGAL, use_registry=False)
    payloads = _all_points(qdrant, settings.COLLECTION_NAME)
    ids = sorted(p["file_chunk_id"] for p in payloads)
    assert ids == list(range(len(payloads)))
    assert {p["global_chunk_id"] for p in payloads if p["source_file"] == "tax_act.pdf"} == {1}


def test_organization_target_goes_to_org_collection_with_tenant(qdrant, make_pdf):
    target = _org()
    pipeline.ingest_documents_to_qdrant([str(make_pdf(_pages(1)))], target, use_registry=False)
    assert qdrant.collection_exists(settings.ORGANIZATION_COLLECTION_NAME)
    assert not qdrant.collection_exists(settings.COLLECTION_NAME)
    payloads = _all_points(qdrant, settings.ORGANIZATION_COLLECTION_NAME)
    assert {p["organization_id"] for p in payloads} == {str(target.organization_id)}
    assert len({p["document_id"] for p in payloads}) == 1


def test_uploaded_file_objects_keep_original_name(qdrant, make_pdf):
    path = make_pdf(_pages(1), name="tmp123.pdf")

    class Upload:
        name = "Companies_Act.pdf"

        def getvalue(self):
            return path.read_bytes()

    pipeline.ingest_documents_to_qdrant([Upload()], LEGAL, use_registry=False)
    assert {p["source_file"] for p in _all_points(qdrant, settings.COLLECTION_NAME)} == {"Companies_Act.pdf"}


def test_repeated_boilerplate_keeps_correct_pages(qdrant, make_pdf):
    """Chunks starting with a line that repeats across pages must not map to an earlier page."""
    boiler = "The employer shall maintain records as prescribed."
    pages = [
        ("# Chapter {p} Heading\n".format(p=p) if p in (1, 3) else "")
        + "\n".join(boiler if i % 5 == 0 else f"P{p}MARK clause {i} about working hours and leave entitlements." for i in range(30))
        for p in range(1, 6)
    ]
    pipeline.ingest_documents_to_qdrant([str(make_pdf(pages))], LEGAL, use_registry=False)
    payloads = _all_points(qdrant, settings.COLLECTION_NAME)
    wrong = []
    for p in payloads:
        marks = {int(m) for m in re.findall(r"P(\d+)MARK", p["chunk"])}
        if marks and p["page_number"] not in marks:
            wrong.append((p["page_number"], sorted(marks), p["chunk"][:40]))
    assert not wrong, f"{len(wrong)}/{len(payloads)} chunks mapped to the wrong page: {wrong}"


def test_batched_upserts_keep_continuous_ids(qdrant, make_pdf, monkeypatch):
    monkeypatch.setattr(pipeline.config, "INGEST_BATCH_SIZE", 3)
    results = pipeline.ingest_documents_to_qdrant([str(make_pdf(_pages(4)))], LEGAL, use_registry=False)
    payloads = _all_points(qdrant, settings.COLLECTION_NAME)
    assert results[0].status == "ingested" and results[0].chunks == len(payloads) > 3
    assert sorted(p["file_chunk_id"] for p in payloads) == list(range(len(payloads)))
    assert results[0].pages == 4


def _search(qdrant, query, collection, org_id=None):
    return search.perform_hybrid_search(query, qdrant, FakeDense(), FakeSparse(), collection_name=collection,
                                        organization_id=str(org_id) if org_id else None)


def test_tenant_isolation(qdrant, make_pdf):
    org_a, org_b = uuid.uuid4(), uuid.uuid4()
    pipeline.ingest_documents_to_qdrant([str(make_pdf(["ALPHA policy text about leave.\n" * 3], name="a.pdf"))],
                                        _org(org_a), use_registry=False)
    pipeline.ingest_documents_to_qdrant([str(make_pdf(["BETA policy text about leave.\n" * 3], name="b.pdf"))],
                                        _org(org_b), use_registry=False)
    pipeline.ingest_documents_to_qdrant([str(make_pdf(["LEGAL act text about leave.\n" * 3], name="law.pdf"))],
                                        LEGAL, use_registry=False)

    org_coll = settings.ORGANIZATION_COLLECTION_NAME
    hits_a = _search(qdrant, "policy leave", org_coll, org_a)
    assert hits_a and all(h["source_file"] == "a.pdf" for h in hits_a)
    hits_b = _search(qdrant, "policy leave", org_coll, org_b)
    assert hits_b and all(h["source_file"] == "b.pdf" for h in hits_b)
    # Org collection never searched without a tenant
    assert _search(qdrant, "policy leave", org_coll) == []
    # Legal search never returns org chunks
    legal_hits = _search(qdrant, "policy leave", settings.COLLECTION_NAME)
    assert legal_hits and all(h["source_file"] == "law.pdf" for h in legal_hits)


def test_page_and_tenant_filters_combine(qdrant, make_pdf):
    org_id = uuid.uuid4()
    pipeline.ingest_documents_to_qdrant([str(make_pdf(_pages(3)))], _org(org_id), use_registry=False)
    hits = search.perform_hybrid_search("employment rules", qdrant, FakeDense(), FakeSparse(), page_filter=2,
                                        collection_name=settings.ORGANIZATION_COLLECTION_NAME, organization_id=str(org_id))
    assert hits and {h["page_number"] for h in hits} == {2}


def test_registry_dedupe_permissions_and_delete(qdrant, make_pdf, seeded, db):
    from kanun_mitra.services import documents as doc_svc
    from kanun_mitra.services import organizations as org_svc
    from kanun_mitra.services.errors import PermissionDenied

    with db() as s:
        default = org_svc.get_org_by_slug(s, "default-organization")
    target = IngestTarget(DocumentTarget.ORGANIZATION, default.id)
    pdf = str(make_pdf(_pages(2), name="handbook.pdf"))

    # employee may not ingest; admin may ingest into an owned org but not into legal
    with pytest.raises(PermissionDenied):
        pipeline.ingest_documents_to_qdrant([pdf], target, actor=seeded["employee1"])
    with pytest.raises(PermissionDenied):
        pipeline.ingest_documents_to_qdrant([pdf], LEGAL, actor=seeded["admin1"])

    first = pipeline.ingest_documents_to_qdrant([pdf], target, actor=seeded["admin1"])
    second = pipeline.ingest_documents_to_qdrant([pdf], target, actor=seeded["admin1"])
    assert first[0].status == "ingested" and second[0].status == "duplicate"

    with db() as s:
        (doc,) = doc_svc.list_documents(s)
    assert doc.chunk_count == first[0].chunks and doc.page_count == 2 and doc.uploaded_by == "admin1"
    assert len(_all_points(qdrant, settings.ORGANIZATION_COLLECTION_NAME)) == doc.chunk_count

    pipeline.delete_document(doc.id, actor_id=uuid.UUID(seeded["developer"]["id"]))
    assert _all_points(qdrant, settings.ORGANIZATION_COLLECTION_NAME) == []
    with db() as s:
        assert doc_svc.list_documents(s) == []
    # after deletion the same content can be ingested again
    assert pipeline.ingest_documents_to_qdrant([pdf], target, actor=seeded["admin1"])[0].status == "ingested"


def test_failed_ingestion_is_recorded(qdrant, seeded, db):
    from kanun_mitra.db.models import DocumentStatus
    from kanun_mitra.services import documents as doc_svc

    results = pipeline.ingest_documents_to_qdrant([b"not a pdf"], LEGAL, actor=seeded["developer"], display_names=["bad.pdf"])
    assert results[0].status == "failed"
    with db() as s:
        (doc,) = doc_svc.list_documents(s)
    assert doc.status == DocumentStatus.FAILED and doc.error


def test_failed_batch_leaves_no_searchable_chunks(qdrant, make_pdf, seeded, db, monkeypatch):
    """A failure after some batches were upserted must remove them (no orphans; clean retry)."""
    from kanun_mitra.db.models import DocumentStatus
    from kanun_mitra.services import documents as doc_svc

    monkeypatch.setattr(pipeline.config, "INGEST_BATCH_SIZE", 1)
    pdf = str(make_pdf(_pages(3), name="flaky.pdf"))
    real = FakeDense.embed_documents
    calls = {"n": 0}

    def flaky(self, texts):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("embedding backend crashed")
        return real(self, texts)

    monkeypatch.setattr(FakeDense, "embed_documents", flaky)
    (res,) = pipeline.ingest_documents_to_qdrant([pdf], LEGAL, actor=seeded["developer"])
    assert calls["n"] == 2, "test needs at least two batches"
    assert res.status == "failed"
    assert _all_points(qdrant, settings.COLLECTION_NAME) == []
    with db() as s:
        (doc,) = doc_svc.list_documents(s, include_deleted=True)
    assert doc.status == DocumentStatus.FAILED

    monkeypatch.setattr(FakeDense, "embed_documents", real)
    (retry,) = pipeline.ingest_documents_to_qdrant([pdf], LEGAL, actor=seeded["developer"])
    assert retry.status == "ingested"
    assert len(_all_points(qdrant, settings.COLLECTION_NAME)) == retry.chunks


def test_delete_during_ingestion_aborts_and_cleans_up(qdrant, make_pdf, seeded, db, monkeypatch):
    """Deleting a document mid-ingestion must not resurrect it or leave late batches behind."""
    from kanun_mitra.db.models import DocumentStatus
    from kanun_mitra.services import documents as doc_svc

    monkeypatch.setattr(pipeline.config, "INGEST_BATCH_SIZE", 1)
    pdf = str(make_pdf(_pages(2), name="race.pdf"))
    dev_id = uuid.UUID(seeded["developer"]["id"])
    real_upsert = qdrant.upsert
    state = {"n": 0}

    def upsert_then_delete(*a, **kw):
        out = real_upsert(*a, **kw)
        state["n"] += 1
        if state["n"] == 1:  # someone deletes the document right after the first batch lands
            with db() as s:
                (doc,) = doc_svc.list_documents(s)
            pipeline.delete_document(doc.id, actor_id=dev_id)
        return out

    monkeypatch.setattr(qdrant, "upsert", upsert_then_delete)
    (res,) = pipeline.ingest_documents_to_qdrant([pdf], LEGAL, actor=seeded["developer"])
    assert res.status == "failed"
    assert _all_points(qdrant, settings.COLLECTION_NAME) == []
    with db() as s:
        (doc,) = doc_svc.list_documents(s, include_deleted=True)
    assert doc.status == DocumentStatus.DELETED


def test_only_developers_can_delete_documents(qdrant, make_pdf, seeded, db):
    from kanun_mitra.services import documents as doc_svc
    from kanun_mitra.services import organizations as org_svc
    from kanun_mitra.services.errors import PermissionDenied

    with db() as s:
        default = org_svc.get_org_by_slug(s, "default-organization")
    pdf = str(make_pdf(_pages(1), name="mine.pdf"))
    pipeline.ingest_documents_to_qdrant([pdf], IngestTarget(DocumentTarget.ORGANIZATION, default.id), actor=seeded["admin1"])
    with db() as s:
        (doc,) = doc_svc.list_documents(s)
    with pytest.raises(PermissionDenied):
        pipeline.delete_document(doc.id, actor_id=uuid.UUID(seeded["admin1"]["id"]))
    assert _all_points(qdrant, settings.ORGANIZATION_COLLECTION_NAME)


def test_ingestion_permission_uses_current_role(qdrant, make_pdf, seeded, db):
    """A stale session role must not grant ingestion after a demotion/deactivation."""
    from kanun_mitra.services import users as user_svc
    from kanun_mitra.services.errors import PermissionDenied

    pdf = str(make_pdf(_pages(1), name="x.pdf"))
    dev = seeded["developer"]
    with db() as s:
        user_svc.set_active(s, uuid.UUID(dev["id"]), False)
    with pytest.raises(PermissionDenied):
        pipeline.ingest_documents_to_qdrant([pdf], LEGAL, actor=dev)  # session still says "developer"
