import re

import pytest
from qdrant_client import QdrantClient

from kanun_mitra.config import settings
from kanun_mitra.ingestion import pipeline


class FakeDense:
    def embed_query(self, text):
        v = [0.0] * settings.VECTOR_SIZE
        v[hash(text) % settings.VECTOR_SIZE] = 1.0
        return v


class _Sparse:
    def __init__(self, text):
        self.text = text

    def as_object(self):
        idx = sorted({hash(w) % 10000 for w in self.text.split()})
        return {"indices": idx, "values": [1.0] * len(idx)}


class FakeSparse:
    def embed(self, texts, **kw):
        return (_Sparse(t) for t in texts)


@pytest.fixture
def qdrant(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(pipeline.resources, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(pipeline.resources, "get_dense_model", lambda: FakeDense())
    monkeypatch.setattr(pipeline.resources, "get_sparse_model", lambda: FakeSparse())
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

    pipeline.ingest_documents_to_qdrant([str(pdf_a)], user_role="user")
    first = _all_points(qdrant, settings.COLLECTION_NAME)
    assert first, "nothing ingested"
    assert {p["source_file"] for p in first} == {"labour_act.pdf"}
    for p in first:
        marker = int(re.search(r"P(\d+)MARK", p["chunk"]).group(1))
        assert p["page_number"] == marker
    assert {p["page_number"] for p in first} == {1, 2, 3}

    # Second ingestion continues the id sequences
    pipeline.ingest_documents_to_qdrant([str(pdf_b)], user_role="user")
    payloads = _all_points(qdrant, settings.COLLECTION_NAME)
    ids = sorted(p["file_chunk_id"] for p in payloads)
    assert ids == list(range(len(payloads)))
    assert {p["global_chunk_id"] for p in payloads if p["source_file"] == "tax_act.pdf"} == {1}


def test_admin_ingests_into_organization_collection(qdrant, make_pdf):
    pipeline.ingest_documents_to_qdrant([str(make_pdf(_pages(1)))], user_role="admin")
    assert qdrant.collection_exists(settings.ORGANIZATION_COLLECTION_NAME)
    assert not qdrant.collection_exists(settings.COLLECTION_NAME)


def test_uploaded_file_objects_keep_original_name(qdrant, make_pdf):
    path = make_pdf(_pages(1), name="tmp123.pdf")

    class Upload:
        name = "Companies_Act.pdf"

        def getvalue(self):
            return path.read_bytes()

    pipeline.ingest_documents_to_qdrant([Upload()], user_role="user")
    assert {p["source_file"] for p in _all_points(qdrant, settings.COLLECTION_NAME)} == {"Companies_Act.pdf"}


def test_repeated_boilerplate_keeps_correct_pages(qdrant, make_pdf):
    """Chunks starting with a line that repeats across pages must not map to an earlier page."""
    boiler = "The employer shall maintain records as prescribed."
    pages = [
        ("# Chapter {p} Heading\n".format(p=p) if p in (1, 3) else "")
        + "\n".join(boiler if i % 5 == 0 else f"P{p}MARK clause {i} about working hours and leave entitlements." for i in range(30))
        for p in range(1, 6)
    ]
    pipeline.ingest_documents_to_qdrant([str(make_pdf(pages))], user_role="user")
    payloads = _all_points(qdrant, settings.COLLECTION_NAME)
    wrong = []
    for p in payloads:
        marks = {int(m) for m in re.findall(r"P(\d+)MARK", p["chunk"])}
        if marks and p["page_number"] not in marks:
            wrong.append((p["page_number"], sorted(marks), p["chunk"][:40]))
    assert not wrong, f"{len(wrong)}/{len(payloads)} chunks mapped to the wrong page: {wrong}"
