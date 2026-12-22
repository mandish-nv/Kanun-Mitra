"""
Opt-in end-to-end test: real embedding/re-rank models, embedded Qdrant and a running Ollama.

    RUN_E2E=1 OLLAMA_MODEL=<pulled model> .venv/bin/python -m pytest -m e2e -s

Uses LLM_PROVIDER=auto with no Gemini key, so it also exercises the Ollama fallback.
"""
import os

import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(os.getenv("RUN_E2E") != "1", reason="set RUN_E2E=1 to run end-to-end tests"),
]


@pytest.fixture
def local_stack(monkeypatch):
    from qdrant_client import QdrantClient

    from kanun_mitra.config import settings
    from kanun_mitra.core import resources
    from kanun_mitra.llm import gemini

    if not settings.OLLAMA_MODEL:
        pytest.skip("OLLAMA_MODEL not set")
    client = QdrantClient(":memory:")
    monkeypatch.setattr(resources, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "auto")
    # Simulate "no Gemini key"
    monkeypatch.setattr(gemini, "get_client", lambda: None)
    return client


def test_ingest_query_and_rules_with_ollama(local_stack, make_pdf):
    from kanun_mitra.config import settings
    from kanun_mitra.ingestion.pipeline import ingest_documents_to_qdrant
    from kanun_mitra.rag.graph import run_rag_with_graph
    from kanun_mitra.rag.rule_generator import generate_compliant_rules

    # Each page is longer than one chunk (600 chars) so chunks don't span pages.
    filler = "\n".join(f"General provision {i} applies to employers and workers alike." for i in range(12))
    pdf = make_pdf(
        [
            "Labour Act 2074\nSection 28: Working hours shall not exceed 8 hours a day\nand 48 hours a week for any worker.\n" + filler,
            "Section 37: Overtime must be paid at 150 percent\nof the regular wage rate.\n" + filler,
            "Section 45: Every worker is entitled to 98 days of maternity leave,\n60 days of which are paid.\n" + filler,
        ],
        name="labour_act.pdf",
    )
    from kanun_mitra.db.models import DocumentTarget
    from kanun_mitra.services.authz import IngestTarget

    results = ingest_documents_to_qdrant([str(pdf)], IngestTarget(DocumentTarget.LEGAL), use_registry=False)
    assert results[0].status == "ingested"

    answer, docs, timings, refined = run_rag_with_graph("How many days of maternity leave are given?", [], collection_name=settings.COLLECTION_NAME)
    print("\nANSWER:\n", answer[:800], "\nTIMINGS:", timings, "\nREFINED:", refined)
    assert timings["llm_provider"] == "ollama"
    hits = [d for d in docs if "98 days" in d["chunk"]]
    assert hits and all(d["page_number"] == 3 for d in hits)
    assert "98" in answer

    page_answer, page_docs, _, _ = run_rag_with_graph("What does page 2 say?", [], collection_name=settings.COLLECTION_NAME)
    assert page_docs and all(d["page_number"] == 2 for d in page_docs)

    rules, audit, sources = generate_compliant_rules("IT and Software Companies", "Working hours policy for developers")
    print("\nRULES:\n", rules[:500], "\nAUDIT:\n", audit[:300])
    assert sources and not rules.startswith("Error")
    assert not audit.startswith("Audit failed")


def test_org_flow_through_the_api(local_stack, make_pdf, seeded):
    """Through the HTTP API with real models + Ollama: admin uploads (202 + background ingestion),
    the employee gets streamed answers, history persists and resolves a follow-up question."""
    from fastapi.testclient import TestClient

    from kanun_mitra.api.app import create_app
    from tests.api.conftest import login, parse_sse

    api = TestClient(create_app(warm_models=False))
    admin = {"Authorization": f"Bearer {login(api, 'admin1')['access_token']}"}
    emp = {"Authorization": f"Bearer {login(api, 'employee1')['access_token']}"}
    (org,) = api.get("/api/v1/me/orgs", headers=emp).json()

    filler = "\n".join(f"Internal note {i} for staff of the company." for i in range(12))
    pdf = make_pdf([
        "Staff Handbook\nRemote work is allowed up to 2 days per week with manager approval.\n" + filler,
        "Annual leave: employees receive 18 days of paid annual leave per year.\n" + filler,
    ], name="handbook.pdf")
    up = api.post("/api/v1/documents", headers=admin, data={"target": "organization", "organization_id": org["id"]},
                  files=[("files", ("handbook.pdf", pdf.read_bytes(), "application/pdf"))])
    assert up.status_code == 202
    doc = api.get(f"/api/v1/documents/{up.json()['files'][0]['document_id']}", headers=admin).json()
    assert doc["status"] == "ready" and doc["chunk_count"] > 0, doc

    chat = api.post("/api/v1/chats", headers=emp, json={"assistant": "organization", "organization_id": org["id"]}).json()

    def ask(question):
        events = parse_sse(api.post(f"/api/v1/chats/{chat['id']}/messages", headers=emp,
                                    json={"content": question}).text)
        tokens = [d for e, d in events if e == "token"]
        done = next(d for e, d in events if e == "done")
        return "".join(tokens), len(tokens), done

    a1, n1, done1 = ask("How many remote work days are allowed per week?")
    print("\nORG ANSWER 1:\n", a1[:400], "\nTIMINGS:", done1["timings"])
    assert done1["llm_provider"] == "ollama" and n1 > 1 and "2" in a1  # streamed in several chunks

    a2, _, done2 = ask("And how many days of annual leave?")
    print("\nORG ANSWER 2:\n", a2[:400], "\nREFINED:", done2["refined_queries"])
    assert "18" in a2

    msgs = api.get(f"/api/v1/chats/{chat['id']}/messages", headers=emp).json()
    assert msgs["total"] == 4

    # A user outside the organization can't query it
    outsider = {"Authorization": f"Bearer {login(api, 'user1')['access_token']}"}
    assert api.post("/api/v1/chats", headers=outsider,
                    json={"assistant": "organization", "organization_id": org["id"]}).status_code == 403
