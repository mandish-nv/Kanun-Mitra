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

    pdf = make_pdf(
        [
            "Labour Act 2074\nSection 28: Working hours shall not exceed 8 hours a day\nand 48 hours a week for any worker.",
            "Section 37: Overtime must be paid at 150 percent\nof the regular wage rate.",
            "Section 45: Every worker is entitled to 98 days of maternity leave,\n60 days of which are paid.",
        ],
        name="labour_act.pdf",
    )
    ingest_documents_to_qdrant([str(pdf)], user_role="user")

    answer, docs, timings, refined = run_rag_with_graph("How many days of maternity leave are given?", [], collection_name=settings.COLLECTION_NAME)
    print("\nANSWER:\n", answer[:800], "\nTIMINGS:", timings, "\nREFINED:", refined)
    assert timings["llm_provider"] == "ollama"
    assert docs and any("98" in d["chunk"] for d in docs)
    assert any(d["page_number"] == 3 for d in docs if "98" in d["chunk"])
    assert "98" in answer

    page_answer, page_docs, _, _ = run_rag_with_graph("What does page 2 say?", [], collection_name=settings.COLLECTION_NAME)
    assert page_docs and all(d["page_number"] == 2 for d in page_docs)

    rules, audit, sources = generate_compliant_rules("IT and Software Companies", "Working hours policy for developers")
    print("\nRULES:\n", rules[:500], "\nAUDIT:\n", audit[:300])
    assert sources and not rules.startswith("Error")
    assert not audit.startswith("Audit failed")
