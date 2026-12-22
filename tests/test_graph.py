from kanun_mitra.rag import graph


def test_run_rag_with_graph_threads_provider_and_collection(monkeypatch):
    seen = {}

    def fake_refine(q, llm_provider=None, meta=None, chat_history=None):
        seen["refine_provider"] = llm_provider
        seen["refine_history"] = chat_history
        meta["llm_provider"] = "ollama"
        return [q, "variant"]

    def fake_query(user_query, chat_history, refined_queries=None, collection_name=None, llm_provider=None, meta=None,
                   organization_id=None):
        seen.update(collection=collection_name, queries=refined_queries, provider=llm_provider, history=chat_history,
                    org=organization_id)
        meta["llm_provider"] = "ollama"
        return "answer", [{"chunk": "c", "page_number": 1, "score": 1.0}]

    monkeypatch.setattr(graph.qa, "generate_refined_query", fake_refine)
    monkeypatch.setattr(graph.qa, "query_qdrant_rag", fake_query)

    answer, docs, timings, refined = graph.run_rag_with_graph("q", [{"role": "user", "content": "x"}], collection_name="coll", llm_provider="ollama",
                                                        organization_id="org-1")

    assert answer == "answer" and docs[0]["chunk"] == "c"
    assert refined == ["q", "variant"]
    history = [{"role": "user", "content": "x"}]
    assert seen == {"refine_provider": "ollama", "refine_history": history, "collection": "coll",
                    "queries": ["q", "variant"], "provider": "ollama", "history": history, "org": "org-1"}
    assert timings["llm_provider"] == "ollama"
    assert {"refine_query_ms", "retrieve_and_gen_ms", "total_ms"} <= set(timings)


def test_run_rag_with_graph_backwards_compatible_signature(monkeypatch):
    monkeypatch.setattr(graph.qa, "generate_refined_query", lambda q, **kw: [q])
    monkeypatch.setattr(graph.qa, "query_qdrant_rag", lambda **kw: ("a", []))
    assert graph.run_rag_with_graph("q", [])[0] == "a"


def test_format_chat_history_truncates_and_limits():
    from kanun_mitra.rag.qa import format_chat_history

    msgs = [{"role": "user", "content": f"m{i} " + "x" * 50} for i in range(5)]
    out = format_chat_history(msgs, turns=2, max_chars=10)
    assert out.splitlines() == ["user: m3 xxxxxxx …", "user: m4 xxxxxxx …"]
    assert format_chat_history([], turns=3) == ""


def test_history_reaches_prompts(monkeypatch):
    from kanun_mitra.llm.client import LLMResponse
    from kanun_mitra.rag import qa

    prompts = []
    monkeypatch.setattr(qa, "generate", lambda prompt, **kw: prompts.append(prompt) or LLMResponse("a\nb", "ollama"))
    qa.generate_refined_query("what about overtime?", chat_history=[{"role": "user", "content": "working hours?"}])
    assert "working hours?" in prompts[-1] and "what about overtime?" in prompts[-1]


def test_prepare_answer_matches_the_blocking_pipeline(monkeypatch):
    """The streaming path must retrieve the same docs and build the same prompt as query_qdrant_rag."""
    from kanun_mitra.rag import qa

    docs = [{"chunk": "Overtime is 1.5x.", "legal_act_name": "Labour Act", "page_number": 3, "score": 0.9, "id": 1}]
    calls = []
    monkeypatch.setattr(qa, "generate_refined_query", lambda q, **kw: [q, "variant"])
    monkeypatch.setattr(qa, "retrieve_context", lambda q, refined, coll, org: calls.append((q, refined, coll, org)) or docs)
    prompts = []

    class _Resp:
        text, provider = "answer", "ollama"

    monkeypatch.setattr(qa, "generate", lambda prompt, **kw: prompts.append(prompt) or _Resp())

    history = [{"role": "user", "content": "earlier question"}]
    answer, blocking_docs, *_ = graph.run_rag_with_graph("overtime?", history, collection_name="c", organization_id="o")
    prepared = graph.prepare_answer("overtime?", history, "c", None, "o")
    assert prepared.docs == blocking_docs == docs
    assert prepared.prompt == prompts[0]
    assert calls[0] == calls[1] == ("overtime?", ["overtime?", "variant"], "c", "o")


def test_prepare_answer_reports_retrieval_failure(monkeypatch):
    from kanun_mitra.rag import qa

    monkeypatch.setattr(qa, "generate_refined_query", lambda q, **kw: [q])

    def nothing(*a):
        raise qa.RetrievalError("No matching content found in documents.")

    monkeypatch.setattr(qa, "retrieve_context", nothing)
    prepared = graph.prepare_answer("q", [], "c")
    assert prepared.prompt is None and prepared.message.startswith("No matching") and prepared.docs == []
