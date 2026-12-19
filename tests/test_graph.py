from kanun_mitra.rag import graph


def test_run_rag_with_graph_threads_provider_and_collection(monkeypatch):
    seen = {}

    def fake_refine(q, llm_provider=None, meta=None):
        seen["refine_provider"] = llm_provider
        meta["llm_provider"] = "ollama"
        return [q, "variant"]

    def fake_query(user_query, chat_history, refined_queries=None, collection_name=None, llm_provider=None, meta=None):
        seen.update(collection=collection_name, queries=refined_queries, provider=llm_provider, history=chat_history)
        meta["llm_provider"] = "ollama"
        return "answer", [{"chunk": "c", "page_number": 1, "score": 1.0}]

    monkeypatch.setattr(graph.qa, "generate_refined_query", fake_refine)
    monkeypatch.setattr(graph.qa, "query_qdrant_rag", fake_query)

    answer, docs, timings, refined = graph.run_rag_with_graph("q", [{"role": "user", "content": "x"}], collection_name="coll", llm_provider="ollama")

    assert answer == "answer" and docs[0]["chunk"] == "c"
    assert refined == ["q", "variant"]
    assert seen == {"refine_provider": "ollama", "collection": "coll", "queries": ["q", "variant"], "provider": "ollama", "history": [{"role": "user", "content": "x"}]}
    assert timings["llm_provider"] == "ollama"
    assert {"refine_query_ms", "retrieve_and_gen_ms", "total_ms"} <= set(timings)


def test_run_rag_with_graph_backwards_compatible_signature(monkeypatch):
    monkeypatch.setattr(graph.qa, "generate_refined_query", lambda q, **kw: [q])
    monkeypatch.setattr(graph.qa, "query_qdrant_rag", lambda **kw: ("a", []))
    assert graph.run_rag_with_graph("q", [])[0] == "a"
