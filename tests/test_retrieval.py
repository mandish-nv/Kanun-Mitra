from kanun_mitra.retrieval import search


def test_extract_page_number():
    assert search.extract_page_number("What does page 10 say?") == 10
    assert search.extract_page_number("PAGE   3 summary") == 3
    assert search.extract_page_number("no reference here") is None


def test_rrf_fusion_merges_and_dedupes():
    a = [{"chunk": "x"}, {"chunk": "y"}]
    b = [{"chunk": "y"}, {"chunk": "z"}]
    fused = search.rrf_fusion([a, b])
    chunks = [d["chunk"] for d in fused]
    assert chunks[0] == "y"  # appears in both lists
    assert sorted(chunks) == ["x", "y", "z"]
    assert fused[0]["score"] > fused[1]["score"]


def test_rerank_documents_sorts_and_truncates(monkeypatch):
    class FakeReranker:
        def predict(self, pairs):
            return [len(chunk) for _, chunk in pairs]

    monkeypatch.setattr(search.resources, "get_rerank_model", lambda: FakeReranker())
    docs = [{"chunk": "a"}, {"chunk": "abc"}, {"chunk": "ab"}]
    out = search.rerank_documents("q", docs, top_k=2)
    assert [d["chunk"] for d in out] == ["abc", "ab"]


def test_rerank_without_model_returns_head(monkeypatch):
    monkeypatch.setattr(search.resources, "get_rerank_model", lambda: None)
    docs = [{"chunk": str(i)} for i in range(5)]
    assert search.rerank_documents("q", docs, top_k=3) == docs[:3]
