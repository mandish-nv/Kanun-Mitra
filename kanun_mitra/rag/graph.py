"""LangGraph pipeline: refine_query -> retrieve_docs (search + RRF + re-rank + generate) -> final_answer."""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langgraph.graph import END, StateGraph

from kanun_mitra.rag import qa


@dataclass
class RAGState:
    user_query: str
    refined_queries: List[str] = field(default_factory=list)
    retrieved_docs: List[Dict[str, Any]] | None = None
    answer: str | None = None
    chat_history: list | None = None
    timings: Dict[str, float] = field(default_factory=dict)


# -------------------- NODES --------------------

def refine_query_node(state: dict) -> dict:
    """
    Generates N parallel queries for better coverage.
    """
    start = time.time()
    
    # Returns a List[str] containing original + generated queries
    meta: Dict[str, Any] = {}
    refined_list = qa.generate_refined_query(
        state["user_query"],
        llm_provider=state.get("llm_provider"),
        meta=meta,
        chat_history=state.get("chat_history") or [],
    )
    state["refined_queries"] = refined_list

    state["timings"]["refine_query_ms"] = (time.time() - start) * 1000
    if meta.get("llm_provider"):
        state["timings"]["llm_provider"] = meta["llm_provider"]
    return state


def retrieve_docs_node(state: dict) -> dict:
    """
    Orchestrates Parallel Search -> RRF -> Re-ranking.
    """
    start = time.time()

    meta: Dict[str, Any] = {}
    answer, docs = qa.query_qdrant_rag(
        user_query=state["user_query"],
        chat_history=state["chat_history"] or [],
        refined_queries=state["refined_queries"],
        collection_name=state.get("collection_name"),
        llm_provider=state.get("llm_provider"),
        meta=meta,
        organization_id=state.get("organization_id"),
    )

    state["answer"] = answer
    state["retrieved_docs"] = docs

    state["timings"]["retrieve_and_gen_ms"] = (time.time() - start) * 1000
    if meta.get("llm_provider"):
        state["timings"]["llm_provider"] = meta["llm_provider"]
    return state


def final_answer_node(state: dict) -> dict:
    # Record total timing
    state["timings"]["total_ms"] = (
        state["timings"].get("refine_query_ms", 0)
        + state["timings"].get("retrieve_and_gen_ms", 0)
    )
    return state


# -------------------- BUILD GRAPH --------------------

def build_rag_graph():
    graph = StateGraph(dict) # Using dict as state container for flexibility

    graph.add_node("refine_query", refine_query_node)
    graph.add_node("retrieve_docs", retrieve_docs_node)
    graph.add_node("final_answer", final_answer_node)

    graph.set_entry_point("refine_query")
    graph.add_edge("refine_query", "retrieve_docs")
    graph.add_edge("retrieve_docs", "final_answer")
    graph.add_edge("final_answer", END)

    return graph.compile()


rag_graph = build_rag_graph()


# -------------------- EXECUTION WRAPPER --------------------

def run_rag_with_graph(
    user_query: str,
    chat_history: list,
    collection_name: str = None,
    llm_provider: Optional[str] = None,
    organization_id: Optional[str] = None,
):
    """
    Main entry point called by the chat pages.
    Returns (answer, retrieved_docs, timings, refined_queries).
    """
    # Initial state
    state = {
        "user_query": user_query,
        "refined_queries": [],
        "answer": None,
        "retrieved_docs": None,
        "chat_history": chat_history,
        "timings": {},
        "collection_name": collection_name,
        "llm_provider": llm_provider,
        "organization_id": str(organization_id) if organization_id else None,
    }

    result_state = rag_graph.invoke(state)

    return (
        result_state.get("answer"),
        result_state.get("retrieved_docs"),
        result_state.get("timings"),
        result_state.get("refined_queries") 
    )


# -------------------- STREAMING PATH (API) --------------------

@dataclass
class PreparedAnswer:
    """Everything needed to stream the final answer: refine + retrieve already ran."""
    user_query: str
    refined_queries: List[str]
    docs: List[Dict[str, Any]]
    prompt: Optional[str]                 # None when retrieval failed (see `message`)
    message: Optional[str] = None         # user-facing reason when there is nothing to generate from
    timings: Dict[str, Any] = field(default_factory=dict)


def prepare_answer(
    user_query: str,
    chat_history: list,
    collection_name: str = None,
    llm_provider: Optional[str] = None,
    organization_id: Optional[str] = None,
) -> PreparedAnswer:
    """Run query refinement and retrieval (the same steps as the graph), but not the final LLM call."""
    state = {"user_query": user_query, "chat_history": chat_history or [], "timings": {}, "llm_provider": llm_provider}
    refine_query_node(state)

    start = time.time()
    org = str(organization_id) if organization_id else None
    try:
        docs = qa.retrieve_context(user_query, state["refined_queries"], collection_name, org)
    except qa.RetrievalError as e:
        state["timings"]["retrieve_ms"] = (time.time() - start) * 1000
        return PreparedAnswer(user_query, state["refined_queries"], [], None, str(e), state["timings"])
    state["timings"]["retrieve_ms"] = (time.time() - start) * 1000
    prompt = qa.build_answer_prompt(user_query, chat_history or [], docs)
    return PreparedAnswer(user_query, state["refined_queries"], docs, prompt, None, state["timings"])
