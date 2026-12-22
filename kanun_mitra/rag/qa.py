"""
Question answering over Qdrant: query refinement, parallel hybrid retrieval,
RRF fusion, re-ranking and final LLM generation.
"""
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from kanun_mitra import config
from kanun_mitra.core import resources
from kanun_mitra.llm import generate
from kanun_mitra.retrieval.search import (
    extract_page_number,
    perform_hybrid_search,
    rerank_documents,
    rrf_fusion,
)


def format_chat_history(chat_history: Optional[list], turns: Optional[int] = None, max_chars: Optional[int] = None) -> str:
    """Render the last `turns` messages as 'role: content' lines (each truncated), or '' if none."""
    turns = config.CHAT_HISTORY_TURNS if turns is None else turns
    max_chars = config.CHAT_HISTORY_CHARS if max_chars is None else max_chars
    if not chat_history or turns <= 0:
        return ""
    lines = []
    for msg in chat_history[-turns:]:
        content = " ".join(str(msg.get("content", "")).split())
        if len(content) > max_chars:
            content = content[:max_chars].rstrip() + " …"
        lines.append(f"{msg.get('role', 'user')}: {content}")
    return "\n".join(lines)


def generate_refined_query(
    user_query: str,
    llm_provider: Optional[str] = None,
    meta: Optional[Dict] = None,
    chat_history: Optional[list] = None,
) -> List[str]:
    """
    Generates multiple refined queries using the configured LLM provider.
    Returns a list including the original query and generated variations.

    Recent `chat_history` is included so follow-up questions ("what about overtime?")
    are rewritten into standalone search queries.
    `meta` (optional, out-param) receives {"llm_provider": <provider used>}.
    """
    history = format_chat_history(chat_history)
    history_block = f"\nConversation so far (use it to resolve references in the question):\n{history}\n" if history else ""
    prompt = f"{config.QUERY_GEN_PROMPT}{history_block}\nUser Question: {user_query}"

    try:
        # Provider call (Gemini has retry logic; auto mode may fall back to Ollama)
        response = generate(
            prompt,
            temperature=0.7,
            top_p=0.95,
            top_k=40,
            provider=llm_provider,
        )
        if meta is not None:
            meta["llm_provider"] = response.provider

        generated_text = response.text.strip()
        new_queries = [q.strip() for q in generated_text.split('\n') if q.strip()]
        
        all_queries = [user_query] + new_queries
        return list(dict.fromkeys(all_queries))

    except Exception as e:
        # If all providers fail, fall back to just the user query so the app doesn't crash
        logging.error(f"Error in generate_refined_query after retries: {e}")
        return [user_query]


def query_qdrant_rag(
    user_query: str,
    chat_history: list,
    refined_queries: List[str] = None,
    collection_name: str = None,
    llm_provider: Optional[str] = None,
    meta: Optional[Dict] = None,
    organization_id: Optional[str] = None,
):
    """
    Main Orchestrator:
    1. Extract Filters
    2. Parallel Search (Original + Refined Queries)
    3. RRF Fusion
    4. Re-ranking
    5. Final Generation

    `organization_id` scopes searches on the organization collection (required there).
    `meta` (optional, out-param) receives {"llm_provider": <provider used>}.
    """
    
    # Load Resources
    dense_model = resources.get_dense_model()
    sparse_model = resources.get_sparse_model()
    client_qdrant = resources.get_qdrant_client()

    if not dense_model or not sparse_model or not client_qdrant:
        return "System Error: Missing Models or Database Connection.", []

    # 1. Pre-Filtering
    page_filter = extract_page_number(user_query)
    
    search_queries = refined_queries if refined_queries else [user_query]
    
    # 2. Parallel Retrieval
    all_results = []
    with ThreadPoolExecutor(max_workers=3) as executor:
        future_to_query = {
            executor.submit(
                perform_hybrid_search, q, client_qdrant, dense_model, sparse_model, page_filter, collection_name,
                organization_id,
            ): q for q in search_queries
        }
        
        for future in as_completed(future_to_query):
            res = future.result()
            if res:
                all_results.append(res)

    if not all_results:
        return "No matching content found in documents.", []

    # 3. RRF Fusion
    fused_docs = rrf_fusion(all_results)

    # 4. Re-Ranking
    final_docs = rerank_documents(user_query, fused_docs, top_k=config.TOP_K_RERANK)

    if not final_docs:
        return "No relevant context found after re-ranking.", []

    # 5. Construct Context
    context_parts = []
    for d in final_docs:
        context_parts.append(f"[Source: {d['legal_act_name']}]: {d['chunk']}")
    
    full_context = "\n\n".join(context_parts)
    logging.debug(f"FULL_CONTEXT:\n{full_context}")

    # 6. Final Generation (Gemini retry logic; auto mode may fall back to Ollama)
    history = format_chat_history(chat_history)
    history_block = f"CONVERSATION HISTORY (for reference only; answer from CONTEXT):\n{history}\n\n" if history else ""
    final_prompt = f"{history_block}CONTEXT:\n{full_context}\n\nUSER QUESTION: {user_query}"

    try:
        response = generate(
            final_prompt,
            system_instruction=config.RAG_SYSTEM_PROMPT,
            temperature=config.GEN_CONFIG["temperature"],
            top_p=config.GEN_CONFIG["top_p"],
            top_k=config.GEN_CONFIG["top_k"],
            # max_output_tokens=config.GEN_CONFIG["max_output_tokens"],
            provider=llm_provider,
        )
        if meta is not None:
            meta["llm_provider"] = response.provider
        return response.text, final_docs

    except Exception as e:
        logging.error(f"LLM Generation Failed after retries: {e}")
        return "I encountered an error generating the answer due to high server load. Please try again in a moment.", final_docs
