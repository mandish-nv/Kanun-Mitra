"""
Retrieval primitives: page-filter extraction, hybrid (dense + sparse) Qdrant search,
Reciprocal Rank Fusion across queries, and cross-encoder re-ranking.
"""
import logging
import re
from typing import Dict, List, Optional

from qdrant_client import models

from kanun_mitra.config import settings
from kanun_mitra.core import resources


def extract_page_number(query: str) -> int | None:
    """Extracts a page number from the query if explicitly mentioned."""
    match = re.search(r"page\s+(\d+)", query, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def build_filter(page_filter: Optional[int] = None, organization_id: Optional[str] = None) -> Optional[models.Filter]:
    """Qdrant payload filter: tenant (organization_id) and/or explicit page number."""
    must = []
    if organization_id:
        must.append(models.FieldCondition(key="organization_id", match=models.MatchValue(value=str(organization_id))))
    if page_filter is not None:
        must.append(models.FieldCondition(key="page_number", match=models.MatchValue(value=page_filter)))
    return models.Filter(must=must) if must else None


def perform_hybrid_search(
    query: str, 
    client, 
    dense_model, 
    sparse_model, 
    page_filter: int = None,
    collection_name: str = None,
    organization_id: Optional[str] = None,
) -> List[Dict]:
    """
    Executes a single hybrid search (Dense + Sparse) for a given query.

    Searches on the organization collection are always scoped to `organization_id`
    (tenant isolation); without one they return nothing.
    """
    target_coll = collection_name or settings.COLLECTION_NAME
    if target_coll == settings.ORGANIZATION_COLLECTION_NAME and not organization_id:
        logging.error("Refusing to search the organization collection without an organization_id.")
        return []

    try:
        # 1. Dense Embedding
        dense_query = dense_model.embed_query(query)

        # 2. Sparse Embedding
        sparse_embedding_obj = list(sparse_model.embed([query]))[0]
        sparse_query = models.SparseVector(
            indices=sparse_embedding_obj.indices.tolist(),
            values=sparse_embedding_obj.values.tolist()
        )

        # 3. Construct Filter (tenant + optional page)
        qdrant_filter = build_filter(page_filter=page_filter, organization_id=organization_id)

        # 4. Prefetch objects
        prefetch = [
            models.Prefetch(
                query=dense_query,
                using=settings.DENSE_VECTOR_NAME,
                limit=20, 
                filter=qdrant_filter
            ),
            models.Prefetch(
                query=sparse_query,
                using=settings.SPARSE_VECTOR_NAME,
                limit=20,
                filter=qdrant_filter
            ),
        ]

        # 5. Execute Query
        results = client.query_points(
            collection_name=target_coll, 
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=20, 
            with_payload=True
        )

        # 6. Format Results
        docs = []
        for point in results.points:
            docs.append({
                "chunk": point.payload.get("chunk", ""),
                "legal_act_name":point.payload.get("legal_act_name","Nepal Act"),
                "page_number": point.payload.get("page_number", "?"),
                "source_file": point.payload.get("source_file"),
                "score": point.score, 
                "id": point.id
            })
        return docs

    except Exception as e:
        logging.error(f"Search failed for query '{query}': {e}")
        return []


def rrf_fusion(results_list: List[List[Dict]], k=60) -> List[Dict]:
    """
    Reciprocal Rank Fusion to merge results from multiple parallel queries.
    """
    fused_scores = {}
    doc_map = {}

    for results in results_list:
        for rank, doc in enumerate(results):
            doc_content = doc["chunk"]
            if doc_content not in doc_map:
                doc_map[doc_content] = doc
            
            if doc_content not in fused_scores:
                fused_scores[doc_content] = 0.0
            
            fused_scores[doc_content] += 1 / (k + rank + 1)

    sorted_docs = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    
    final_results = []
    for content, score in sorted_docs:
        d = doc_map[content]
        d["score"] = score 
        final_results.append(d)
        
    return final_results


def rerank_documents(query: str, docs: List[Dict], top_k: int) -> List[Dict]:
    """
    Re-ranks documents using a Cross-Encoder.
    """
    reranker = resources.get_rerank_model()
    if not reranker or not docs:
        return docs[:top_k]

    pairs = [[query, d["chunk"]] for d in docs]
    
    try:
        scores = reranker.predict(pairs)
        
        for i, score in enumerate(scores):
            docs[i]["score"] = float(score) 
            
        ranked_docs = sorted(docs, key=lambda x: x["score"], reverse=True)
        return ranked_docs[:top_k]
    except Exception as e:
        logging.error(f"Re-ranking failed: {e}")
        return docs[:top_k]
