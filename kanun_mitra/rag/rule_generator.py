"""Compliant rule-book generation: industry rules + retrieved laws -> rule book -> compliance audit."""
import logging
from typing import Dict, List, Optional, Tuple

from kanun_mitra import config
from kanun_mitra.core import resources
from kanun_mitra.llm import generate
from kanun_mitra.retrieval.search import perform_hybrid_search, rerank_documents


def generate_compliant_rules(
    rule_context_key: str,
    custom_rules: str,
    llm_provider: Optional[str] = None,
    meta: Optional[Dict] = None,
) -> Tuple[str, str, List[Dict]]:
    """
    1. Refines query using industry mandatory rules.
    2. Retrieves laws via Hybrid Search.
    3. Generates a structured Rule Book.
    4. Audits the Rule Book for compliance.

    `meta` (optional, out-param) receives {"llm_provider": <provider used>}.
    """
    dense_model = resources.get_dense_model()
    sparse_model = resources.get_sparse_model()
    client_qdrant = resources.get_qdrant_client()

    # Get Industry Specific Mandates from config (loaded from resources/rules/*.json)
    industry_info = config.INDUSTRY_MANDATORY_RULES.get(rule_context_key, {})
    mandatory_text = ", ".join(industry_info.get("mandates", []))
    acts_text = ", ".join(industry_info.get("acts", []))

    # 1. Refine the Query for Vector Search
    # Combines context, user desires and mandatory rules for high-intent retrieval.
    # User needs come before the (long) mandates so they survive the embedding model's
    # token limit (all-MiniLM-L6-v2 truncates at 256 word pieces).
    refined_search_query = (
        f"Laws and regulations for {rule_context_key} regarding: {acts_text}. "
        f"User needs: {custom_rules}. Specific requirements: {mandatory_text}"
    )
    
    # 2. Retrieval
    raw_docs = perform_hybrid_search(refined_search_query, client_qdrant, dense_model, sparse_model, collection_name=config.COLLECTION_NAME)
    final_docs = rerank_documents(refined_search_query, raw_docs, top_k=15)
    
    if not final_docs:
        return "Could not find relevant laws in the database.", "N/A", []

    legal_context_str = "\n".join([f"[Source: {d['legal_act_name']}]: {d['chunk']}" for d in final_docs])

    # 3. Rule Generation (Structured Rule Book)
    gen_prompt = f"""
    LEGAL CONTEXT (from database):
    {legal_context_str}

    ORGANIZATION TYPE: {rule_context_key}
    MANDATORY INDUSTRY RULES TO INCLUDE: {mandatory_text}
    USER CUSTOM DESIRES: {custom_rules}
    
    TASK: Generate a structured Rule Book following the Article/Chapter format.
    """

    try:
        rule_response = generate(
            gen_prompt,
            system_instruction=config.RULE_GENERATION_PROMPT,
            temperature=0.3,
            provider=llm_provider,
        )
        generated_rules = rule_response.text
        if meta is not None:
            meta["llm_provider"] = rule_response.provider
    except Exception:
        logging.exception("Rule-book generation failed")
        return "Error generating rules: the language model is unavailable. Please try again later.", "", final_docs

    # 4. Compliance Audit
    audit_prompt = f"LEGAL CONTEXT:\n{legal_context_str}\n\nDRAFTED RULE BOOK:\n{generated_rules}"

    try:
        compliance_report = generate(
            audit_prompt,
            system_instruction=config.COMPLIANCE_CHECK_PROMPT,
            temperature=0.1,
            provider=llm_provider,
        ).text
    except Exception:
        logging.exception("Compliance audit failed")
        compliance_report = "Audit failed: the language model is unavailable. Please try again later."

    return generated_rules, compliance_report, final_docs
