# Kanun Mitra: Architecture

This document describes the code layout, how the modules depend on each other, and the main design decisions. For setup instructions see the [README](../README.md).

## 1. Folder structure graph

```mermaid
graph TD
    ROOT["Kanun-Mitra/"]
    ROOT --> APP["app.py<br/>entrypoint: login"]
    ROOT --> PAGES["pages/"]
    ROOT --> PKG["kanun_mitra/"]
    ROOT --> RESOURCES["resources/"]
    ROOT --> ASSETS["assets/images/"]
    ROOT --> DOCS["docs/"]
    ROOT --> TESTS["tests/"]
    ROOT --> CFGFILES[".env.example · requirements.txt · pytest.ini"]

    PAGES --> P1["Legal_Assistant.py"]
    PAGES --> P2["Organization_Assistant.py"]
    PAGES --> P3["Document_Ingestion.py"]
    PAGES --> P4["Rule_Generator.py"]

    PKG --> CONFIG["config/<br/>settings · prompts · industry_rules"]
    PKG --> CORE["core/<br/>resources"]
    PKG --> LLM["llm/<br/>client · gemini · ollama_provider · retry"]
    PKG --> RETR["retrieval/<br/>search"]
    PKG --> RAG["rag/<br/>graph · qa · rule_generator"]
    PKG --> ING["ingestion/<br/>pipeline"]
    PKG --> AUTH["auth/<br/>authentication"]
    PKG --> UI["ui/<br/>components · chat"]

    RESOURCES --> USERS["users.json"]
    RESOURCES --> RULES["rules/<br/>organization_mandatory_rules.json<br/>mandatory_rules.json"]
```

## 2. Module dependency graph

Arrows point from importer to imported module. There are no cycles. `config.settings`, `config.prompts` and `llm.retry` are leaves, and the UI layer sits on top.

```mermaid
graph BT
    settings["config.settings"]
    prompts["config.prompts"]
    irules["config.industry_rules"] --> settings
    resources["core.resources"] --> settings
    retry["llm.retry"]
    gemini["llm.gemini"] --> settings
    gemini --> retry
    ollama["llm.ollama_provider"] --> settings
    client["llm.client"] --> gemini
    client --> ollama
    search["retrieval.search"] --> resources
    search --> settings
    qa["rag.qa"] --> search
    qa --> client
    qa --> prompts
    qa --> resources
    rules["rag.rule_generator"] --> search
    rules --> client
    rules --> irules
    rules --> resources
    graph_["rag.graph"] --> qa
    ingestion["ingestion.pipeline"] --> resources
    ingestion --> settings
    auth["auth.authentication"] --> settings
    components["ui.components"] --> auth
    chat["ui.chat"] --> graph_
    chat --> components
    app["app.py"] --> auth
    pages["pages/*"] --> components
    pages --> chat
    pages --> rules
    pages --> ingestion
```

## 3. Layers

| Layer | Modules | Responsibility |
|---|---|---|
| Presentation | `app.py`, `pages/*`, `kanun_mitra/ui` | Streamlit pages, auth guard, role-based sidebar, chat rendering |
| Application | `kanun_mitra/rag` | LangGraph QA flow, rule-book generation and audit |
| Domain services | `kanun_mitra/retrieval`, `kanun_mitra/ingestion`, `kanun_mitra/llm` | Hybrid search, fusion and re-ranking; PDF→Qdrant; LLM provider routing |
| Infrastructure | `kanun_mitra/core/resources.py` | Cached Qdrant client and ML models |
| Configuration | `kanun_mitra/config`, `.env`, `resources/` | Env-driven settings, prompts, compliance rules, users |

`from kanun_mitra import config` re-exports everything from `settings`, `prompts` and `industry_rules`, so `config.COLLECTION_NAME`, `config.RAG_SYSTEM_PROMPT` and `config.INDUSTRY_MANDATORY_RULES` all work.

## 4. Key flows

### 4.1 Chat (Legal / Organization Assistant)
1. A page calls `ui.chat.render_chat_page(...)` with its collection and session key (`messages` or `organization_messages`).
2. `rag.graph.run_rag_with_graph(query, history, collection_name, llm_provider)` runs the LangGraph:
   - **refine_query** → `rag.qa.generate_refined_query` returns the original query plus up to 3 LLM-generated variants.
   - **retrieve_docs** → `rag.qa.query_qdrant_rag`:
     1. `extract_page_number` adds a `page_number` payload filter when the question names a page.
     2. One `perform_hybrid_search` per query, run in parallel (ThreadPoolExecutor). Each search uses dense and sparse prefetch (limit 20) fused server-side with RRF.
     3. `rrf_fusion` merges the result lists and removes duplicate chunks.
     4. `rerank_documents` scores with the cross-encoder and keeps the top `TOP_K_RERANK` (10).
     5. `llm.generate` produces the answer from `RAG_SYSTEM_PROMPT` and the context.
   - **final_answer** records `total_ms`.
3. The page shows the answer, the refined queries, the timings (including `llm_provider`) and the source chunks.

### 4.2 Rule Generator
`rag.rule_generator.generate_compliant_rules(industry, custom, llm_provider)`:
1. Builds a search query from the industry's acts, the user's needs and the mandates (`resources/rules/organization_mandatory_rules.json`).
2. Runs a hybrid search on the legal collection and re-ranks to the top 15.
3. LLM call 1 drafts the rule book (`RULE_GENERATION_PROMPT`).
4. LLM call 2 runs the compliance audit (`COMPLIANCE_CHECK_PROMPT`).

### 4.3 Ingestion
`ingestion.pipeline.ingest_documents_to_qdrant(files, user_role)`:
- `admin` uploads go to `ORGANIZATION_COLLECTION_NAME`; every other role goes to `COLLECTION_NAME`.
- If the collection doesn't exist, it is created with named vectors `dense_vector` (384, cosine) and `sparse_vector`, plus integer payload indexes.
- The next `file_chunk_id` / `global_chunk_id` come from the point with the highest `file_chunk_id` (ordered scroll).
- Each PDF is converted to Markdown page by page. The pipeline records where each page starts, so every chunk is mapped back to the 1-based page it **starts** on. Chunks are located with a multi-line, whitespace-tolerant match, so repeated boilerplate doesn't confuse the mapping. A chunk that crosses a page boundary is stored under its starting page only.

### 4.4 LLM provider routing
`llm.client.generate(prompt, ..., provider=None)` returns an `LLMResponse(text, provider)`.

| Mode | Behaviour |
|---|---|
| `gemini` | Gemini only. Retries 429/RESOURCE_EXHAUSTED with exponential backoff. |
| `ollama` | Local Ollama only (`OLLAMA_MODEL`, `num_ctx = OLLAMA_NUM_CTX`). |
| `auto` | Uses Gemini if the key is set and the client initialises. Falls back to Ollama if the key is missing or a call still fails after retries. If neither provider is available, raises `LLMUnavailableError`. |

Precedence: the per-call `provider` argument (from the admin/developer sidebar selector) wins, then `LLM_PROVIDER` from `.env`.

## 5. Qdrant data model

| Collection | Written by | Read by |
|---|---|---|
| `COLLECTION_NAME` (legal) | ingestion by non-admin roles | Legal Assistant, Rule Generator |
| `ORGANIZATION_COLLECTION_NAME` | ingestion by `admin` | Organization Assistant |

Point payload:

| Field | Type | Notes |
|---|---|---|
| `chunk` | str | Chunk text (used for display, re-ranking and context) |
| `page_number` | int (indexed) | 1-based source page; 0 if it couldn't be located |
| `source_file` | str | Original uploaded filename |
| `legal_act_name` | str | First `#` header above the chunk, else `General Document` |
| `global_chunk_id` | int (indexed) | Per-document index |
| `file_chunk_id` | int (indexed) | Continuous chunk sequence across the collection |

## 6. Known limitations / backlog
- Pages check only that someone is logged in, not their role: `ROLE_PAGES` hides sidebar links, but a direct URL still opens the page.
- Demo users have plain-text passwords, and default users are created if `resources/users.json` is missing.
- `chat_history` is passed into the pipeline but not used in prompts.
- `developer` uploads go to the legal collection (only `admin` goes to the organization collection).
- Ingestion upserts one point per chunk; batching would be much faster.
- Logout clears `messages` but not `organization_messages` / `generated_rules`.

## 7. Conventions
- `app.py` and `pages/` stay at the repo root because Streamlit discovers pages relative to the entrypoint. Business logic lives in `kanun_mitra/`.
- Paths are resolved from `config.settings.PROJECT_ROOT`, never from the current working directory.
- Heavy resources load lazily and are cached (`st.cache_resource` for the Qdrant client, module-level singletons for the models).
- Configuration comes from environment variables, with defaults in `config/settings.py`. Secrets live only in `.env`, which is gitignored.
