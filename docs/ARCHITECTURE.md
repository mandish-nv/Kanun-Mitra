# Kanun Mitra: Architecture

This document covers the code layout, how the modules depend on each other, the persistence model, and the main design decisions. For setup see the [README](../README.md). For the planned FastAPI split see [FASTAPI_MIGRATION_PLAN.md](FASTAPI_MIGRATION_PLAN.md).

## 1. Folder structure graph

```mermaid
graph TD
    ROOT["Kanun-Mitra/"]
    ROOT --> APP["app.py<br/>entrypoint: login"]
    ROOT --> PAGES["pages/"]
    ROOT --> PKG["kanun_mitra/"]
    ROOT --> MIG["migrations/ + alembic.ini"]
    ROOT --> RESOURCES["resources/rules/"]
    ROOT --> ASSETS["assets/images/"]
    ROOT --> DOCS["docs/"]
    ROOT --> TESTS["tests/ (+ tests/db/)"]
    ROOT --> CFGFILES[".env.example · requirements.txt · pytest.ini"]

    PAGES --> P1["Legal_Assistant.py"]
    PAGES --> P2["Organization_Assistant.py"]
    PAGES --> P3["Document_Ingestion.py"]
    PAGES --> P4["Rule_Generator.py"]
    PAGES --> P5["Developer_Dashboard.py"]

    PKG --> CONFIG["config/<br/>settings · prompts · industry_rules"]
    PKG --> CORE["core/<br/>resources"]
    PKG --> LLM["llm/<br/>client · gemini · ollama_provider · retry"]
    PKG --> RETR["retrieval/<br/>search"]
    PKG --> RAG["rag/<br/>graph · qa · rule_generator"]
    PKG --> ING["ingestion/<br/>pipeline"]
    PKG --> DB["db/<br/>base · models · engine"]
    PKG --> SVC["services/<br/>users · organizations · authz · documents · chat · rulebooks · audit · errors"]
    PKG --> AUTH["auth/<br/>passwords · authentication"]
    PKG --> UI["ui/<br/>components · chat"]
    PKG --> CLI["cli.py"]

    DOCS --> D1["ARCHITECTURE.md"]
    DOCS --> D2["FASTAPI_MIGRATION_PLAN.md"]
```

## 2. Module dependency graph

Arrows point from importer to imported module. There are no cycles. `config.settings`, `config.prompts`, `llm.retry` and `db.base` are leaves. **`services/` and everything below it never import Streamlit**; only `ui/`, `auth/authentication.py`, `core/resources.py` and the pages do.

```mermaid
graph BT
    settings["config.settings"]
    prompts["config.prompts"]
    irules["config.industry_rules"] --> settings
    resources["core.resources"] --> settings
    dbm["db.models / engine"] --> settings
    services["services.*"] --> dbm
    passwords["auth.passwords"]
    services --> passwords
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
    ingestion --> services
    authn["auth.authentication"] --> services
    components["ui.components"] --> authn
    components --> services
    chat["ui.chat"] --> graph_
    chat --> components
    chat --> services
    cli["cli"] --> services
    cli --> ingestion
    app["app.py"] --> authn
    pages["pages/*"] --> components
    pages --> chat
    pages --> rules
    pages --> ingestion
    pages --> services
```

## 3. Layers

| Layer | Modules | Responsibility |
|---|---|---|
| Presentation | `app.py`, `pages/*`, `kanun_mitra/ui` | Streamlit pages, login and role guard, sidebar, persistent chat rendering |
| Application | `kanun_mitra/rag`, `kanun_mitra/ingestion` | LangGraph QA flow, rule-book generation and audit, PDF ingestion |
| Domain services | `kanun_mitra/services` | Users, organizations and memberships, **authorization**, document registry, chats, rule books, audit log. Framework-agnostic: `(Session, args) → dataclasses`, raising `ServiceError` subclasses |
| Retrieval / LLM | `kanun_mitra/retrieval`, `kanun_mitra/llm` | Hybrid search, tenant and page filters, RRF, re-ranking; Gemini/Ollama routing with circuit breaker |
| Infrastructure | `kanun_mitra/core/resources.py`, `kanun_mitra/db` | Cached Qdrant client and ML models; SQLAlchemy engine and `session_scope()` |
| Configuration | `kanun_mitra/config`, `.env`, `resources/rules`, `migrations/` | Env-driven settings, prompts, compliance rules, schema migrations |

## 4. Persistence

### 4.1 What lives where

| Store | Holds |
|---|---|
| **Postgres** | users (bcrypt hashes, roles), organizations, memberships, document registry, chat sessions and messages, rule books, audit events |
| **Qdrant** | chunk text + dense/sparse vectors, with payload `organization_id` (tenant), `document_id`, page and ids |
| **Git** (`resources/rules`) | static industry compliance rules |
| **`.env`** | secrets and environment-specific settings |

### 4.2 ER diagram

```mermaid
erDiagram
    users ||--o{ organization_members : "has"
    organizations ||--o{ organization_members : "has"
    users ||--o{ documents : "uploaded_by"
    organizations ||--o{ documents : "scopes"
    users ||--o{ chat_sessions : "owns"
    organizations ||--o{ chat_sessions : "scopes"
    chat_sessions ||--o{ chat_messages : "contains"
    users ||--o{ rule_books : "generated"
    organizations ||--o{ rule_books : "filed under"
    users ||--o{ audit_events : "actor"

    users {
        uuid id PK
        string username "unique lower()"
        string password_hash "bcrypt"
        enum role "user|employee|admin|developer"
        bool is_active
        timestamptz last_login_at
    }
    organizations {
        uuid id PK
        string name UK
        string slug UK
        bool is_active
    }
    organization_members {
        uuid organization_id PK
        uuid user_id PK
        enum member_role "owner|employee"
    }
    documents {
        uuid id PK
        string filename
        string content_sha256
        enum target "legal|organization"
        uuid organization_id FK
        string collection_name
        enum status "processing|ready|failed|deleted"
        int page_count
        int chunk_count
    }
    chat_sessions {
        uuid id PK
        uuid user_id FK
        enum assistant "legal|organization"
        uuid organization_id FK
        string title
    }
    chat_messages {
        bigint id PK
        uuid session_id FK
        string role "user|assistant"
        text content
        jsonb sources
        jsonb meta
    }
    rule_books {
        uuid id PK
        uuid user_id FK
        uuid organization_id FK
        string industry
        text rules_md
        text audit_md
    }
    audit_events {
        bigint id PK
        uuid actor_id FK
        string action
        string target_type
        string target_id
        jsonb details
    }
```

Key constraints:
- `uq_organization_members_one_org_per_employee`: a partial unique index on `user_id WHERE member_role='employee'`, so an employee has exactly one organization.
- `uq_documents_active_content`: a unique index on `(content_sha256, target, organization_id) NULLS NOT DISTINCT WHERE status IN ('processing','ready')`, so duplicate uploads are rejected while failed or deleted files can be retried.
- `ck_documents_org_matches_target`: an organization target requires an organization; a legal target must have none.
- The service layer enforces role ↔ membership consistency: only admins own, only employees are employees, and changing a role drops memberships that no longer fit.

Schema changes go through Alembic (`migrations/`). `python -m kanun_mitra.cli init-db` runs `alembic upgrade head`.

## 5. Authorization (`services/authz.py`)

| Rule | user | employee | admin | developer |
|---|---|---|---|---|
| Pages (`PAGE_ACCESS`) | Legal | Legal, Org | Legal, Org, Ingestion, Rules | all + Dashboard |
| Query organizations (`queryable_orgs`) | – | its one org | owned orgs | all active orgs |
| Ingest (`ingest_targets` / `can_ingest`) | – | – | owned orgs only | legal + all active orgs |
| Manage users/orgs, delete documents (`require_manager`) | – | – | – | ✅ (active) |

**Roles come from the database, not the session.** `init_page(title, page=__file__)` re-loads the user on every run: a deactivated or deleted account is logged out, and a changed role is applied before the page check, so unauthorized roles are stopped even on direct URL access. `services/guards.py` (`effective_role`, `require_manager`) is used by authz and by every management service, chat sessions and rule books re-check organization access, and the chat re-checks `can_query_org` (uncached) before each question. The ingestion pipeline re-checks `can_ingest` when given an `actor`. `perform_hybrid_search` refuses to search the organization collection without an `organization_id`, as defense in depth.

## 6. Key flows

### 6.1 Chat (Legal / Organization Assistant)
1. The page resolves the organization: employees get their one org; admins choose among owned orgs; developers choose any. Then it calls `ui.chat.render_chat_page(...)`.
2. `render_chat_page` opens the user's latest chat session for (assistant, org) from Postgres and caches only the last `CHAT_RENDER_LIMIT` messages in `st.session_state`. "Show earlier messages" loads the rest on demand, and "New chat" starts a new session.
3. On a question, `rag.graph.run_rag_with_graph(query, history, collection_name, llm_provider, organization_id)` runs:
   - **refine_query** → `qa.generate_refined_query`. The original query plus up to 3 variants; the last `CHAT_HISTORY_TURNS` messages are included so follow-up questions resolve.
   - **retrieve_docs** → `qa.query_qdrant_rag`:
     1. Page filter from the question text.
     2. Tenant filter `organization_id`.
     3. Parallel `perform_hybrid_search` per query (dense + sparse prefetch, server-side RRF).
     4. `rrf_fusion` across queries.
     5. Cross-encoder `rerank_documents` (top 10).
     6. `llm.generate` with `CONVERSATION HISTORY` + `CONTEXT`.
   - **final_answer** records `total_ms`.
4. Both messages are saved, the assistant one with its sources and meta (timings, refined queries, provider).

### 6.2 Rule Generator
`rag.rule_generator.generate_compliant_rules(industry, custom, llm_provider, meta)`:
1. Search query built from acts, user needs and mandates.
2. Hybrid search on the legal collection, re-ranked to the top 15.
3. Rule-book draft.
4. Compliance audit.

Successful results are saved with `services.rulebooks.save_rule_book`, optionally filed under an organization. "My rule books" reopens them.

### 6.3 Ingestion
`ingestion.pipeline.ingest_documents_to_qdrant(files, IngestTarget, actor=..., on_progress=...)`:
1. `authz.can_ingest`.
2. `ensure_collection` + `ensure_payload_indexes` (idempotent).
3. Per file:
   - SHA-256 → `documents.register_document` (status `processing`; a duplicate is skipped).
   - `chunk_pdf`, which maps each chunk to the page it starts on.
   - Batched `embed_documents` and sparse `embed(batch_size)`.
   - Batched upserts with `document_id` (+ `organization_id`).
   - `mark_ready` with page and chunk counts, or `mark_failed` with the error.
4. Returns an `IngestResult` per file. The module has no Streamlit imports.

Failure handling: if a file fails after some batches were written, its partial points are deleted before the row is marked `failed`. Each batch sends a heartbeat; a row with no progress for `INGEST_STALE_MINUTES` (a crashed process) is expired to `failed` on the next upload so it never blocks a re-upload. Status changes are atomic and only allowed from `processing`.

`delete_document(document_id)` (active developers only) removes the document's points by a `document_id` filter, marks the row `deleted` (audited), then deletes again: an ingestion still running for that document aborts at its next heartbeat and can't resurrect it.

### 6.4 LLM provider routing
`llm.client.generate(prompt, ..., provider=None)` returns an `LLMResponse(text, provider)`.

| Mode | Behaviour |
|---|---|
| `gemini` | Gemini only. Retries 429/RESOURCE_EXHAUSTED with exponential backoff. |
| `ollama` | Local Ollama only (`OLLAMA_MODEL`, `num_ctx = OLLAMA_NUM_CTX`). |
| `auto` | Uses Gemini if it's available. Falls back to Ollama when the key is missing, the client fails, a call still fails after retries, or the response is empty. |

**Circuit breaker:** a 401/403 disables Gemini for `GEMINI_COOLDOWN_SECONDS`, and an exhausted 429 for `GEMINI_RATE_LIMIT_COOLDOWN_SECONDS`. Request-specific errors such as 400 never trip it. The cooldown is honoured only when Ollama is configured: then `auto` goes straight to Ollama; without a fallback, Gemini keeps being tried.

## 7. Qdrant data model

| Collection | Written by | Read by | Tenant filter |
|---|---|---|---|
| `COLLECTION_NAME` (legal) | developer ingestion | Legal Assistant, Rule Generator | – |
| `ORGANIZATION_COLLECTION_NAME` | admin (owned orgs) / developer ingestion | Organization Assistant | **required** `organization_id` |

| Payload field | Type | Index | Notes |
|---|---|---|---|
| `chunk` | str | – | Chunk text |
| `page_number` | int | integer | 1-based page the chunk starts on; 0 if unknown |
| `source_file` | str | – | Original filename |
| `legal_act_name` | str | – | First `#` header above the chunk |
| `document_id` | str (uuid) | keyword | Links to `documents.id`; used for deletion |
| `organization_id` | str (uuid) | keyword, `is_tenant=True` | Organization collection only |
| `global_chunk_id` / `file_chunk_id` | int | integer | Per-document index / continuous sequence |

Chunks ingested before multi-tenancy are tagged with `python -m kanun_mitra.cli migrate-qdrant-org --org <slug>`.

## 8. Known limitations / backlog
- A chunk that crosses a page boundary is stored under its starting page only, so "page N" questions can miss it. Adding `page_end` and a range filter would fix this.
- Embedded Qdrant (`QDRANT_PATH`) locks its folder to one process and ignores payload indexes; use it for development only.
- `core/resources.py` still uses Streamlit caching. Removing that is phase 1 of the FastAPI plan.
- No login rate limiting yet (failures are audited). Planned with the API (Redis).

## 9. Conventions
- `app.py` and `pages/` stay at the repo root, because Streamlit discovers pages relative to the entrypoint. Business logic lives in `kanun_mitra/`.
- Every page calls `init_page("Title", page=__file__)`. New pages must be added to `services.authz.PAGE_ACCESS`.
- Write business rules as services taking a `Session`, with no Streamlit, so the future API reuses them. Open transactions with `with session_scope() as s:`.
- Schema changes require an Alembic migration (`alembic revision --autogenerate -m "..."`), reviewed before commit.
- Paths are resolved from `config.settings.PROJECT_ROOT`, never from the current working directory.
- Configuration comes from environment variables, with defaults in `config/settings.py`. Secrets live only in `.env`, which is gitignored.
