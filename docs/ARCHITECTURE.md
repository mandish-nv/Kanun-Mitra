# Kanun Mitra: Architecture

This document covers the code layout, how the modules depend on each other, the persistence model, and the main design decisions. For setup see the [README](../README.md). The FastAPI split is described in [FASTAPI_MIGRATION_PLAN.md](FASTAPI_MIGRATION_PLAN.md) (phases 1–4 are implemented).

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
    ROOT --> TESTS["tests/ (+ db/, api/)"]
    ROOT --> CFGFILES[".env.example · requirements.txt · pytest.ini"]

    PAGES --> P1["Legal_Assistant.py"]
    PAGES --> P2["Organization_Assistant.py"]
    PAGES --> P3["Document_Ingestion.py"]
    PAGES --> P4["Rule_Generator.py"]
    PAGES --> P5["Developer_Dashboard.py"]

    PKG --> API["api/<br/>app · deps · security · errors · schemas · chat_stream<br/>routers: health · auth · me · meta · chats · documents · rulebooks · admin"]
    PKG --> CONFIG["config/<br/>settings · prompts · industry_rules"]
    PKG --> CORE["core/<br/>resources"]
    PKG --> LLM["llm/<br/>client · gemini · ollama_provider · retry"]
    PKG --> RETR["retrieval/<br/>search"]
    PKG --> RAG["rag/<br/>graph · qa · rule_generator"]
    PKG --> ING["ingestion/<br/>pipeline"]
    PKG --> DB["db/<br/>base · models · engine"]
    PKG --> SVC["services/<br/>users · organizations · authz · guards · tokens · documents · chat · rulebooks · audit · errors"]
    PKG --> AUTH["auth/<br/>passwords"]
    PKG --> UI["ui/ (Streamlit side)<br/>api_client · auth · components · chat"]
    PKG --> CLI["cli.py"]

    DOCS --> D1["ARCHITECTURE.md"]
    DOCS --> D2["FASTAPI_MIGRATION_PLAN.md"]
```

## 2. Module dependency graph

Arrows point from importer to imported module. There are no cycles. Two boundaries are enforced by `tests/test_boundaries.py`:
- **The UI** (`app.py`, `pages/`, `kanun_mitra/ui`) imports only Streamlit, `httpx` and `kanun_mitra.config`; it reaches everything else over HTTP.
- **The backend** (everything else under `kanun_mitra/`) never imports Streamlit.

```mermaid
graph BT
    subgraph UI["Streamlit process"]
        app["app.py"]
        pages["pages/*"]
        uchat["ui.chat"]
        ucomp["ui.components"]
        uauth["ui.auth"]
        apic["ui.api_client (httpx)"]
    end
    app --> uauth
    pages --> ucomp
    pages --> uchat
    pages --> apic
    uchat --> ucomp
    uchat --> apic
    ucomp --> uauth --> apic

    subgraph APIP["API process"]
        routers["api.routers.*"]
        deps["api.deps / security"]
        cstream["api.chat_stream"]
    end
    apic -. "HTTP / SSE" .-> routers
    routers --> deps
    routers --> cstream
    routers --> services["services.*"]
    routers --> rules["rag.rule_generator"]
    routers --> ingestion["ingestion.pipeline"]
    cstream --> graph_["rag.graph"]
    cstream --> client["llm.client"]
    deps --> dbm["db.models / engine"]
    services --> dbm
    services --> passwords["auth.passwords"]
    graph_ --> qa["rag.qa"]
    qa --> search["retrieval.search"]
    qa --> client
    rules --> search
    rules --> client
    search --> resources["core.resources"]
    ingestion --> resources
    ingestion --> services
    client --> gemini["llm.gemini"]
    client --> ollama["llm.ollama_provider"]
    cli["cli"] --> services
    cli --> ingestion
```

## 3. Layers

| Layer | Modules | Responsibility |
|---|---|---|
| Presentation | `app.py`, `pages/*`, `kanun_mitra/ui` | Streamlit pages (thin client): login, page guard via `GET /me`, sidebar, streamed chat rendering, upload status polling |
| API | `kanun_mitra/api` | HTTP boundary: OAuth2/JWT auth, request validation (Pydantic), role gates, SSE streaming, background ingestion, error mapping |
| Application | `kanun_mitra/rag`, `kanun_mitra/ingestion` | LangGraph QA flow, rule-book generation and audit, PDF ingestion |
| Domain services | `kanun_mitra/services` | Users, organizations and memberships, **authorization**, document registry, chats, rule books, audit log. Framework-agnostic: `(Session, args) → dataclasses`, raising `ServiceError` subclasses |
| Retrieval / LLM | `kanun_mitra/retrieval`, `kanun_mitra/llm` | Hybrid search, tenant and page filters, RRF, re-ranking; Gemini/Ollama routing with circuit breaker |
| Infrastructure | `kanun_mitra/core/resources.py`, `kanun_mitra/db` | Thread-safe lazy Qdrant client and ML models (warmed at API startup); SQLAlchemy engine and `session_scope()` |
| Configuration | `kanun_mitra/config`, `.env`, `resources/rules`, `migrations/` | Env-driven settings, prompts, compliance rules, schema migrations |

## 4. Persistence

### 4.1 What lives where

| Store | Holds |
|---|---|
| **Postgres** | users (bcrypt hashes, roles), refresh tokens (SHA-256 hashes), organizations, memberships, document registry, chat sessions and messages, rule books, audit events |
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
    users ||--o{ refresh_tokens : "signed in with"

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
    refresh_tokens {
        uuid id PK
        uuid user_id FK
        string token_hash UK "sha256"
        uuid family_id "one per login"
        timestamptz expires_at
        timestamptz revoked_at
        uuid replaced_by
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

**Roles come from the database, never from a token or the UI session.** The API's `current_user` dependency decodes the JWT (signature, expiry, `type=access`) and then re-loads the user from Postgres on every request: an inactive or deleted account gets 401, and the role used for every check is the current one. In the UI, `init_page(title, page=__file__)` calls `GET /me?page=…` on every run, so a deactivated account is logged out and a changed role applies immediately; the API decides (and audits) whether the page may be opened, even on direct URL access. Admin-only provider overrides (`llm_provider`) are ignored by the API for other roles. `services/guards.py` (`effective_role`, `require_manager`) is used by authz and by every management service, chat sessions and rule books re-check organization access, and the chat re-checks `can_query_org` (uncached) before each question. The ingestion pipeline re-checks `can_ingest` when given an `actor`. `perform_hybrid_search` refuses to search the organization collection without an `organization_id`, as defense in depth.

## 5a. API authentication and tokens

```mermaid
sequenceDiagram
    participant UI as Streamlit (session_state)
    participant API as FastAPI
    participant PG as Postgres
    UI->>API: POST /auth/token (username, password)
    API->>PG: bcrypt verify, audit login, insert refresh_tokens(hash, family)
    API-->>UI: access JWT (15 min) + refresh token (7 d)
    UI->>API: GET /me (Bearer access)
    API->>PG: load user by id (active? current role)
    API-->>UI: user + allowed pages
    Note over UI,API: access token expires → 401
    UI->>API: POST /auth/refresh (refresh token)
    API->>PG: revoke old, insert new (same family)
    API-->>UI: new access + new refresh
    Note over API,PG: a rotated token presented again ⇒ whole family revoked (theft detection), audited
    UI->>API: POST /auth/logout (refresh token)
    API->>PG: revoke family, audit logout
```

- Access tokens are HS256 JWTs signed with `JWT_SECRET` (`sub`, `type`, `iat`, `exp`, `jti`); they carry no role.
- Refresh tokens are 48-byte random values stored only as SHA-256 hashes, rotated on every use, and revoked on logout, deactivation and password reset.
- The UI keeps tokens in `st.session_state` (server side), never in browser storage; `ui/api_client.py` refreshes once on a 401 and otherwise ends the session.

## 6. Key flows

### 6.1 Chat (Legal / Organization Assistant)
1. The page resolves the organization (`GET /me/orgs`): employees get their one org; admins choose among owned orgs; developers choose any. Then it calls `ui.chat.render_chat_page(...)`.
2. `render_chat_page` opens the chat with `POST /chats` (`mode=latest`, or `new` for "New chat", which reuses an empty newest chat) and caches only the last `CHAT_RENDER_LIMIT` messages (`GET /chats/{id}/messages?last=N`). "Show earlier messages" loads more on demand.
3. A question is `POST /chats/{id}/messages`. In one short transaction the API checks ownership and, for organization chats, `can_query_org` (uncached), reads the recent history and saves the user message. Then `api.chat_stream.answer_events` runs:
   - `rag.graph.prepare_answer` → **refine** (`qa.generate_refined_query`, with the last `CHAT_HISTORY_TURNS` messages so follow-ups resolve) and **retrieve** (`qa.retrieve_context`: page filter, tenant filter `organization_id`, parallel hybrid search, RRF, cross-encoder re-rank) → `qa.build_answer_prompt` (CONVERSATION HISTORY + CONTEXT + question).
   - `llm.client.generate_stream` streams the answer. Events: `meta` (refined queries), `token`…, `sources`, `done` (message id, timings, provider); `error` if the model fails mid-answer.
   - The assistant message is saved with its sources and meta when the stream ends, or with `interrupted: true` if the client disconnects.
4. The UI renders the tokens with `st.write_stream` as they arrive. `stream=false` returns the same result as one JSON object.

The blocking `rag.graph.run_rag_with_graph(...)` (LangGraph: refine_query → retrieve_docs → final_answer) shares `retrieve_context`/`build_answer_prompt` with the streaming path; a parity test keeps them identical.

### 6.2 Rule Generator
`rag.rule_generator.generate_compliant_rules(industry, custom, llm_provider, meta)`:
1. Search query built from acts, user needs and mandates.
2. Hybrid search on the legal collection, re-ranked to the top 15.
3. Rule-book draft.
4. Compliance audit.

Exposed as `POST /rulebooks` (admin/developer; runs in the API threadpool and can take minutes on a local model). The organization (if any) is checked before generation. Successful results are saved with `services.rulebooks.save_rule_book`; "My rule books" (`GET /rulebooks`, `GET /rulebooks/{id}`) reopens them.

### 6.3 Ingestion
Through the API (`POST /documents`, multipart):
1. `authz.can_ingest` for the target (legal, or organization + id).
2. Each file is read with a `MAX_UPLOAD_MB` limit (413), must start with `%PDF` (else `rejected`), and is registered with `pipeline.register_upload` (status `processing`; identical content → `duplicate`).
3. The response is **202** with per-file results; `pipeline.process_registered_document` then runs as a FastAPI background task. A process-wide lock runs one ingestion at a time.
4. The UI polls `GET /documents/{id}` from a `st.fragment(run_every=3)` only while uploads are processing, so the rest of the page stays responsive.

The synchronous library entry point used by the CLI and tests is `ingestion.pipeline.ingest_documents_to_qdrant(files, IngestTarget, actor=..., on_progress=...)`:
1. `authz.can_ingest`.
2. `ensure_collection` + `ensure_payload_indexes` (idempotent).
3. Per file:
   - SHA-256 → `documents.register_document` (status `processing`; a duplicate is skipped).
   - `chunk_pdf`, which maps each chunk to the page it starts on.
   - Batched `embed_documents` and sparse `embed(batch_size)`.
   - Batched upserts with `document_id` (+ `organization_id`).
   - `mark_ready` with page and chunk counts, or `mark_failed` with the error.
4. Returns an `IngestResult` per file. The module has no Streamlit imports.

Failure handling: if a file fails after some batches were written, its partial points are deleted before the row is marked `failed`. While a job waits for the ingestion lock and while it runs, a keepalive thread heartbeats its row every `INGEST_KEEPALIVE_SECONDS`, and each batch also checks that the row is still `processing` (a deleted document aborts). A row with no heartbeat for `INGEST_STALE_MINUTES` therefore belongs to a dead process: the next upload, or the next API start, marks it `failed` **and deletes its partial vectors**, so it neither blocks a re-upload nor leaves half a document searchable. Status changes are atomic and only allowed from `processing`. If a multi-file upload request fails before its jobs are scheduled, the files it already registered are marked `failed` immediately.

`delete_document(document_id)` (active developers only) removes the document's points by a `document_id` filter, marks the row `deleted` (audited), then deletes again: an ingestion still running for that document aborts at its next heartbeat and can't resurrect it.

### 6.4 LLM provider routing
`llm.client.generate(prompt, ..., provider=None)` returns an `LLMResponse(text, provider)`.

| Mode | Behaviour |
|---|---|
| `gemini` | Gemini only. Retries 429/RESOURCE_EXHAUSTED with exponential backoff (for streams: until the first chunk arrives). |
| `ollama` | Local Ollama only (`OLLAMA_MODEL`, `num_ctx = OLLAMA_NUM_CTX`). |
| `auto` | Uses Gemini if it's available. Falls back to Ollama when the key is missing, the client fails, a call still fails after retries, or the response is empty. |

**Streaming:** `llm.client.generate_stream(...)` returns `LLMStream(provider, chunks)`. Gemini uses `generate_content_stream`, Ollama `chat(stream=True)`. The first chunk is pulled before returning, so the `auto` fallback (and an empty-response fallback) is decided before any token reaches the client; an error after the first token propagates to the caller.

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
- No login rate limiting yet (failures are audited). Planned with the Redis phase of the FastAPI plan.
- Background ingestion runs inside the API process (`BackgroundTasks`): run one API worker. A restart mid-ingestion loses the job; its row expires `INGEST_STALE_MINUTES` later (vectors removed) and the file can be uploaded again. A Redis-backed worker is the next phase.
- Uploads are held in memory until processed (bounded by `MAX_UPLOAD_MB` per file, checked after the multipart body is received; put a request-size limit on the reverse proxy in production).
- Access tokens are stateless: after logout or a password reset, an already-issued access token keeps working until it expires (`JWT_ACCESS_MINUTES`, default 15). Deactivation and role changes apply immediately, because every request re-loads the user. Expired refresh-token rows are not pruned yet.

## 9. Conventions
- `app.py` and `pages/` stay at the repo root, because Streamlit discovers pages relative to the entrypoint. Business logic lives in `kanun_mitra/`.
- Every page calls `init_page("Title", page=__file__)`. New pages must be added to `services.authz.PAGE_ACCESS`.
- Pages talk to the backend only through `kanun_mitra.ui.api_client`; new backend features get an endpoint first.
- Write business rules as services taking a `Session`, with no Streamlit or FastAPI. Routers stay thin: validate, authorize, call services, map errors. Open transactions with `with session_scope() as s:` (or the `get_db` dependency).
- Anything that must survive a failed request (audit of failed logins, token-reuse revocation) commits in its own `session_scope()` before the error response is raised.
- Inject sessions with `Depends(get_db, scope="function")` only (it commits before the response is sent); `current_user` uses its own short transaction. Never hold a session across a streamed body, a background task or a model call: open a short `session_scope()` where needed.
- API changes update `tests/api/openapi_snapshot.json` deliberately (`UPDATE_OPENAPI_SNAPSHOT=1`).
- Schema changes require an Alembic migration (`alembic revision --autogenerate -m "..."`), reviewed before commit.
- Paths are resolved from `config.settings.PROJECT_ROOT`, never from the current working directory.
- Configuration comes from environment variables, with defaults in `config/settings.py`. Secrets live only in `.env`, which is gitignored.
