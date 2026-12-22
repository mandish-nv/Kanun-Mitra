# FastAPI backend + lighter Streamlit UI: migration plan

Status: **phases 1–4 implemented** (FastAPI backend, JWT + refresh tokens, streamed answers, background ingestion, Streamlit as a thin API client). Phases 5–6 are still proposals. Sections below keep the original design; notes marked *Implemented* describe what was built.
Scope: move all heavy work out of the Streamlit process into a FastAPI service, keep Streamlit as a thin client, and remove the UI's main sources of slowness.

---

## 1. Why the UI feels slow today

| Cause | What happens | Cost |
|---|---|---|
| **Full-script reruns** | Every widget interaction reruns the whole page script top to bottom: sidebar, DB lookups, chat history, expanders. | Every click pays for the whole page. |
| **ML models live in the UI process** | The dense embedder, sparse BM25, cross-encoder and torch are loaded inside each Streamlit server process. The first request per process loads ~200 MB of models; module-level singletons aren't shared between processes and aren't thread-safe across sessions. | Cold-start seconds; memory × processes. |
| **Blocking LLM calls** | `run_rag_with_graph` blocks the script for 2 LLM calls (refine + answer); rule generation makes 2 more. A local Ollama model takes 15–50 s. | No streaming. While generating, the page can't respond to other clicks (each click queues a rerun). |
| **Blocking ingestion** | Parsing, embedding and upserting run inside the request. A large PDF holds the page for minutes, and closing the tab loses the progress UI. | Long frozen page. |
| **Re-rendering history** | Every rerun re-sends every chat message, plus sources/expanders for the latest answer. *(Partly fixed: only the last `CHAT_RENDER_LIMIT` messages render; older ones load on demand.)* | Grows with conversation length. |
| **Repeated DB queries** | Org lists and memberships are re-queried per rerun. *(Partly fixed: `queryable_orgs` is cached for 30 s.)* | Small per call, adds up. |

## 2. Target architecture

```mermaid
flowchart LR
    subgraph Client
        ST["Streamlit (thin UI)"]
        FUT["Future web/mobile client"]
    end
    subgraph API["FastAPI service (uvicorn, N workers)"]
        R["Routers: auth, chat, documents, rulebooks, admin"]
        SVC["kanun_mitra.services (existing)"]
        RAG["kanun_mitra.rag / retrieval / llm (existing)"]
        RES["Model + client singletons (lifespan)"]
    end
    subgraph Workers
        W["Ingestion worker (arq)"]
    end
    PG[("Postgres")]
    QD[("Qdrant")]
    RD[("Redis: job queue")]
    LLM["Gemini / Ollama"]

    ST -- "HTTPS + JWT" --> R
    FUT --> R
    R --> SVC --> PG
    R --> RAG --> QD
    RAG --> LLM
    R -- enqueue --> RD --> W
    W --> SVC
    W --> QD
```

- **FastAPI owns** models, the Qdrant client, the DB engine and LLM clients, all loaded once per worker in the app `lifespan`.
- **Streamlit becomes a client**: no torch, sentence-transformers or qdrant imports. It calls the API with `httpx` and streams answers.
- **Workers** run ingestion out of band, so uploads return immediately with a job id.

### What carries over unchanged
The service layer added in phase 2 was designed for this: `kanun_mitra/services/*` take a SQLAlchemy `Session` plus plain arguments, return dataclasses, and raise `ServiceError` subclasses. The RAG, retrieval and LLM modules have no Streamlit imports. The ingestion pipeline reports progress through a callback.

*Implemented:* `core/resources.py` is framework-agnostic (thread-safe lazy singletons, `warm_up()` at API startup). The Streamlit side (`app.py`, `pages/`, `kanun_mitra/ui`) talks to the API only, through `ui/api_client.py`; `tests/test_boundaries.py` enforces both directions.

## 3. API design

Base path `/api/v1`. Every endpoint except login and health requires `Authorization: Bearer <access token>`.

| Router | Method & path | Service function(s) | Notes |
|---|---|---|---|
| health | `GET /health`, `GET /ready` | – | `ready` checks Postgres, Qdrant and model load |
| auth | `POST /auth/token` | `users.authenticate` | OAuth2 password flow → access (15 min) + refresh (7 d) JWT |
| | `POST /auth/refresh`, `POST /auth/logout` | – | Refresh-token rotation; logout revokes the refresh token |
| | `GET /auth/me` | `users.get_user` + `authz.allowed_pages` | Drives client navigation |
| chat | `GET /chats?assistant=&org_id=` | `chat.list_sessions` | |
| | `POST /chats` `{assistant, organization_id, mode: latest\|new}` | `chat.get_or_create_latest_session` / `start_new_session` | Org scope checked in the service. *Implemented this way instead of a plain create* |
| | `GET /chats/{id}/messages?last=` | `chat.get_messages` | `last=N` + `total` (cursor pagination is still open) |
| | `POST /chats/{id}/messages` | `rag.graph.run_rag_with_graph` + `chat.add_message` | **SSE stream** of tokens, then a final event with sources/timings |
| documents | `POST /documents` (multipart) | `authz.can_ingest`, `documents.register_document` | Returns `202 {document_id, job_id}` |
| | `GET /documents?target=&org_id=` | `documents.list_documents` | Admins see owned orgs; developers see all |
| | `GET /documents/{id}` | `documents.get_document` | Poll status (*implemented*; SSE progress is phase 5) |
| | `DELETE /documents/{id}` | `ingestion.delete_document` | Developer only |
| rulebooks | `POST /rulebooks` | `rag.rule_generator` + `rulebooks.save_rule_book` | *Implemented* synchronously in the threadpool (long timeout on the UI client); a job queue is phase 5 |
| | `GET /rulebooks`, `GET /rulebooks/{id}` | `rulebooks.list_rule_books`, `get_rule_book` | |
| admin (developer) | `/admin/orgs`, `/admin/orgs/{id}/owners` | `organizations.*` | CRUD plus owner add/remove |
| | `/admin/users`, `/admin/users/{id}/role`, `/password`, `/active` | `users.*` | |
| | `GET /admin/memberships`, `PUT /admin/memberships/{user_id}` | `organizations.set_employee_org` | |
| | `GET /admin/audit?page=` | `audit.list_events` | |

**Error mapping:** `ValidationError` → 422, `PermissionDenied` → 403, `NotFound` → 404, `Conflict` → 409, using one exception handler.

**Dependencies:** `get_db()` yields a session per handler (`Depends(get_db, scope="function")`: committed before the response is sent). `current_user()` decodes the JWT and loads the user in its own short transaction, rejecting inactive users. `require_roles("developer")` is a router dependency.

### Auth details
- Passwords stay bcrypt-hashed (already in place).
- Access tokens are short-lived JWTs (HS256 with `JWT_SECRET`, or RS256 if several services verify them) carrying `sub`, `role` and `exp`.
- Refresh tokens are opaque random values, stored hashed in a new `refresh_tokens` table (user_id, hash, expires_at, revoked_at), and rotated on every use.
- Streamlit stores the tokens in `st.session_state` (server-side), never in browser storage.
- Login rate limiting: a per-IP and per-username counter (in Redis) backs off after 5 failures. Failures are already audited.

### Streaming answers
- `POST /chats/{id}/messages` returns `text/event-stream`: `event: token` (deltas), then `event: sources`, then `event: done` (timings, provider, message id).
- LLM layer: add `generate_stream()` to `llm/client.py`, using Gemini `generate_content_stream` and Ollama `chat(stream=True)`, with the same auto-fallback rule decided **before** the first token.
- Streamlit renders the stream with `st.write_stream(iterator_over_sse)`, so the first token appears in about a second instead of after the whole answer.

### Background ingestion
- **Phase A:** FastAPI `BackgroundTasks` (same process) is good enough for one instance. The `documents.status` column already tracks processing/ready/failed.
- **Phase B:** an **arq** worker on Redis (async, light) or Celery. The job runs `chunk_pdf` → batched embed → upsert → `mark_ready`. Retries use backoff; a job that hits its limit is marked failed with the error.
- Uploaded bytes go to temporary object storage (a local volume or S3) rather than through Redis.
- Progress is published to Redis pub/sub and relayed as SSE.

## 4. Streamlit rendering improvements

These help both today and after the split:

1. **`@st.fragment` for the chat area and the sidebar.** Sending a message or changing the provider reruns only that fragment, not the whole page.
2. **`st.write_stream`** for answers (after streaming exists).
3. **Paginated history.** Already limited to `CHAT_RENDER_LIMIT` with on-demand loading. After the API exists, use cursor pagination through the API.
4. **Lazy sources.** Render source chunks only when the user expands them (a toggle that fetches `GET /chats/{id}/messages/{mid}/sources`), instead of always sending every chunk.
5. **Cache read-mostly data.** `st.cache_data(ttl=…)` for org lists, the industry list and `/auth/me`. Clear it on dashboard changes (already done for orgs).
6. **No heavy imports in pages.** Once the API exists, pages import only `httpx` and the UI helpers. Today, `kanun_mitra.rag.graph` pulls in torch through `core.resources` on first import.
7. **Forms for multi-field inputs** (already used in the dashboard), so typing doesn't trigger reruns.
8. **Dashboard tables.** Server-side pagination for documents and audit; the audit log already pages by 50.

## 5. Phased rollout

| Phase | Deliverable | Exit criteria |
|---|---|---|
| 0 | Service layer, authz, Postgres, render limits, cached org lists | ✅ Done (`feature/postgres-multi-org`) |
| 1 | Decouple `core/resources.py` from Streamlit; fragments where they help | ✅ Done: no `streamlit` import outside `kanun_mitra/ui` (boundary test); fragments for upload status and dashboard tabs |
| 2 | `api/` package: FastAPI app, lifespan resources, auth (JWT + refresh), health, `/me`, read endpoints | ✅ Done: OpenAPI snapshot test; API tests with `TestClient` against the throwaway DB |
| 3 | Chat endpoints with SSE streaming; Streamlit chat pages switch to the API | ✅ Done. The UI calls the API **only** (no `API_BASE_URL` fallback flag, by decision); parity test between the blocking and streaming paths |
| 4 | Document upload with BackgroundTasks, status polling; rule-book and admin endpoints | ✅ Done: uploads return 202; the dashboard and rule generator use the API |
| 5 | arq + Redis worker; SSE progress; rate limiting; Docker Compose (api, worker, ui, postgres, qdrant, redis, ollama) | Multi-instance deploy works; load test of 20 concurrent chats |
| 6 | Separate UI requirements/image without ML dependencies (the code path is already API-only) | UI image under 300 MB; UI cold start under 2 s |

Each phase ships on its own and keeps the app working. (The per-page `API_BASE_URL` cutover flag was dropped: the UI moved to the API in one step, covered by the API-backed AppTest suite.)

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Model memory × uvicorn workers | Few workers per box (models are CPU-bound anyway); move embeddings into the worker tier; or use a hosted embedding API later |
| Long LLM calls tie up workers | *Implemented:* sync `def` endpoints run in FastAPI's threadpool; answers stream; no DB connection is held during model calls. Remaining: per-request LLM timeouts, a job queue for rule books |
| Tenant leaks through new endpoints | Every org-scoped endpoint resolves the org through `authz.can_query_org` / `can_ingest`; keep the search-level guard (no org id → no results); add API tests for cross-tenant access |
| Token theft | Short access-token lifetime, refresh rotation and revocation, HTTPS only, tokens never in browser storage |
| Two code paths during migration | The feature flag and parity tests (same inputs → same retrieval results) keep them in sync |
| Ollama latency | Stream tokens; tune `OLLAMA_NUM_CTX`; prefer a general instruction-tuned model for legal text |

## 7. Testing strategy
- **Unit:** the existing services and authz tests, unchanged.
- **API:** pytest + `httpx.AsyncClient(app=...)` + the throwaway Postgres fixture (`tests/conftest.py`) + in-memory Qdrant. Cover the auth flows, the role matrix per endpoint, and cross-tenant denial.
- **Contract:** snapshot the OpenAPI schema in CI to catch breaking changes.
- **E2E:** the existing `RUN_E2E=1` suite, pointed at the API instead of in-process calls.
- **Load:** locust scenarios for chat (streaming) and concurrent uploads.
