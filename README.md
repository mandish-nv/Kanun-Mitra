# ⚖️ Kanun Mitra

Kanun Mitra is an AI-driven legal assistant that helps users understand Nepal's laws, gives clear, cited answers, and helps organizations stay legally compliant. It turns Nepal's complex legal system into a conversational experience, and it can draft compliant organizational rule books.

Under the hood it is a **hybrid Retrieval-Augmented Generation (RAG)** system: PDFs are converted to Markdown, chunked, embedded with **dense + sparse** vectors in **Qdrant**, and retrieved with multi-query search, **Reciprocal Rank Fusion** and **cross-encoder re-ranking**. A **LangGraph** pipeline orchestrates the steps. A **FastAPI** backend owns the models, Qdrant and Postgres and streams answers; the **Streamlit** UI is a thin client of that API. Answers come from **Google Gemini**, with automatic fallback to a local **Ollama** model. **Postgres** stores users, organizations, the document registry, chat history, rule books and an audit log. Organization documents are isolated per tenant.

---

## Features

| Feature | Description |
|---|---|
| 📜 **Legal Assistant** | Chat over ingested Nepali laws, with source chunks, page numbers and search transparency. Answers stream in token by token. |
| 🏢 **Organization Assistant** | Chat over **one organization's** documents. Employees see their organization; admins pick among organizations they own; developers can pick any. |
| 📄 **Document Ingestion** | Developers upload to the legal knowledge base or any organization; admins upload only to organizations they own. Uploads return immediately and are processed in the background (status updates live); batched embedding; duplicates skipped by content hash. |
| 💾 **Persistent chats** | Conversations are saved per user, assistant and organization. Recent turns feed follow-up questions; only the latest 20 messages render, with older ones on demand. |
| ⚙️ **Rule Generator** | Builds a structured rule book for an industry from retrieved laws, industry mandates and custom requirements, then runs an automated compliance audit. Results are saved to your history. |
| 🛠️ **Developer Dashboard** | Manage organizations and owners, users and roles, employee memberships, ingested documents, and the audit log. |
| 🔐 **Role-based access** | Enforced on every page, including direct URL access, and re-checked against the database on every interaction (deactivation or role changes apply immediately). Passwords are bcrypt-hashed; logins and changes are audited. |
| 🔁 **LLM fallback** | `auto` mode uses Gemini and falls back to local Ollama when the key is missing or calls fail. After an auth error or exhausted rate limit, Gemini is skipped for a cooldown period while Ollama handles requests. Admins and developers can switch provider from the sidebar. |
| 🌐 **REST API** | FastAPI under `/api/v1` with OAuth2 password login, short-lived JWT access tokens and rotating refresh tokens; interactive docs at `/docs`. |
| 🎯 **Page filtering** | Queries such as "what does page 10 say" are restricted to chunks that start on that page, using a Qdrant payload filter. |

## Technology stack

| Layer | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io) (multipage app, API client via `httpx`) |
| API | [FastAPI](https://fastapi.tiangolo.com) + uvicorn; JWT (PyJWT) access tokens, hashed rotating refresh tokens; SSE streaming |
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| Vector DB | [Qdrant](https://qdrant.tech) (named dense + sparse vectors, RRF fusion) |
| Dense embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d) via `langchain-huggingface` |
| Sparse embeddings | `Qdrant/bm25` via [FastEmbed](https://github.com/qdrant/fastembed) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers) |
| PDF parsing | [pymupdf4llm](https://pypi.org/project/pymupdf4llm/) → Markdown, per page |
| Chunking | LangChain `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` (600/60) |
| LLM | Google Gemini (`google-genai`) with local [Ollama](https://ollama.com) fallback |
| Database | PostgreSQL 16 via SQLAlchemy 2.0 + Alembic (psycopg 3); bcrypt password hashing |

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["Streamlit UI (thin client)"]
        APP["app.py<br/>Login"]
        PAGES["pages/*<br/>Legal · Organization · Ingestion · Rules · Dashboard"]
        UIC["kanun_mitra.ui<br/>api_client · auth · components · chat"]
    end

    subgraph API["FastAPI backend (kanun_mitra.api)"]
        ROUT["routers<br/>auth · me · meta · chats (SSE) · documents · rulebooks · admin"]
        DEPS["deps: JWT → user re-loaded from Postgres"]
        BG["BackgroundTasks<br/>ingestion jobs"]
    end

    subgraph CORE["Domain (kanun_mitra)"]
        SVC["services<br/>users · orgs · authz · tokens · documents · chat · rulebooks · audit"]
        GRAPH["rag.graph / rag.qa<br/>refine → retrieve → generate (stream)"]
        RULES["rag.rule_generator"]
        ING["ingestion.pipeline"]
        SEARCH["retrieval.search"]
        LLM["llm.client router"]
        RES["core.resources<br/>models + Qdrant client"]
    end

    subgraph EXT["External services"]
        QD[("Qdrant")]
        PG[("Postgres")]
        GEM["Gemini API"]
        OLL["Ollama local"]
    end

    APP & PAGES --> UIC
    UIC -- "HTTP + Bearer JWT<br/>SSE for answers" --> ROUT
    ROUT --> DEPS --> SVC
    ROUT --> GRAPH & RULES
    ROUT --> BG --> ING
    SVC --> PG
    ING --> SVC
    GRAPH & RULES --> SEARCH --> RES
    GRAPH & RULES --> LLM
    ING --> RES
    RES --> QD
    LLM --> GEM
    LLM -. fallback .-> OLL
```

The UI never imports database, service or model code (enforced by `tests/test_boundaries.py`), and the backend never imports Streamlit.

### Question-answering pipeline (LangGraph)

```mermaid
flowchart TD
    Q["User question"] --> R["refine_query<br/>LLM generates 3 query variants"]
    R --> P{"Page number<br/>in question?"}
    P -- yes --> F["Qdrant payload filter<br/>page_number = N"]
    P -- no --> S
    F --> S["Parallel hybrid search<br/>per query: dense + sparse prefetch, RRF"]
    S --> X["RRF fusion across queries<br/>de-duplicate"]
    X --> K["Cross-encoder re-rank<br/>keep top 10"]
    K --> G["LLM generation<br/>RAG system prompt + context"]
    G --> A["Answer + sources + timings"]
```

### Ingestion pipeline

```mermaid
flowchart LR
    PDF["PDF upload"] --> MD["pymupdf4llm<br/>Markdown per page"]
    MD --> H["Header split<br/># act, ## section"]
    H --> C["Recursive split<br/>600 chars / 60 overlap"]
    PDF --> REG["Postgres documents row<br/>SHA-256 dedupe, status"]
    C --> E["Batched dense + sparse embeddings"]
    E --> U["Batched upserts to Qdrant<br/>legal, or organization + organization_id"]
    U --> DONE["documents row → ready<br/>page and chunk counts"]
```

Each point's payload contains `chunk`, `page_number` (1-based, the page the chunk starts on), `source_file`, `legal_act_name`, `document_id`, `global_chunk_id` (per document) and `file_chunk_id` (continuous sequence). Organization chunks also carry `organization_id`. Indexes: integer on `page_number`, `file_chunk_id`, `global_chunk_id`; keyword on `document_id`; and a **tenant** keyword index on `organization_id`.

### LLM provider selection

```mermaid
flowchart TD
    C["generate call"] --> M{"Provider mode"}
    M -- gemini --> G1["Gemini only"]
    M -- ollama --> O1["Ollama only"]
    M -- auto --> K{"Gemini key<br/>and client OK?"}
    K -- no --> O2["Ollama"]
    K -- yes --> G2["Gemini<br/>retries on 429"]
    G2 -- fails --> O2
    G2 -- "401/403 or exhausted 429" --> CD["Cooldown: Gemini skipped<br/>(only if Ollama is configured)"]
```

The mode comes from `LLM_PROVIDER` in `.env`. Admins and developers can override it for their session from the sidebar.

### Roles, permissions and organizations

Access is enforced on every page (direct URLs included) by `kanun_mitra/services/authz.py`. The session only caches the user: each interaction re-reads the role and active flag from Postgres, and the services check permissions again themselves.

| Role | Legal Assistant | Organization Assistant | Document Ingestion | Rule Generator | Developer Dashboard | LLM selector |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| `user` | ✅ | | | | | |
| `employee` | ✅ | ✅ its one organization | | | | |
| `admin` | ✅ | ✅ organizations it owns | ✅ owned organizations only | ✅ | | ✅ |
| `developer` | ✅ | ✅ any organization | ✅ legal **or** any organization | ✅ | ✅ | ✅ |

- **Organizations** are created by developers. An **admin can own several organizations**. An **employee belongs to exactly one** (enforced by a partial unique index).
- All organizations share one Qdrant collection. Every chunk is tagged with `organization_id`, and every organization search is filtered by it. A search on the organization collection without an organization returns nothing.

---

## Project structure

```
Kanun-Mitra/
├── app.py                      # Streamlit entrypoint: login screen
├── pages/                      # Streamlit pages (must sit next to app.py)
│   ├── Legal_Assistant.py
│   ├── Organization_Assistant.py
│   ├── Document_Ingestion.py
│   ├── Rule_Generator.py
│   └── Developer_Dashboard.py
├── kanun_mitra/                # Application package
│   ├── api/                    # FastAPI app: routers, JWT security, deps, schemas, SSE chat streaming
│   ├── config/                 # settings (env), prompts, industry rules loader
│   ├── core/resources.py       # thread-safe Qdrant client, embedding and re-rank models
│   ├── llm/                    # Gemini + Ollama providers, generate() router, retry
│   ├── retrieval/search.py     # hybrid search, RRF, re-ranking, page filter
│   ├── rag/                    # qa pipeline, LangGraph graph, rule generator
│   ├── ingestion/pipeline.py   # PDF → chunks → batched vectors → Qdrant (+ registry, delete)
│   ├── db/                     # SQLAlchemy models, engine, session_scope()
│   ├── services/               # business logic: users, organizations, authz, tokens, documents, chat, rulebooks, audit
│   ├── auth/                   # bcrypt password hashing (server side)
│   ├── ui/                     # Streamlit side: API client, login, page scaffold, streaming chat page
│   └── cli.py                  # init-db, create-developer, seed-demo, migrate-qdrant-org
├── migrations/                 # Alembic migrations (alembic.ini at the root)
├── resources/
│   └── rules/                  # industry and general compliance rules (JSON)
├── assets/images/              # UI images
├── docs/
│   ├── ARCHITECTURE.md         # architecture, module graph, ER diagram
│   └── FASTAPI_MIGRATION_PLAN.md  # FastAPI split: what's done (phases 1-4) and what's next
├── tests/                      # pytest: unit, services (Postgres), api/, AppTest UI, boundaries, opt-in e2e
├── .env.example                # all configuration variables
├── requirements.txt
└── pytest.ini
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module dependency graph and design notes.

---

## Setup

### 1. Prerequisites
- Python **3.10+** (3.11 recommended)
- PostgreSQL **15+** (16 recommended; the schema uses `NULLS NOT DISTINCT`)
- A Qdrant instance: Docker, Qdrant Cloud, or embedded local mode (`QDRANT_PATH`)
- A Gemini API key, a local Ollama install, or both

### 2. Install dependencies
```bash
# with uv (fast)
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt

# or with pip
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The first run downloads the embedding and re-ranking models from Hugging Face.

### 3. Start Postgres
```bash
# macOS (Homebrew)
brew install postgresql@16 && brew services start postgresql@16
createdb kanun_mitra

# or Docker
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=kanun_mitra postgres:16
# then in .env: DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost/kanun_mitra
#               TEST_DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost/postgres
```

### 4. Start Qdrant
```bash
docker run -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```
No Docker? Set `QDRANT_PATH=./qdrant_storage` in `.env` to use Qdrant's embedded local mode. Embedded mode locks its folder to one process, and payload indexes have no effect there, so use it for development only.

### 5. (Optional) Set up Ollama as a local fallback
```bash
ollama pull llama3.1:8b      # example: any general instruction-tuned model works
ollama serve                 # if not already running
```
Then set `OLLAMA_MODEL` in `.env` to the model you pulled.

### 6. Configure the environment
```bash
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto`, `gemini` or `ollama` |
| `GEMINI_API_KEY` | – | Google Gemini API key |
| `LLM_MODEL` | `gemini-2.5-flash-lite` | Gemini model |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `OLLAMA_MODEL` | – (fallback disabled) | Local model name, e.g. `llama3.1:8b` |
| `OLLAMA_NUM_CTX` | `8192` | Ollama context window |
| `OLLAMA_TIMEOUT` | `300` | Ollama request timeout (s) |
| `QDRANT_HOST` / `QDRANT_PORT` | `localhost` / `6333` | Qdrant server |
| `QDRANT_URL` | – | Full Qdrant URL (overrides host/port) |
| `QDRANT_PATH` | – | Embedded local Qdrant storage (overrides URL) |
| `COLLECTION_NAME` | `pdf_rag_hybrid_collection` | Legal documents collection |
| `ORGANIZATION_COLLECTION_NAME` | `organization_collection` | Organization documents collection |
| `DATABASE_URL` | `postgresql+psycopg://localhost/kanun_mitra` | Postgres (system of record) |
| `TEST_DATABASE_URL` | `postgresql+psycopg://localhost/postgres` | Server where tests create throwaway databases |
| `CHAT_HISTORY_TURNS` / `CHAT_HISTORY_CHARS` | `3` / `600` | Recent messages (truncated) fed into prompts |
| `CHAT_RENDER_LIMIT` | `20` | Messages rendered before "Show earlier messages" |
| `INGEST_BATCH_SIZE` | `64` | Chunks per embedding/upsert batch |
| `GEMINI_COOLDOWN_SECONDS` | `600` | Skip Gemini after auth errors (401/403), when Ollama is configured |
| `GEMINI_RATE_LIMIT_COOLDOWN_SECONDS` | `60` | Skip Gemini after exhausted rate-limit retries, when Ollama is configured |
| `INGEST_STALE_MINUTES` | `10` | A `processing` document with no heartbeat this long (its process died) is marked failed, its partial vectors are removed, and it can be re-uploaded |
| `INGEST_KEEPALIVE_SECONDS` | `60` | How often a live ingestion job (queued or running) heartbeats; keep well below `INGEST_STALE_MINUTES` |
| `API_BASE_URL` | `http://localhost:8000` | Where the Streamlit UI reaches the API |
| `API_TIMEOUT_SECONDS` | `600` | UI → API request timeout (rule generation can be slow on a local model) |
| `JWT_SECRET` | – (random per process) | **Set in production**: a long random value (≥ 32 bytes). Empty = development only; tokens die on restart |
| `JWT_ACCESS_MINUTES` / `JWT_REFRESH_DAYS` | `15` / `7` | Access-token and refresh-token lifetimes |
| `MAX_UPLOAD_MB` | `50` | Per-file upload limit (413 above it) |
| `API_CORS_ORIGINS` | – (CORS off) | Comma-separated origins allowed to call the API from a browser |
| `DENSE_MODEL_NAME` | `all-MiniLM-L6-v2` | Dense embedding model (must stay 384-d) |
| `RERANK_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranker |

### 7. Create the database schema and first accounts
```bash
python -m kanun_mitra.cli init-db                          # alembic upgrade head
python -m kanun_mitra.cli create-developer --username dev  # prompts for a password
# optional demo data: user1/user1234, admin1/admin123, employee1/employee123, developer/developer123
python -m kanun_mitra.cli seed-demo
```
The developer then manages organizations, users, owners and memberships in the **Developer Dashboard**.

> ⚠️ The demo accounts use well-known passwords. Don't seed them in a real deployment.

#### Upgrading an existing installation
Organization chunks ingested before multi-tenancy have no `organization_id`, so no organization search can see them. Tag them once with the organization they belong to (safe to re-run):
```bash
python -m kanun_mitra.cli migrate-qdrant-org --org default-organization
```

### 8. Run
Start the API, then the UI, in two terminals:
```bash
uvicorn kanun_mitra.api.app:app --port 8000      # API (loads models at startup); docs at http://localhost:8000/docs
streamlit run app.py                             # UI (talks to API_BASE_URL)
```
Run the API with **one worker**: models and background ingestion jobs live in the process. Log in, ingest PDFs on **Document Ingestion**, then ask questions.

### API overview
All endpoints are under `/api/v1`; everything except `health`, `ready` and `auth/*` needs `Authorization: Bearer <access token>`.

| Area | Endpoints |
|---|---|
| Auth | `POST /auth/token` (OAuth2 form) → access + refresh token · `POST /auth/refresh` (rotates) · `POST /auth/logout` (revokes) |
| You | `GET /me` (role, pages) · `GET /me/orgs` · `GET /me/ingest-targets` |
| Chats | `POST /chats` (open latest / start new) · `GET /chats` · `GET /chats/{id}/messages` · `POST /chats/{id}/messages` → SSE `meta`, `token`…, `sources`, `done` (or JSON with `stream=false`) |
| Documents | `POST /documents` (multipart, 202, processed in the background) · `GET /documents` · `GET /documents/{id}` · `DELETE /documents/{id}` (developer) |
| Rule books | `POST /rulebooks` · `GET /rulebooks` · `GET /rulebooks/{id}` (admin, developer) |
| Admin (developer) | `/admin/orgs`, `/admin/orgs/{id}/owners`, `/admin/users`, `/admin/users/{id}/password`, `/admin/memberships/{user_id}`, `/admin/audit` |
| Probes | `GET /health` · `GET /ready` (Postgres, Qdrant, models) |

Example:
```bash
TOKEN=$(curl -s -X POST localhost:8000/api/v1/auth/token -d 'username=user1&password=user1234' | jq -r .access_token)
CHAT=$(curl -s -X POST localhost:8000/api/v1/chats -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"assistant":"legal"}' | jq -r .id)
curl -N -X POST localhost:8000/api/v1/chats/$CHAT/messages -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' -d '{"content":"What are the working hours?"}'
```

---

## Testing

```bash
python -m pytest                       # unit, services (Postgres), API, Streamlit AppTest (UI → in-process API), boundaries
RUN_E2E=1 python -m pytest -m e2e -s   # real models + in-memory Qdrant + running Ollama + Postgres
```
Database tests create a throwaway `kanun_mitra_test_*` database on `TEST_DATABASE_URL`, apply the Alembic migrations, and drop the database afterwards. They are skipped if Postgres is unreachable. `tests/api/openapi_snapshot.json` pins the API contract; refresh it deliberately with `UPDATE_OPENAPI_SNAPSHOT=1 python -m pytest tests/api`.

## Roadmap
Phases 1–4 of [docs/FASTAPI_MIGRATION_PLAN.md](docs/FASTAPI_MIGRATION_PLAN.md) are done (FastAPI backend, streaming, background ingestion, thin Streamlit client). Next: a Redis-backed worker, rate limiting, Docker Compose, and a UI image without ML dependencies.

---

## Disclaimer
Kanun Mitra provides informational assistance only and is not a substitute for professional legal advice.
