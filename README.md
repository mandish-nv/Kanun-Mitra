# ⚖️ Kanun Mitra

Kanun Mitra is an AI-driven legal assistant that helps users understand Nepal's laws, gives clear, cited answers, and helps organizations stay legally compliant. It turns Nepal's complex legal system into a conversational experience, and it can draft compliant organizational rule books.

Under the hood it is a **hybrid Retrieval-Augmented Generation (RAG)** system: PDFs are converted to Markdown, chunked, embedded with **dense + sparse** vectors in **Qdrant**, and retrieved with multi-query search, **Reciprocal Rank Fusion** and **cross-encoder re-ranking**. A **LangGraph** pipeline orchestrates the steps. Answers come from **Google Gemini**, with automatic fallback to a local **Ollama** model.

---

## Features

| Feature | Description |
|---|---|
| 📜 **Legal Assistant** | Chat over ingested Nepali laws, with source chunks, page numbers and search transparency. |
| 🏢 **Organization Assistant** | Chat over an organization's own documents (separate collection). |
| 📄 **Document Ingestion** | Upload PDFs. Admin uploads go to the organization collection; other uploads go to the legal collection. |
| ⚙️ **Rule Generator** | Builds a structured rule book for an industry from retrieved laws, industry mandates and custom requirements, then runs an automated compliance audit. |
| 🔐 **Role-based access** | `user`, `employee`, `admin` and `developer` roles see different pages. |
| 🔁 **LLM fallback** | `auto` mode uses Gemini and falls back to local Ollama when the key is missing or calls fail. Admins and developers can switch provider from the sidebar. |
| 🎯 **Page filtering** | Queries such as "what does page 10 say" are restricted to chunks that start on that page, using a Qdrant payload filter. |

## Technology stack

| Layer | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io) (multipage app) |
| Orchestration | [LangGraph](https://langchain-ai.github.io/langgraph/) |
| Vector DB | [Qdrant](https://qdrant.tech) (named dense + sparse vectors, RRF fusion) |
| Dense embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d) via `langchain-huggingface` |
| Sparse embeddings | `Qdrant/bm25` via [FastEmbed](https://github.com/qdrant/fastembed) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (sentence-transformers) |
| PDF parsing | [pymupdf4llm](https://pypi.org/project/pymupdf4llm/) → Markdown, per page |
| Chunking | LangChain `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` (600/60) |
| LLM | Google Gemini (`google-genai`) with local [Ollama](https://ollama.com) fallback |

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["Streamlit UI"]
        APP["app.py<br/>Login"]
        LA["Legal Assistant"]
        OA["Organization Assistant"]
        DI["Document Ingestion"]
        RG["Rule Generator"]
    end

    subgraph PKG["kanun_mitra package"]
        AUTH["auth"]
        UIC["ui: components / chat"]
        GRAPH["rag.graph<br/>LangGraph"]
        QA["rag.qa"]
        RULES["rag.rule_generator"]
        SEARCH["retrieval.search"]
        ING["ingestion.pipeline"]
        LLM["llm.client router"]
        RES["core.resources"]
        CFG["config (used by all)"]
    end

    subgraph EXT["External services"]
        QD[("Qdrant")]
        GEM["Gemini API"]
        OLL["Ollama local"]
    end

    APP --> AUTH
    LA & OA --> UIC --> GRAPH --> QA
    RG --> RULES
    DI --> ING
    QA & RULES --> SEARCH
    QA & RULES --> LLM
    SEARCH --> RES
    ING --> RES
    RES --> QD
    LLM --> GEM
    LLM -. fallback .-> OLL
```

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
    C --> E["Dense + sparse embeddings"]
    E --> U["Upsert to Qdrant<br/>legal or organization collection"]
```

Each point's payload contains `chunk`, `page_number` (1-based, the chunk's source page), `source_file`, `legal_act_name`, `global_chunk_id` (per document) and `file_chunk_id` (continuous sequence). Integer payload indexes are created on `page_number`, `file_chunk_id` and `global_chunk_id`.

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
```

The mode comes from `LLM_PROVIDER` in `.env`. Admins and developers can override it for their session from the sidebar.

### Roles, pages and collections

> The table shows which pages appear in each role's sidebar. Pages do **not** yet enforce the role on direct URL access (see the backlog in docs/ARCHITECTURE.md).

| Role | Legal Assistant | Organization Assistant | Document Ingestion | Rule Generator | LLM selector |
|---|:-:|:-:|:-:|:-:|:-:|
| `user` | ✅ | | | | |
| `employee` | ✅ | ✅ | | | |
| `admin` | ✅ | ✅ | ✅ → organization collection | ✅ | ✅ |
| `developer` | ✅ | ✅ | ✅ → legal collection | ✅ | ✅ |

---

## Project structure

```
Kanun-Mitra/
├── app.py                      # Streamlit entrypoint: login screen
├── pages/                      # Streamlit pages (must sit next to app.py)
│   ├── Legal_Assistant.py
│   ├── Organization_Assistant.py
│   ├── Document_Ingestion.py
│   └── Rule_Generator.py
├── kanun_mitra/                # Application package
│   ├── config/                 # settings (env), prompts, industry rules loader
│   ├── core/resources.py       # cached Qdrant client, embedding and re-rank models
│   ├── llm/                    # Gemini + Ollama providers, generate() router, retry
│   ├── retrieval/search.py     # hybrid search, RRF, re-ranking, page filter
│   ├── rag/                    # qa pipeline, LangGraph graph, rule generator
│   ├── ingestion/pipeline.py   # PDF → chunks → vectors → Qdrant
│   ├── auth/                   # JSON-file authentication
│   └── ui/                     # page scaffold, sidebar, shared chat page
├── resources/
│   ├── users.json              # demo users and roles
│   └── rules/                  # industry and general compliance rules (JSON)
├── assets/images/              # UI images
├── docs/ARCHITECTURE.md        # detailed architecture and module graph
├── tests/                      # pytest suite (unit, ingestion, app, opt-in e2e)
├── .env.example                # all configuration variables
├── requirements.txt
└── pytest.ini
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module dependency graph and design notes.

---

## Setup

### 1. Prerequisites
- Python **3.10+** (3.11 recommended)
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

### 3. Start Qdrant
```bash
docker run -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```
No Docker? Set `QDRANT_PATH=./qdrant_storage` in `.env` to use Qdrant's embedded local mode. Embedded mode locks its folder to one process, and payload indexes have no effect there, so use it for development only.

### 4. (Optional) Set up Ollama as a local fallback
```bash
ollama pull llama3.1:8b      # example: any general instruction-tuned model works
ollama serve                 # if not already running
```
Then set `OLLAMA_MODEL` in `.env` to the model you pulled.

### 5. Configure the environment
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
| `DENSE_MODEL_NAME` | `all-MiniLM-L6-v2` | Dense embedding model (must stay 384-d) |
| `RERANK_MODEL_NAME` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Re-ranker |

### 6. Run
```bash
streamlit run app.py
```
Log in with one of the demo accounts in `resources/users.json` (for example `admin1` / `admin123`), ingest PDFs on **Document Ingestion**, then ask questions.

> ⚠️ The demo accounts store passwords in plain text. Replace them before any real deployment.

---

## Testing

```bash
python -m pytest                 # unit, ingestion (in-memory Qdrant) and app login tests
RUN_E2E=1 python -m pytest -m e2e -s   # real models + embedded Qdrant + running Ollama
```

---

## Disclaimer
Kanun Mitra provides informational assistance only and is not a substitute for professional legal advice.
