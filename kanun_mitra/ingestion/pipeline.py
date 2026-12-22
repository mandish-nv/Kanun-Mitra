"""
PDF ingestion: PDF -> Markdown (per page) -> header-aware + recursive chunking ->
batched dense + sparse embeddings -> batched Qdrant upserts.

Targets (see services.authz.IngestTarget):
  * legal         -> COLLECTION_NAME
  * organization  -> ORGANIZATION_COLLECTION_NAME, every chunk tagged with `organization_id` (tenant)
Every chunk carries `document_id`, linking it to the Postgres `documents` registry.

No Streamlit imports: progress is reported through an optional callback, results are returned.
"""
import bisect
import contextlib
import logging
import os
import re
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import pymupdf
import pymupdf4llm
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from qdrant_client import models

from kanun_mitra import config
from kanun_mitra.core import resources
from kanun_mitra.db.models import DocumentTarget
from kanun_mitra.services.authz import IngestTarget

ProgressCallback = Callable[[float, str], None]


def extract_filename_from_markdown(md_content: str, fallback_name: str) -> str:
    """
    Extracts the first Markdown H1 (# ...) as filename.
    Falls back to original filename if not found.
    """
    for line in md_content.splitlines():
        line = line.strip()
        if line.startswith("# "):
            title = line[2:].strip()
            # Sanitize filename
            title = re.sub(r'[\\/*?:"<>|]', "", title)
            title = re.sub(r"\s+", "_", title)
            return f"{title}.pdf"
    return fallback_name


# -------------------- helpers --------------------

def _resolve_display_name(pdf_file: Any, index: int, display_names: Optional[Sequence[str]]) -> str:
    """Original filename for the payload's `source_file`."""
    if display_names and index < len(display_names) and display_names[index]:
        return display_names[index]
    if isinstance(pdf_file, (str, os.PathLike)):
        return os.path.basename(os.fspath(pdf_file))
    return getattr(pdf_file, "name", None) or "document.pdf"


def _read_bytes(pdf_file: Any) -> bytes:
    """Accept a file path or a file-like object (e.g. Streamlit UploadedFile)."""
    if isinstance(pdf_file, (bytes, bytearray)):
        return bytes(pdf_file)
    if isinstance(pdf_file, (str, os.PathLike)):
        with open(os.fspath(pdf_file), "rb") as f:
            return f.read()
    return pdf_file.getvalue() if hasattr(pdf_file, "getvalue") else pdf_file.read()


def pdf_to_markdown_with_pages(pdf_file: Any) -> Tuple[str, List[int], List[int]]:
    """
    Convert a PDF to Markdown, keeping track of where each page starts.

    Returns (full_markdown, page_start_offsets, page_numbers), where page numbers are 1-based.
    """
    doc = pymupdf.open(stream=_read_bytes(pdf_file), filetype="pdf")
    try:
        page_chunks = pymupdf4llm.to_markdown(doc, page_chunks=True)
    finally:
        doc.close()
    parts, starts, numbers = [], [], []
    offset = 0
    for i, page in enumerate(page_chunks):
        text = page.get("text", "")
        starts.append(offset)
        numbers.append(int(page.get("metadata", {}).get("page_number", i + 1)))
        parts.append(text)
        offset += len(text)
    return "".join(parts), starts, numbers


def locate_chunk(full_text: str, chunk: str, cursor: int = 0, probe_chars: int = 200) -> int:
    """
    Find where `chunk` starts in `full_text` (searching from `cursor` first).

    Header splitting rewrites whitespace between lines, so the chunk's first lines
    (up to ~`probe_chars` characters) are matched with flexible whitespace. Using several
    lines keeps the match unique even when a page starts with boilerplate that repeats
    elsewhere. Falls back to the first line alone. Returns -1 if not found.
    """
    lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
    if not lines:
        return -1

    probe_lines, total = [], 0
    for ln in lines:
        probe_lines.append(ln)
        total += len(ln)
        if total >= probe_chars:
            break
    pattern = re.compile(r"\s*".join(re.escape(ln) for ln in probe_lines))
    match = pattern.search(full_text, cursor) or pattern.search(full_text)
    if match:
        return match.start()

    first = lines[0][:80]
    pos = full_text.find(first, cursor)
    return pos if pos != -1 else full_text.find(first)


def page_for_offset(page_starts: List[int], page_numbers: List[int], pos: int) -> int:
    """Map a character offset in the full markdown to its 1-based page number."""
    if pos < 0 or not page_starts:
        return 0
    idx = bisect.bisect_right(page_starts, pos) - 1
    return page_numbers[max(idx, 0)]


def _get_last_offsets(client, collection_name: str) -> Tuple[int, int]:
    """Return (next global_chunk_id, next file_chunk_id) from the highest file_chunk_id stored."""
    info = client.get_collection(collection_name=collection_name)
    if info.points_count == 0:
        return 0, 0
    try:
        res, _ = client.scroll(
            collection_name=collection_name,
            limit=1,
            with_payload=True,
            order_by=models.OrderBy(key="file_chunk_id", direction=models.Direction.DESC),
        )
    except Exception:
        # Older servers / missing range index: fall back to unordered scroll (legacy behaviour)
        res, _ = client.scroll(collection_name=collection_name, limit=1, with_payload=True)
    if not res:
        return 0, 0
    payload = res[0].payload or {}
    return payload.get("global_chunk_id", 0) + 1, payload.get("file_chunk_id", 0) + 1


# -------------------- collection setup --------------------

def target_collection(target: IngestTarget) -> str:
    return config.ORGANIZATION_COLLECTION_NAME if target.kind == DocumentTarget.ORGANIZATION else config.COLLECTION_NAME


def ensure_collection(client, collection_name: str) -> None:
    """Create the hybrid collection if missing and make sure all payload indexes exist."""
    if not client.collection_exists(collection_name=collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config={config.DENSE_VECTOR_NAME: models.VectorParams(size=config.VECTOR_SIZE, distance=models.Distance.COSINE)},
            sparse_vectors_config={config.SPARSE_VECTOR_NAME: models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))}
        )
    ensure_payload_indexes(client, collection_name)


def ensure_payload_indexes(client, collection_name: str) -> None:
    """Idempotently create integer indexes + keyword indexes (organization_id is a tenant index)."""
    existing = set((client.get_collection(collection_name=collection_name).payload_schema or {}).keys())
    wanted: dict[str, Any] = {
        "file_chunk_id": models.PayloadSchemaType.INTEGER,
        "global_chunk_id": models.PayloadSchemaType.INTEGER,
        "page_number": models.PayloadSchemaType.INTEGER,
        "document_id": models.PayloadSchemaType.KEYWORD,
    }
    if collection_name == config.ORGANIZATION_COLLECTION_NAME:
        wanted["organization_id"] = models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)
    for field, schema in wanted.items():
        if field not in existing:
            client.create_payload_index(collection_name, field, field_schema=schema)


# -------------------- chunking --------------------

@dataclass
class Chunk:
    content: str
    page_number: int
    legal_act_name: str


def chunk_pdf(pdf_file: Any) -> Tuple[List[Chunk], int]:
    """Split a PDF into header-aware chunks, each mapped to the 1-based page it starts on."""
    md_content, page_starts, page_numbers = pdf_to_markdown_with_pages(pdf_file)
    md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "legal_act_name"), ("##", "section_name")])
    md_header_splits = md_splitter.split_text(md_content)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    docs = text_splitter.split_documents(md_header_splits)

    chunks, cursor = [], 0
    for doc in docs:
        pos = locate_chunk(md_content, doc.page_content, cursor)
        if pos >= 0:
            cursor = pos + 1
        chunks.append(Chunk(
            content=doc.page_content,
            page_number=page_for_offset(page_starts, page_numbers, pos),
            legal_act_name=doc.metadata.get("legal_act_name", "General Document"),
        ))
    return chunks, len(page_numbers)


# -------------------- main entry --------------------

@dataclass
class IngestResult:
    filename: str
    status: str                      # "ingested" | "duplicate" | "failed"
    document_id: Optional[str] = None
    pages: int = 0
    chunks: int = 0
    error: Optional[str] = None


def _upsert_chunks(client, collection, dense_model, sparse_model, chunks: List[Chunk], *, base_payload: dict,
                   global_chunk_id: int, first_file_chunk_id: int, batch_size: int,
                   on_batch: Optional[Callable[[], None]] = None) -> int:
    """Embed + upsert in batches. Returns the next file_chunk_id. `on_batch` runs after each upsert."""
    offset = first_file_chunk_id
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [c.content for c in batch]
        dense_vectors = dense_model.embed_documents(texts)
        sparse_vectors = list(sparse_model.embed(texts, batch_size=batch_size))
        points = []
        for c, dense, sparse in zip(batch, dense_vectors, sparse_vectors, strict=True):  # a short embedder result must fail, not drop chunks
            points.append(models.PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    config.DENSE_VECTOR_NAME: dense,
                    config.SPARSE_VECTOR_NAME: sparse.as_object(),
                },
                payload={
                    **base_payload,
                    "global_chunk_id": global_chunk_id,  # Document Index (Per PDF)
                    "file_chunk_id": offset,             # Sequence Index (Continuous)
                    "chunk": c.content,
                    "page_number": c.page_number,
                    "legal_act_name": c.legal_act_name,
                },
            ))
            offset += 1
        client.upsert(collection_name=collection, points=points, wait=True)
        if on_batch:
            on_batch()
    return offset


# One ingestion at a time per process: avoids races on the chunk-id offsets and CPU contention.
INGEST_LOCK = threading.Lock()


@dataclass
class _Resources:
    client: Any
    dense: Any
    sparse: Any


def _load_resources() -> _Resources:
    dense_model = resources.get_dense_model()
    sparse_model = resources.get_sparse_model()
    client = resources.get_qdrant_client()
    if not dense_model or not sparse_model or not client:
        raise RuntimeError("Resources not loaded (embedding models or Qdrant). Ingestion cannot proceed.")
    return _Resources(client, dense_model, sparse_model)


def _process_one(
    res: _Resources,
    collection: str,
    data: bytes,
    filename: str,
    target: IngestTarget,
    document_id: uuid.UUID,
    offsets: List[int],
    *,
    use_registry: bool,
) -> IngestResult:
    """Chunk, embed and upsert one registered file; on failure remove its partial vectors and mark
    it failed. `offsets` = [global_chunk_id, next file_chunk_id], updated in place on success."""
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import documents as doc_svc

    vectors_written = False
    try:
        chunks, page_count = chunk_pdf(data)
        base_payload = {"source_file": filename, "document_id": str(document_id)}
        if target.organization_id:
            base_payload["organization_id"] = str(target.organization_id)

        def _heartbeat():
            # Keeps the row from being expired as stale; aborts if it was deleted meanwhile.
            if use_registry:
                with session_scope() as session:
                    if not doc_svc.heartbeat(session, document_id):
                        raise IngestAborted("Document was deleted or expired during ingestion.")

        vectors_written = True
        next_offset = _upsert_chunks(
            res.client, collection, res.dense, res.sparse, chunks,
            base_payload=base_payload, global_chunk_id=offsets[0],
            first_file_chunk_id=offsets[1], batch_size=max(1, config.INGEST_BATCH_SIZE),
            on_batch=_heartbeat,
        )
        if use_registry:
            with session_scope() as session:
                ready = doc_svc.mark_ready(session, document_id, page_count=page_count, chunk_count=len(chunks))
            if not ready:
                raise IngestAborted("Document was deleted or expired during ingestion.")
        offsets[0] += 1
        offsets[1] = next_offset
        return IngestResult(filename, "ingested", str(document_id), page_count, len(chunks))

    except Exception as e:
        logging.exception(f"Ingestion failed for {filename}")
        if vectors_written:
            # Never leave partial (searchable) chunks behind.
            try:
                delete_document_vectors(res.client, collection, str(document_id))
            except Exception:
                logging.exception("Could not remove partial vectors")
        if use_registry:
            try:
                with session_scope() as session:
                    doc_svc.mark_failed(session, document_id, f"{type(e).__name__}: {e}")
            except Exception:
                logging.exception("Could not mark document as failed")
        return IngestResult(filename, "failed", str(document_id), error=str(e))


class _Keepalive:
    """Heartbeats a registered document from a side thread while its job waits for INGEST_LOCK and
    while it runs (parsing, embedding), so a live job is never expired as stale. Expiry therefore
    only hits rows whose process died. The per-batch heartbeat in `_process_one` still detects a
    document deleted meanwhile."""

    def __init__(self, document_id: uuid.UUID, interval: Optional[float] = None):
        self.document_id = document_id
        self.interval = config.INGEST_KEEPALIVE_SECONDS if interval is None else interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"ingest-keepalive-{document_id}", daemon=True)

    def _run(self) -> None:
        from kanun_mitra.db import session_scope
        from kanun_mitra.services import documents as doc_svc

        while not self._stop.wait(self.interval):
            try:
                with session_scope() as session:
                    if not doc_svc.heartbeat(session, self.document_id):
                        return  # no longer processing (finished, deleted or expired)
            except Exception as e:
                logging.warning(f"Ingestion keepalive failed for {self.document_id}: {e}")

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)
        return False


def expire_stale_documents(minutes: Optional[int] = None) -> int:
    """Expire 'processing' rows whose job died, and delete the partial vectors they left behind."""
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import documents as doc_svc

    with session_scope() as session:
        expired = doc_svc.expire_stale_processing(session, minutes)
    if expired:
        logging.warning(f"Expired {len(expired)} interrupted ingestion(s); removing their partial vectors.")
        client = resources.get_qdrant_client()
        for document_id, collection in expired:
            try:
                if client is not None and client.collection_exists(collection_name=collection):
                    delete_document_vectors(client, collection, str(document_id))
            except Exception:
                logging.exception(f"Could not remove partial vectors of {document_id}")
    return len(expired)


def abandon_registered(document_ids: Sequence[uuid.UUID], reason: str) -> None:
    """Mark rows registered by a request that failed before scheduling their processing."""
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import documents as doc_svc

    for document_id in document_ids:
        try:
            with session_scope() as session:
                doc_svc.mark_failed(session, document_id, reason)
        except Exception:
            logging.exception(f"Could not mark {document_id} as failed")


def register_upload(
    data: bytes, filename: str, target: IngestTarget, *, uploaded_by: Optional[uuid.UUID]
) -> uuid.UUID:
    """Create the 'processing' registry row for an upload. Raises services Conflict on duplicates."""
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import documents as doc_svc

    try:
        expire_stale_documents()  # dead jobs must not block a re-upload, nor leave vectors behind
    except Exception:
        logging.exception("Stale-ingestion cleanup failed")
    with session_scope() as session:
        return doc_svc.register_document(
            session,
            filename=filename,
            content_sha256=doc_svc.sha256_bytes(data),
            target=target.kind,
            organization_id=target.organization_id,
            collection_name=target_collection(target),
            uploaded_by=uploaded_by,
        )


def process_registered_document(document_id: uuid.UUID, data: bytes, filename: str, target: IngestTarget) -> IngestResult:
    """Background-job entry point (API): process a file already registered with `register_upload`."""
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import documents as doc_svc

    with _Keepalive(document_id), INGEST_LOCK:  # alive while queued behind other uploads, too
        try:
            res = _load_resources()
            collection = target_collection(target)
            ensure_collection(res.client, collection)
            offsets = list(_get_last_offsets(res.client, collection))
        except Exception as e:
            logging.exception(f"Ingestion could not start for {filename}")
            with session_scope() as session:
                doc_svc.mark_failed(session, document_id, f"{type(e).__name__}: {e}")
            return IngestResult(filename, "failed", str(document_id), error=str(e))
        return _process_one(res, collection, data, filename, target, document_id, offsets, use_registry=True)


def ingest_documents_to_qdrant(
    pdf_files,
    target: IngestTarget,
    *,
    actor: Optional[dict] = None,
    display_names: Optional[Sequence[str]] = None,
    use_registry: bool = True,
    on_progress: Optional[ProgressCallback] = None,
) -> List[IngestResult]:
    """
    Ingest one or more PDFs (paths, bytes or file-like objects) into the target collection, synchronously.

    actor:        session user {"id", "role"}; when given, permission is checked with services.authz
    use_registry: record each file in the Postgres `documents` registry (dedupe by SHA-256)
    """
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import authz
    from kanun_mitra.services.errors import Conflict, PermissionDenied

    if not pdf_files:
        return []
    if not isinstance(pdf_files, list):
        pdf_files = [pdf_files]

    uploaded_by = uuid.UUID(actor["id"]) if actor and actor.get("id") else None
    if actor is not None:
        with session_scope() as session:
            if not authz.can_ingest(session, uploaded_by, actor.get("role", ""), target):
                raise PermissionDenied("You are not allowed to ingest into this target.")

    res = _load_resources()
    collection = target_collection(target)
    results: List[IngestResult] = []
    total = len(pdf_files)
    with INGEST_LOCK:
        ensure_collection(res.client, collection)
        offsets = list(_get_last_offsets(res.client, collection))
        for i, pdf_file in enumerate(pdf_files):
            filename = _resolve_display_name(pdf_file, i, display_names)
            if on_progress:
                on_progress(i / total, f"Processing {filename} ({i + 1}/{total})")
            try:
                data = _read_bytes(pdf_file)
                document_id = (register_upload(data, filename, target, uploaded_by=uploaded_by)
                               if use_registry else uuid.uuid4())
            except Conflict as e:
                results.append(IngestResult(filename, "duplicate", error=str(e)))
                continue
            except Exception as e:
                logging.exception(f"Ingestion failed for {filename}")
                results.append(IngestResult(filename, "failed", error=str(e)))
                continue
            with _Keepalive(document_id) if use_registry else contextlib.nullcontext():
                results.append(_process_one(res, collection, data, filename, target, document_id, offsets,
                                            use_registry=use_registry))

    if on_progress:
        on_progress(1.0, f"Done: {collection}")
    return results


class IngestAborted(RuntimeError):
    """The document row left 'processing' (deleted/expired) while its vectors were being written."""


def delete_document_vectors(client, collection_name: str, document_id: str) -> None:
    """Remove every chunk of a document from Qdrant."""
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=str(document_id)))
        ])),
        wait=True,
    )


def delete_document(document_id: uuid.UUID, *, actor_id: Optional[uuid.UUID] = None) -> None:
    """Delete a document's vectors from Qdrant, then mark it deleted in the registry."""
    from kanun_mitra.db import session_scope
    from kanun_mitra.services import documents as doc_svc

    from kanun_mitra.services.guards import require_manager

    with session_scope() as session:
        require_manager(session, actor_id)
        doc = doc_svc.get_document(session, document_id)
    client = resources.get_qdrant_client()
    if client is None:
        raise RuntimeError("Qdrant is not available.")
    exists = client.collection_exists(collection_name=doc.collection_name)
    if exists:
        delete_document_vectors(client, doc.collection_name, str(document_id))
    with session_scope() as session:
        doc_svc.mark_deleted(session, document_id, actor_id=actor_id)
    if exists:
        # An in-flight ingestion may have upserted a batch between the two steps; once the row is
        # 'deleted' it aborts at its next heartbeat, so this second (idempotent) pass is final.
        delete_document_vectors(client, doc.collection_name, str(document_id))


# ---------------------------------------------------------------------------
# Legacy implementation (PyPDFLoader, single-file), kept for reference.
# ---------------------------------------------------------------------------
# import streamlit as st
# import uuid
# from langchain_community.document_loaders import PyPDFLoader
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from qdrant_client import models
# import config  (legacy; now kanun_mitra.config / kanun_mitra.core.resources)

# def ingest_documents_to_qdrant(pdf_path):
#     """
#     Processes PDF: Hybrid chunking, Sparse+Dense embedding, and manual Qdrant ingestion.
#     """
    
#     # 1. Initialize Models & Client
#     dense_model = config.get_dense_model()
#     sparse_model = config.get_sparse_model() 
#     client = config.get_qdrant_client() # Using cached client

#     if not dense_model or not sparse_model or not client:
#         st.error("Resources not loaded. Ingestion cannot proceed.")
#         return

#     st.info("Starting Hybrid ingestion...")

#     # 2. Load PDF
#     try:
#         loader = PyPDFLoader(pdf_path)
#         documents = loader.load()
#         st.success(f"Loaded {len(documents)} page(s).")
#     except Exception as e:
#         st.error(f"Error loading PDF: {e}")
#         return

#     # 3. Chunking
#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=50,
#         length_function=len,
#         add_start_index=True # Helps preserve metadata order
#     )
#     chunks = splitter.split_documents(documents)
#     st.info(f"Created {len(chunks)} content chunks.")

#     # 4. Prepare Qdrant Collection
#     try:
#         # if client.collection_exists(collection_name=config.COLLECTION_NAME):
#         #     client.delete_collection(collection_name=config.COLLECTION_NAME)
#         #     st.info(f"Recreating collection '{config.COLLECTION_NAME}'...")
        
#         # client.create_collection(
#         #     collection_name=config.COLLECTION_NAME,
#         #     vectors_config={
#         #         config.DENSE_VECTOR_NAME: models.VectorParams(
#         #             size=config.VECTOR_SIZE,
#         #             distance=models.Distance.COSINE,
#         #         )
#         #     },
#         #     sparse_vectors_config={
#         #         config.SPARSE_VECTOR_NAME: models.SparseVectorParams(
#         #             index=models.SparseIndexParams(
#         #                 on_disk=False,
#         #             )
#         #         )
#         #     }
#         # )

#         # Indexing 'page_number' for fast filtering
#         client.create_payload_index(
#             collection_name=config.COLLECTION_NAME,
#             field_name="page_number",
#             field_schema=models.PayloadSchemaType.INTEGER
#         )
#         st.success("Collection created with Hybrid support and Indexing.")

#     except Exception as e:
#         st.error(f"Qdrant initialization error: {e}")
#         return

#     # 5. Vectorization
#     texts = [doc.page_content for doc in chunks]
    
#     with st.spinner("Generating Dense and Sparse embeddings..."):
#         dense_embeddings = dense_model.embed_documents(texts)
#         sparse_embeddings = list(sparse_model.embed(texts, batch_size=32))

#     # 6. Construct Points
#     points = []
#     for i, doc in enumerate(chunks):
#         point_id = str(uuid.uuid4())
        
#         sparse_vector = models.SparseVector(
#             indices=sparse_embeddings[i].indices.tolist(),
#             values=sparse_embeddings[i].values.tolist()
#         )

#         # PyPDFLoader uses 0-based indexing. 
#         original_page = doc.metadata.get("page")
#         if original_page is not None:
#             page_num = int(original_page) + 1 
#         else:
#             page_num = 0 # Fallback

#         payload = {
#             "page_content": doc.page_content,
#             "page_number": page_num, 
#             "source": doc.metadata.get("source", "unknown"),
#             "chunk_index": i
#         }

#         points.append(models.PointStruct(
#             id=point_id,
#             vector={
#                 config.DENSE_VECTOR_NAME: dense_embeddings[i],
#                 config.SPARSE_VECTOR_NAME: sparse_vector
#             },
#             payload=payload
#         ))

#     # 7. Upload Points
#     try:
#         client.upload_points(
#             collection_name=config.COLLECTION_NAME,
#             points=points
#         )
#         st.balloons()
#         st.success(f"Successfully ingested {len(points)} hybrid vectors into Qdrant.")
        
#     except Exception as e:
#         st.error(f"Error uploading points to Qdrant: {e}")
