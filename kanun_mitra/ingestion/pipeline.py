"""
PDF ingestion: PDF -> Markdown (per page) -> header-aware + recursive chunking ->
dense + sparse embeddings -> Qdrant upsert with payload indexes.

Admin uploads go to the organization collection; everyone else goes to the legal collection.
"""
import bisect
import os
import re
import uuid
from typing import Any, List, Optional, Sequence, Tuple

import pymupdf
import pymupdf4llm
import streamlit as st
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from qdrant_client import models

from kanun_mitra import config
from kanun_mitra.core import resources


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


def _open_pdf(pdf_file: Any):
    """Accept a file path or a file-like object (e.g. Streamlit UploadedFile)."""
    if isinstance(pdf_file, (str, os.PathLike)):
        return os.fspath(pdf_file)
    data = pdf_file.getvalue() if hasattr(pdf_file, "getvalue") else pdf_file.read()
    return pymupdf.open(stream=data, filetype="pdf")


def pdf_to_markdown_with_pages(pdf_file: Any) -> Tuple[str, List[int], List[int]]:
    """
    Convert a PDF to Markdown, keeping track of where each page starts.

    Returns (full_markdown, page_start_offsets, page_numbers), where page numbers are 1-based.
    """
    source = _open_pdf(pdf_file)
    try:
        page_chunks = pymupdf4llm.to_markdown(source, page_chunks=True)
    finally:
        if isinstance(source, pymupdf.Document):
            source.close()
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


# -------------------- main entry --------------------

def ingest_documents_to_qdrant(pdf_files, user_role="user", display_names: Optional[Sequence[str]] = None):
    """
    Ingest one or more PDFs (paths or file-like objects) into Qdrant.

    `display_names` optionally overrides the stored `source_file` per file (e.g. when
    passing temp-file paths).
    """
    # 1. Determine Collection Name based on Role
    if user_role == "admin":
        target_collection = config.ORGANIZATION_COLLECTION_NAME
    else:
        target_collection = config.COLLECTION_NAME

    # 2. Setup Resources
    if not pdf_files:
        st.warning("No files provided.")
        return
    if not isinstance(pdf_files, list):
        pdf_files = [pdf_files]

    dense_model = resources.get_dense_model()
    sparse_model = resources.get_sparse_model()
    client = resources.get_qdrant_client()

    if not dense_model or not sparse_model or not client:
        st.error("Resources not loaded. Ingestion cannot proceed.")
        return

    # 3. Initialization using the "Scroll" technique
    offset = 0          # file_chunk_id (continuous across all files)
    product_offset = 0  # global_chunk_id (one per PDF)

    try:
        if not client.collection_exists(collection_name=target_collection):
            client.create_collection(
                collection_name=target_collection,
                vectors_config={config.DENSE_VECTOR_NAME: models.VectorParams(size=config.VECTOR_SIZE, distance=models.Distance.COSINE)},
                sparse_vectors_config={config.SPARSE_VECTOR_NAME: models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))}
            )
            client.create_payload_index(target_collection, "file_chunk_id", models.PayloadSchemaType.INTEGER)
            client.create_payload_index(target_collection, "global_chunk_id", models.PayloadSchemaType.INTEGER)
            client.create_payload_index(target_collection, "page_number", models.PayloadSchemaType.INTEGER)

        product_offset, offset = _get_last_offsets(client, target_collection)
    except Exception as e:
        st.error(f"Error initializing offsets for {target_collection}: {e}")
        return

    load_progress = st.progress(0)
    
    for i, pdffile_obj in enumerate(pdf_files):
        actual_filename = _resolve_display_name(pdffile_obj, i, display_names)
        try:
            md_content, page_starts, page_numbers = pdf_to_markdown_with_pages(pdffile_obj)
            # actual_filename = extract_filename_from_markdown(
            # md_content=md_content,
            # fallback_name=pdffile_obj.name
            # )
            md_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "legal_act_name"), ("##", "section_name")])
            md_header_splits = md_splitter.split_text(md_content)
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
            chunks = text_splitter.split_documents(md_header_splits)

            # Inner loop: Each chunk
            cursor = 0
            for doc in chunks:
                content = doc.page_content
                pos = locate_chunk(md_content, content, cursor)
                if pos >= 0:
                    cursor = pos + 1
                page_num = page_for_offset(page_starts, page_numbers, pos)
                
                client.upsert(
                    collection_name=target_collection,
                    points=[
                        models.PointStruct(
                            id=str(uuid.uuid4()), 
                            vector={
                                config.DENSE_VECTOR_NAME: dense_model.embed_query(content),
                                config.SPARSE_VECTOR_NAME: list(sparse_model.embed([content]))[0].as_object()
                            },
                            payload={
                                "global_chunk_id": product_offset, # Document Index (Per PDF)
                                "file_chunk_id": offset,          # Sequence Index (Continuous)
                                "chunk": content,
                                "page_number": page_num,
                                "source_file": actual_filename,
                                "legal_act_name": doc.metadata.get("legal_act_name", "General Document"),
                            }
                        )
                    ]
                )
                offset += 1 
            
            product_offset += 1
            load_progress.progress((i + 1) / len(pdf_files))

        except Exception as e:
            st.error(f"Error on {actual_filename}: {e}")

    st.success(f"Ingested into **{target_collection}**. Final Global ID: {product_offset}, Final Chunk ID: {offset}")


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
