import uuid

import streamlit as st

from kanun_mitra.db import session_scope
from kanun_mitra.db.models import DocumentTarget
from kanun_mitra.ingestion.pipeline import ingest_documents_to_qdrant
from kanun_mitra.services import authz
from kanun_mitra.services.authz import IngestTarget
from kanun_mitra.services.errors import PermissionDenied
from kanun_mitra.ui.components import init_page

user_info = init_page("Document Ingestion", page=__file__)

# st.set_page_config(page_title="Document Ingestion")

st.markdown("""
    <style>
        [data-testid="stSidebarNav"] ul li:first-child {
            display: none;
        }
    </style>
""", unsafe_allow_html=True)

st.title("📄 Document Ingestion")
st.write("Upload PDF laws or company documents to add them to the AI knowledge base.")

# with st.sidebar:
#     if st.button("⬅ Back to Dashboard"):
#         st.switch_page("main.py") # or your main dashboard file

# ---- Where can this user upload? (developer: legal or any org; admin: owned orgs only) ----
with session_scope() as session:
    can_legal, orgs = authz.ingest_targets(session, uuid.UUID(user_info["id"]), user_info["role"])
org_names = {str(o.id): o.name for o in orgs}

LEGAL, ORG = "⚖️ Legal knowledge base", "🏢 Organization"
destinations = ([LEGAL] if can_legal else []) + ([ORG] if org_names else [])
if not destinations:
    st.warning("You don't own any active organization yet, so there is nowhere to upload. Ask a developer to assign one.")
    st.stop()

destination = st.radio("Upload to", destinations, horizontal=True) if len(destinations) > 1 else destinations[0]
if destination == ORG:
    org_id = st.selectbox("Organization", options=list(org_names), format_func=org_names.get)
    target = IngestTarget(DocumentTarget.ORGANIZATION, uuid.UUID(org_id))
    st.caption(f"Documents will only be searchable by members of **{org_names[org_id]}**.")
else:
    target = IngestTarget(DocumentTarget.LEGAL)
    st.caption("Documents will be searchable by every user in the Legal Assistant and Rule Generator.")

uploaded_files = st.file_uploader("Choose a PDF file", type=["pdf"],accept_multiple_files=True)
if uploaded_files: 
    if st.button("Process Documents"):
        progress = st.progress(0.0, text="Starting...")
        try:
            # Uploaded files are passed straight through (no temp files), so the
            # original filenames are stored as `source_file`; duplicates are skipped.
            results = ingest_documents_to_qdrant(
                list(uploaded_files),
                target,
                actor=user_info,
                on_progress=lambda frac, msg: progress.progress(min(frac, 1.0), text=msg),
            )
        except PermissionDenied as e:
            st.error(str(e))
            st.stop()
        except Exception as e:
            st.error(f"Ingestion failed: {e}")
            st.stop()

        for r in results:
            if r.status == "ingested":
                st.success(f"✅ {r.filename}: {r.chunks} chunks from {r.pages} pages")
            elif r.status == "duplicate":
                st.info(f"⏭️ {r.filename}: skipped ({r.error})")
            else:
                st.error(f"❌ {r.filename}: {r.error}")

        ingested = sum(r.status == "ingested" for r in results)
        st.success(f"Processed {len(uploaded_files)} files! ({ingested} ingested)")
            
# if uploaded_file:
    
#     if st.button("Start Ingestion", type="primary"):
#         with st.spinner("Processing PDF and creating embeddings..."):
#             with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
#                 tmp.write(uploaded_file.getvalue())
#                 tmp_path = tmp.name
#             try:
#                 ingest_documents_to_qdrant(tmp_path)
#                 st.success("Success! The knowledge base has been updated.")
#             except Exception as e:
#                 st.error(f"Error: {e}")
#             finally:
#                 if os.path.exists(tmp_path):
#                     os.remove(tmp_path)

