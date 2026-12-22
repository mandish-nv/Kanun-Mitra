import streamlit as st

from kanun_mitra.ui import api_client
from kanun_mitra.ui.components import api_call, end_session, init_page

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

JOBS_KEY = "_ingest_jobs"  # document ids of this session's uploads, newest first

# ---- Where can this user upload? (developer: legal or any org; admin: owned orgs only) ----
targets = api_call(api_client.get, "/me/ingest-targets")
org_names = {str(o["id"]): o["name"] for o in targets["organizations"]}

LEGAL, ORG = "⚖️ Legal knowledge base", "🏢 Organization"
destinations = ([LEGAL] if targets["legal"] else []) + ([ORG] if org_names else [])
if not destinations:
    st.warning("You don't own any active organization yet, so there is nowhere to upload. Ask a developer to assign one.")
    st.stop()

destination = st.radio("Upload to", destinations, horizontal=True) if len(destinations) > 1 else destinations[0]
if destination == ORG:
    org_id = st.selectbox("Organization", options=list(org_names), format_func=org_names.get)
    form = {"target": "organization", "organization_id": org_id}
    st.caption(f"Documents will only be searchable by members of **{org_names[org_id]}**.")
else:
    form = {"target": "legal"}
    st.caption("Documents will be searchable by every user in the Legal Assistant and Rule Generator.")

uploaded_files = st.file_uploader("Choose a PDF file", type=["pdf"], accept_multiple_files=True)
if uploaded_files:
    if st.button("Process Documents"):
        # The API registers the files and returns immediately; processing continues in the background.
        files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files]
        result = api_call(api_client.request, "POST", "/documents", data=form, files=files)
        jobs = st.session_state.setdefault(JOBS_KEY, [])
        for r in result["files"]:
            if r["status"] == "processing":
                jobs.insert(0, str(r["document_id"]))
                st.session_state["_ingest_pending"] = True
                st.info(f"⏳ {r['filename']}: queued for processing")
            elif r["status"] == "duplicate":
                st.info(f"⏭️ {r['filename']}: skipped ({r['error']})")
            else:
                st.error(f"❌ {r['filename']}: {r['error']}")

_STATUS_ICON = {"processing": "⏳", "ready": "✅", "failed": "❌", "deleted": "🗑️"}


PENDING_KEY = "_ingest_pending"


def _render_jobs():
    jobs = st.session_state.get(JOBS_KEY) or []
    if not jobs:
        return
    st.subheader("This session's uploads")
    pending = False
    for doc_id in jobs[:20]:
        try:
            d = api_client.get(f"/documents/{doc_id}")
        except api_client.SessionExpired:
            end_session()
        except api_client.ApiError as e:
            st.caption(f"{doc_id}: {e.detail}")
            continue
        pending |= d["status"] == "processing"
        detail = (f"{d['chunk_count']} chunks from {d['page_count']} pages" if d["status"] == "ready"
                  else (d["error"] or d["status"]))
        st.markdown(f"{_STATUS_ICON.get(d['status'], '•')} **{d['filename']}**: {detail}")
    if pending:
        st.caption("Processing continues in the background; you can leave this page.")
    was_pending = st.session_state.get(PENDING_KEY, False)
    st.session_state[PENDING_KEY] = pending
    if was_pending and not pending:
        st.rerun()  # everything finished: full rerun stops the auto-refresh timer


# While uploads are processing, only this fragment re-renders (every 3 s), not the whole page.
@st.fragment(run_every=3 if st.session_state.get(PENDING_KEY) else None)
def _jobs_fragment():
    _render_jobs()


_jobs_fragment()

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

