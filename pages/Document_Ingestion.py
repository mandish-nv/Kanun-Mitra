import streamlit as st

from kanun_mitra.ingestion.pipeline import ingest_documents_to_qdrant
from kanun_mitra.ui.components import init_page

user_info = init_page("Document Ingestion")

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

uploaded_files = st.file_uploader("Choose a PDF file", type=["pdf"],accept_multiple_files=True)
if uploaded_files: 
    if st.button("Process Documents"):
        with st.spinner("Ingesting documents..."):
            # Pass the user role to the ingestion function
            user_role = user_info.get("role", "user").lower()
            
            # Uploaded files are passed straight through (no temp files), so the
            # original filenames are stored as `source_file` and all files share
            # one continuous chunk-id sequence.
            ingest_documents_to_qdrant(list(uploaded_files), user_role=user_role)

            st.success(f"Processed {len(uploaded_files)} files!")
            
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

