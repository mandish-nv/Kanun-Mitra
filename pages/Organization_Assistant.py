from kanun_mitra import config
from kanun_mitra.ui.chat import render_chat_page
from kanun_mitra.ui.components import init_page

user_info = init_page("Organization Assistant")

# st.set_page_config(page_title="Organization Assistant", layout="wide")

# with st.sidebar:
#     if st.button("⬅ Back to Dashboard"):
#         st.switch_page("main.py") # or your main dashboard file

render_chat_page(
    user_info,
    title="💬 Organization Assistant Chat",
    info="Ask questions based on the ingested organization documents.",
    collection_name=config.ORGANIZATION_COLLECTION_NAME,
    session_key="organization_messages",
    input_placeholder="Ask an organization's question...",
    spinner_text="Analyzing context...",
)
