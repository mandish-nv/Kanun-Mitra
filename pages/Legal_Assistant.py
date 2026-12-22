from kanun_mitra import config
from kanun_mitra.db.models import AssistantKind
from kanun_mitra.ui.chat import render_chat_page
from kanun_mitra.ui.components import init_page

user_info = init_page("Legal Assistant", page=__file__)

# st.set_page_config(page_title="Legal Assistant", layout="wide")

# with st.sidebar:
#     if st.button("⬅ Back to Dashboard"):
#         st.switch_page("main.py") # or your main dashboard file

render_chat_page(
    user_info,
    title="💬 Legal Assistant Chat",
    info="Ask questions based on the ingested legal documents.",
    collection_name=config.COLLECTION_NAME,
    session_key="messages",
    input_placeholder="Ask a legal question...",
    spinner_text="Analyzing legal context...",
    assistant=AssistantKind.LEGAL,
)
