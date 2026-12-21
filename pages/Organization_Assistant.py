import streamlit as st

from kanun_mitra import config
from kanun_mitra.db.models import AssistantKind
from kanun_mitra.ui.chat import render_chat_page
from kanun_mitra.ui.components import init_page, queryable_orgs

user_info = init_page("Organization Assistant", page=__file__)

# st.set_page_config(page_title="Organization Assistant", layout="wide")

# with st.sidebar:
#     if st.button("⬅ Back to Dashboard"):
#         st.switch_page("main.py") # or your main dashboard file

# Organizations this user may query: employee -> their one org; admin -> owned orgs; developer -> all
orgs = queryable_orgs(user_info)
if not orgs:
    st.title("💬 Organization Assistant Chat")
    st.warning("You are not linked to any active organization yet. Ask a developer to assign you.")
    st.stop()

if len(orgs) == 1:
    org = orgs[0]
else:
    names = {o["id"]: o["name"] for o in orgs}
    selected = st.selectbox("Organization", options=list(names), format_func=names.get, key="org_assistant_org")
    org = {"id": selected, "name": names[selected]}

render_chat_page(
    user_info,
    title=f"💬 Organization Assistant Chat · {org['name']}",
    info="Ask questions based on the ingested organization documents.",
    collection_name=config.ORGANIZATION_COLLECTION_NAME,
    session_key="organization_messages",
    input_placeholder="Ask an organization's question...",
    spinner_text="Analyzing context...",
    assistant=AssistantKind.ORGANIZATION,
    organization_id=org["id"],
)
