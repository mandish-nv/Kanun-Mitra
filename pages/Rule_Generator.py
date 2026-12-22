from datetime import datetime

import streamlit as st

from kanun_mitra.ui import api_client
from kanun_mitra.ui.components import api_call, get_llm_provider_override, init_page, queryable_orgs

user_info = init_page("Rule Generator", page=__file__)

# st.set_page_config(page_title="Rule Generator", layout="wide")

st.title("⚖️ Intelligent Rule Generator")

st.markdown("""
    <style>
        [data-testid="stSidebarNav"] ul li:first-child {
            display: none;
        }
    </style>
""", unsafe_allow_html=True)

# with st.sidebar:
#     if st.button("⬅ Back to Dashboard"):
#         st.switch_page("main.py") # or your main dashboard file

# Initialize session state for persistence
if "generated_rules" not in st.session_state:
    st.session_state.generated_rules = None

# Using a single column layout or a container to ensure tabs appear below the button
st.header("Parameters")
if "_industries" not in st.session_state:
    st.session_state["_industries"] = api_call(api_client.get, "/meta/industries")
industry = st.selectbox("Industry", options=st.session_state["_industries"])
custom_input = st.text_area("Specific Requirements", placeholder="e.g. Remote work policy for devs", height=200)

# Optional: file the rule book under an organization (admin: owned orgs; developer: all)
org_options = {o["id"]: o["name"] for o in queryable_orgs(user_info)}
org_choice = st.selectbox(
    "Organization (optional)",
    options=[None, *org_options],
    format_func=lambda o: "— none —" if o is None else org_options[o],
) if org_options else None

generate_btn = st.button("Generate Rule Book", type="primary", use_container_width=True)

# 1. Logic for generation (the API retrieves laws, drafts the rule book, audits it and saves it)
if generate_btn:
    if not custom_input:
        st.error("Please enter requirements.")
    else:
        with st.spinner("Generating compliant rules..."):
            book = api_call(api_client.post, "/rulebooks", {
                "industry": industry,
                "requirements": custom_input,
                "organization_id": org_choice,
                "llm_provider": get_llm_provider_override(user_info),
            })
            if not book["saved"]:
                st.toast("⚠️ This result was not saved to your history (no laws found or generation failed).")
            # Store results in session state to prevent loss on rerun
            st.session_state.generated_rules = {
                "rules": book["rules"],
                "audit": book["audit"],
                "sources": book["sources"]
            }

st.divider()

# 2. Display logic (Placed below the button)
if st.session_state.generated_rules:
    res = st.session_state.generated_rules
    
    # Tabs now appear below the generation button in the main flow
    tab1, tab2, tab3 = st.tabs(["📜 Rule Book", "🔍 Compliance Audit", "📚 Sources"])
    
    with tab1:
        st.markdown(res["rules"])
        # Download button will trigger a rerun, but session_state persists the data
        st.download_button(
            label="Download Markdown",
            data=res["rules"],
            file_name="rulebook.md",
            mime="text/markdown"
        )
        
    with tab2:
        st.markdown(res["audit"])
        
    with tab3:
        for s in res["sources"]:
            st.info(f"Page {s['page_number']}: {s['chunk'][:300]}...")

# 3. History of saved rule books
st.divider()
st.subheader("🗂️ My rule books")
try:
    books = api_client.get("/rulebooks")
except api_client.SessionExpired:
    books = api_call(api_client.get, "/rulebooks")  # ends the session cleanly
except api_client.ApiError:
    books = []
    st.caption("Rule-book history is unavailable right now.")

if not books:
    st.caption("No saved rule books yet.")
for book in books:
    created = datetime.fromisoformat(str(book["created_at"]))
    label = f"{created:%Y-%m-%d %H:%M} · {book['industry']}" + (f" · {book['organization_name']}" if book["organization_name"] else "")
    cols = st.columns([4, 1])
    cols[0].markdown(f"**{label}**  \n{book['requirements'][:120]}")
    if cols[1].button("Open", key=f"open_book_{book['id']}"):
        full = api_call(api_client.get, f"/rulebooks/{book['id']}")
        st.session_state.generated_rules = {"rules": full["rules"], "audit": full["audit"], "sources": full["sources"]}
        st.rerun()
