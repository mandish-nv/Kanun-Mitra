import logging
import uuid

import streamlit as st

from kanun_mitra import config
from kanun_mitra.db import session_scope
from kanun_mitra.rag.rule_generator import generate_compliant_rules
from kanun_mitra.services import rulebooks as rulebook_svc
from kanun_mitra.ui.components import get_llm_provider_override, init_page, queryable_orgs

user_info = init_page("Rule Generator", page=__file__)
user_id = uuid.UUID(user_info["id"])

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
industry = st.selectbox("Industry", options=list(config.INDUSTRY_MANDATORY_RULES.keys()))
custom_input = st.text_area("Specific Requirements", placeholder="e.g. Remote work policy for devs", height=200)

# Optional: file the rule book under an organization (admin: owned orgs; developer: all)
org_options = {o["id"]: o["name"] for o in queryable_orgs(user_info)}
org_choice = st.selectbox(
    "Organization (optional)",
    options=[None, *org_options],
    format_func=lambda o: "— none —" if o is None else org_options[o],
) if org_options else None

generate_btn = st.button("Generate Rule Book", type="primary", use_container_width=True)

# 1. Logic for generation
if generate_btn:
    if not custom_input:
        st.error("Please enter requirements.")
    else:
        with st.spinner("Generating compliant rules..."):
            gen_meta = {}
            rules, audit, sources = generate_compliant_rules(
                industry, custom_input, llm_provider=get_llm_provider_override(user_info), meta=gen_meta
            )
            # Save successful generations to the user's rule-book history
            if sources and not rules.startswith("Error generating rules"):
                try:
                    with session_scope() as session:
                        rulebook_svc.save_rule_book(
                            session, user_id=user_id, industry=industry, requirements=custom_input,
                            rules_md=rules, audit_md=audit,
                            sources=[{"page_number": s.get("page_number"), "chunk": s.get("chunk"),
                                      "legal_act_name": s.get("legal_act_name")} for s in sources],
                            organization_id=uuid.UUID(org_choice) if org_choice else None,
                            llm_provider=gen_meta.get("llm_provider"),
                        )
                except Exception as e:
                    logging.error(f"Could not save rule book: {e}")
                    st.toast("⚠️ The rule book could not be saved to your history.")
            # Store results in session state to prevent loss on rerun
            st.session_state.generated_rules = {
                "rules": rules,
                "audit": audit,
                "sources": sources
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
    with session_scope() as session:
        books = rulebook_svc.list_rule_books(session, user_id, limit=20)
except Exception as e:
    logging.error(f"Could not load rule books: {e}")
    books = []
    st.caption("Rule-book history is unavailable right now.")

if not books:
    st.caption("No saved rule books yet.")
for book in books:
    label = f"{book.created_at:%Y-%m-%d %H:%M} · {book.industry}" + (f" · {book.organization_name}" if book.organization_name else "")
    cols = st.columns([4, 1])
    cols[0].markdown(f"**{label}**  \n{book.requirements[:120]}")
    if cols[1].button("Open", key=f"open_book_{book.id}"):
        with session_scope() as session:
            st.session_state.generated_rules = rulebook_svc.get_rule_book(session, book.id, user_id)
        st.rerun()
