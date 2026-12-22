"""Reusable chat page used by the Legal and Organization assistants."""
import streamlit as st

from kanun_mitra.rag.graph import run_rag_with_graph
from kanun_mitra.ui.components import get_llm_provider_override

_HIDE_FIRST_NAV_ITEM_CSS = """
    <style>
        [data-testid="stSidebarNav"] ul li:first-child {
            display: none;
        }
    </style>
"""


def render_chat_page(
    user: dict,
    *,
    title: str,
    info: str,
    collection_name: str,
    session_key: str,
    input_placeholder: str,
    spinner_text: str,
) -> None:
    """Render a RAG chat over `collection_name`, with history stored in `st.session_state[session_key]`."""
    st.title(title)
    st.info(info)

    st.markdown(_HIDE_FIRST_NAV_ITEM_CSS, unsafe_allow_html=True)

    if session_key not in st.session_state:
        st.session_state[session_key] = []
    messages = st.session_state[session_key]

    # Display chat history
    for msg in messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_query := st.chat_input(input_placeholder):
        messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            with st.spinner(spinner_text):
                answer, docs, timings, refined_queries = run_rag_with_graph(
                    user_query,
                    messages[:-1],
                    collection_name=collection_name,
                    llm_provider=get_llm_provider_override(user),
                )
                st.markdown(answer)

                with st.expander("Search Transparency"):
                    st.write("**Refined Queries:**", refined_queries)
                    st.json(timings)

                if docs:
                    with st.expander("Source Context"):
                        for d in docs:
                            st.markdown(f"**Page {d['page_number']}** (Score: {d['score']:.2f})")
                            st.caption(d["chunk"])

        messages.append({"role": "assistant", "content": answer})
