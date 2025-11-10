"""
Streamlit UI for the Agentic Web Researcher.

Run locally with:
    streamlit run src/agentico/streamlit_app.py
"""

from __future__ import annotations

import os

import streamlit as st

from agentico.agent import run_agent


def authenticate(username: str, password: str) -> bool:
    expected_user = os.getenv("STREAMLIT_USERNAME", "admin")
    expected_pass = os.getenv("STREAMLIT_PASSWORD", "changeme")
    return username == expected_user and password == expected_pass


def render_login() -> None:
    st.title("🔐 Agentic Web Researcher")
    st.caption("Please sign in to run web research jobs.")
    with st.form("login_form", clear_on_submit=False):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in", type="primary")
        if submitted:
            if authenticate(username.strip(), password):
                st.session_state.authenticated = True
                st.success("Login successful. Loading app…")
                raise st.rerun()
            st.error("Invalid credentials. Please try again.")


def run_streamlit_ui() -> None:
    st.set_page_config(
        page_title="Agentic Web Researcher",
        page_icon="🕸️",
        layout="wide",
    )
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if not st.session_state.authenticated:
        render_login()
        st.stop()
    st.title("🕸️ Agentic Web Researcher")
    st.caption(
        "Plan → search → fetch → chunk → embed → retrieve → answer with optional reflection. "
        "Powered by LangGraph + Databricks Foundation Models."
    )
    with st.sidebar:
        st.header("⚙️ Settings")
        llm_model = st.text_input("Chat model", value="meta-llama-3-1-70b-instruct")
        embed_model = st.text_input("Embedding model", value="bge-large-en-v1.5")
        max_iters = st.slider("Max reflect iterations", min_value=1, max_value=4, value=2)
        if st.button("Log out", use_container_width=True):
            st.session_state.authenticated = False
            raise st.rerun()
    question = st.text_area(
        "Ask anything:",
        value="What are the key differences between ARM and x86 for laptop efficiency?",
        height=120,
    )
    run_clicked = st.button("Run web research", type="primary", use_container_width=True)
    if run_clicked:
        if not question.strip():
            st.warning("Please enter a question to research.")
        else:
            with st.spinner("Running agentic flow…"):
                try:
                    result = run_agent(
                        question=question,
                        model=llm_model.strip() or "meta-llama-3-1-70b-instruct",
                        embed_model=embed_model.strip() or "bge-large-en-v1.5",
                        max_iters=max_iters,
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Agent run failed: {exc}")
                else:
                    st.success(f"Completed in {result.iterations} iteration(s).")
                    st.subheader("Plan")
                    if result.plan:
                        for idx, query in enumerate(result.plan, 1):
                            st.write(f"{idx}. {query}")
                    else:
                        st.write("_Plan not available._")
                    st.subheader("Answer")
                    st.markdown(result.answer or "_No answer returned._")
                    st.subheader("Sources")
                    if result.sources:
                        for idx, url in enumerate(result.sources, 1):
                            st.markdown(f"{idx}. [{url}]({url})")
                    else:
                        st.write("_No sources captured._")
    else:
        st.info(
            "Enter a research question, adjust optional settings in the sidebar, "
            "and click **Run web research** to interrogate the web."
        )


if __name__ == "__main__":  # pragma: no cover
    run_streamlit_ui()
