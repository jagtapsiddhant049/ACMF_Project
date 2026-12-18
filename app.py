"""Streamlit interface for the Adaptive Context Management Framework."""

from __future__ import annotations

import json
from typing import Any

import streamlit as st

from context_manager import evaluate_context, select_context
from database import Database
from llm_client import api_key_configured, diagnose_api, generate_response


st.set_page_config(
    page_title="Adaptive Context Management Framework",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>


    /* ===== GLOBAL TEXT VISIBILITY FIX ===== */

    /* Main page headings and descriptions */
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] small {
        color: #202a27 !important;
    }

    /* Sidebar text */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small,
    [data-testid="stSidebar"] div {
        color: #202a27 !important;
    }

    /* Sidebar background */
    [data-testid="stSidebar"] section,
    [data-testid="stSidebar"] > div {
        background-color: #e8eee8 !important;
    }

    /* Sidebar buttons: recent chats and New chat */
    [data-testid="stSidebar"] button {
        background-color: #ffffff !important;
        color: #202a27 !important;
        border: 1px solid #cbd5ce !important;
    }

    [data-testid="stSidebar"] button p,
    [data-testid="stSidebar"] button span {
        color: #202a27 !important;
    }

    /* Preserve the red primary button */
    [data-testid="stSidebar"] button[kind="primary"] {
        background-color: #ff4b4b !important;
        color: #ffffff !important;
    }

    [data-testid="stSidebar"] button[kind="primary"] p,
    [data-testid="stSidebar"] button[kind="primary"] span {
        color: #ffffff !important;
    }

    /* Chat message text */
    [data-testid="stChatMessage"],
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] strong {
        color: #202a27 !important;
    }

    /* Chat input and placeholder */
    [data-testid="stChatInput"] textarea {
        background-color: #ffffff !important;
        color: #202a27 !important;
        -webkit-text-fill-color: #202a27 !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #66736e !important;
        -webkit-text-fill-color: #66736e !important;
    }

    /* Context Used expander */
    [data-testid="stExpander"],
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary span {
        color: #202a27 !important;
        background-color: #f4f6f1 !important;
    }

    /* Captions and status messages */
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #53615b !important;
    }
    
    /* Fix invisible text in the middle/main content area */
    [data-testid="stAppViewContainer"] {
        background-color: #f4f6f1 !important;
        color: #202a27 !important;
    }

    [data-testid="stAppViewContainer"] [data-testid="stVerticalBlock"],
    [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] {
        color: #202a27 !important;
    }

    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stAppViewContainer"] span,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] strong {
        color: #202a27 !important;
    }

    /* Keep chat cards white */
    [data-testid="stChatMessage"] {
        background: #ffffff !important;
        color: #202a27 !important;
    }

    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] span,
    [data-testid="stChatMessage"] li {
        color: #202a27 !important;
    }



    </style>
    """,
    unsafe_allow_html=True,
)


def _show_context_report(report: dict[str, Any]) -> None:
    selected = report.get("selected", [])
    excluded = report.get("excluded", [])
    st.caption(
        f"Intent: {report.get('intent', 'general')}  ·  "
        f"Context: {report.get('used_tokens', 0)} / {report.get('budget_tokens', 0)} tokens"
    )
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Selected context ({len(selected)})**")
        if selected:
            for memory in selected:
                source = (
                    "recent conversation"
                    if memory.get("source") == "conversation"
                    else "persistent memory"
                )
                st.markdown(
                    f"- {memory['content']}  "
                    f"\n  _{source} · score {memory['score']:.2f} · "
                    f"relevance {memory['relevance']:.2f}_"
                )
        else:
            st.caption("No context fit this query and budget.")

    with right:
        st.markdown(f"**Excluded context ({len(excluded)})**")
        if excluded:
            for memory in excluded:
                st.markdown(f"- {memory['content']}  \n  _{memory['reason']}_")
        else:
            st.caption("No other memories were available.")

    comparison = report.get("comparison")
    if comparison:
        st.markdown("**Adaptive context vs. full history**")
        st.dataframe(
            [
                {
                    "Strategy": "Adaptive context",
                    "Size (approx. tokens)": comparison["adaptive_tokens"],
                    "Relevance": f"{comparison['adaptive_relevance']:.2f}",
                },
                {
                    "Strategy": "Full history",
                    "Size (approx. tokens)": comparison["full_history_tokens"],
                    "Relevance": f"{comparison['full_history_relevance']:.2f}",
                },
            ],
            hide_index=True,
            width="stretch",
        )


def _decode_metadata(raw_metadata: Any) -> dict[str, Any]:
    if not raw_metadata:
        return {}
    if isinstance(raw_metadata, dict):
        return raw_metadata
    try:
        parsed = json.loads(raw_metadata)
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def main() -> None:
    try:
        database = Database.from_environment()
        database.initialize()
    except Exception:
        st.error("Could not connect to or initialize MySQL.")
        st.code(
            "Check that MySQL Server is running and MYSQL_HOST, MYSQL_USER, "
            "MYSQL_PASSWORD, and MYSQL_DATABASE are configured. "
            "Connection details are hidden to protect credentials."
        )
        st.stop()

    with st.sidebar:
        st.markdown('<span class="brand-mark">◉ ACMF</span>', unsafe_allow_html=True)
        st.caption("Adaptive Context Management Framework")
        username = st.text_input("Local profile", value="guest", max_chars=80).strip()
        if not username:
            username = "guest"
        user_id = database.get_or_create_user(username)

        st.divider()
        if st.button("＋  New chat", use_container_width=True, type="primary"):
            st.session_state.active_chat_id = None
            st.rerun()

        sessions = database.list_sessions(user_id)
        st.markdown("**Recent chats**")
        active_chat_id = st.session_state.get("active_chat_id")
        for session in sessions:
            title = session["title"] or "New conversation"
            if st.button(
                title[:34],
                key=f"session_{session['session_id']}",
                use_container_width=True,
                type="secondary" if session["session_id"] != active_chat_id else "primary",
            ):
                st.session_state.active_chat_id = session["session_id"]
                st.rerun()

        st.divider()
        budget = st.slider(
            "Context budget (approx. tokens)",
            min_value=128,
            max_value=2048,
            value=512,
            step=64,
        )

        api_key_available = api_key_configured()
        use_llm = st.checkbox("Use optional LLM API", value=api_key_available)
        if use_llm and not api_key_available:
            st.caption("Set LLM_API_KEY in the project .env file to enable generation.")
        elif use_llm:
            st.markdown(
                '<span class="status-line">API generation enabled</span>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("Local mode · no API key required")

        if st.button(
            "Test Gemini API",
            disabled=not api_key_available,
            use_container_width=True,
        ):
            with st.spinner("Checking Gemini connectivity and model access..."):
                st.session_state.gemini_diagnostics = diagnose_api()

        for diagnostic in st.session_state.get("gemini_diagnostics", []):
            message = f"{diagnostic['name']}: {diagnostic['message']}"
            if diagnostic["ok"]:
                st.success(message)
            else:
                st.error(message)

    st.title("Adaptive Context")
    st.markdown(
        '<p class="subtle">A conversation that brings forward only what matters now.</p>',
        unsafe_allow_html=True,
    )

    active_chat_id = st.session_state.get("active_chat_id")
    if active_chat_id is not None:
        messages = database.get_messages(active_chat_id, user_id)
    else:
        messages = []

    if not messages:
        st.markdown("### What would you like to work through?")
        st.markdown(
            "Try a focused question, or start with a location so the context selector can "
            "keep unrelated details out of the active prompt."
        )
        st.caption("Example: What should I know about the weather for PIN 412213?")

    for message in messages:
        role = message["role"] if message["role"] in {"user", "assistant"} else "assistant"
        with st.chat_message(role):
            st.markdown(message["content"])
            metadata = _decode_metadata(message.get("context_metadata"))
            report = metadata.get("context_report")
            if role == "assistant" and report:
                with st.expander("Context Used"):
                    _show_context_report(report)
            if metadata.get("api_error"):
                st.warning(
                    f"LLM API unavailable; local response shown. {metadata['api_error']}"
                )

    prompt = st.chat_input("Message Adaptive Context")
    if prompt:
        if active_chat_id is None:
            active_chat_id = database.create_session(user_id, prompt[:80])
            st.session_state.active_chat_id = active_chat_id
        database.add_message(active_chat_id, user_id, "user", prompt)
        database.add_memory(user_id, prompt)

        history = database.get_messages(active_chat_id, user_id)
        all_memories = database.get_memories(user_id)
        context = select_context(
            prompt, all_memories, budget, recent_history=history[:-1][-6:]
        )
        comparison = evaluate_context(prompt, context["selected"], history)
        report = {**context, "comparison": comparison}

        api_error = None
        if use_llm and api_key_available:
            response, api_error = generate_response(prompt, context["selected"])
        else:
            response = generate_response(
                prompt, context["selected"], local_only=True
            )[0]

        selected_ids = [
            memory["memory_id"]
            for memory in context["selected"]
            if memory.get("memory_id") is not None
        ]
        database.mark_memories_used(selected_ids)
        metadata = {"context_report": report}
        if api_error:
            metadata["api_error"] = api_error
        database.add_message(
            active_chat_id,
            user_id,
            "assistant",
            response,
            json.dumps(metadata, ensure_ascii=True, default=str),
        )
        st.rerun()


if __name__ == "__main__":
    main()
