"""Streamlit UI for the self-evaluating Groq chatbot with ChatGPT-style history."""

import os
import time
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from streamlit_local_storage import LocalStorage

from agent import generate_chat_title, run_chat_turn
from storage import create_chat, load_chats, save_chats

load_dotenv()

try:
    _secret_groq_key = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    _secret_groq_key = ""
_groq_key = os.getenv("GROQ_API_KEY", "") or _secret_groq_key

st.set_page_config(page_title="Apollo Chat", page_icon="🤖", layout="centered")
local_storage = LocalStorage()

st.markdown(
    """
    <style>
    /* Prevent whole-page horizontal scrolling */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
        overflow-x: hidden !important;
        max-width: 100% !important;
    }

    /* Prevent Streamlit from dimming/blurring older messages while generating */
    [data-stale="true"], .element-container[data-stale="true"] {
        opacity: 1 !important;
        filter: none !important;
    }

    /* Widen the main chat response area */
    [data-testid="stMainBlockContainer"], .block-container {
        max-width: min(980px, 94vw) !important;
    }

    /* Keep response container completely free of vertical scrollbars */
    [data-testid="stChatMessageContent"] {
        overflow: visible !important;
        max-width: 100% !important;
    }
    [data-testid="stChatMessageContent"] table,
    [data-testid="stChatMessageContent"] pre {
        display: block;
        overflow-x: auto !important;
        overflow-y: hidden !important;
        max-width: 100%;
        scrollbar-width: thin;
        scrollbar-color: rgba(130, 130, 130, 0.45) transparent;
    }
    [data-testid="stChatMessageContent"]::-webkit-scrollbar,
    [data-testid="stChatMessageContent"] table::-webkit-scrollbar,
    [data-testid="stChatMessageContent"] pre::-webkit-scrollbar {
        height: 6px;
    }
    [data-testid="stChatMessageContent"]::-webkit-scrollbar-thumb,
    [data-testid="stChatMessageContent"] table::-webkit-scrollbar-thumb,
    [data-testid="stChatMessageContent"] pre::-webkit-scrollbar-thumb {
        background: rgba(130, 130, 130, 0.45);
        border-radius: 999px;
    }
    [data-testid="stChatMessageContent"]::-webkit-scrollbar-track,
    [data-testid="stChatMessageContent"] table::-webkit-scrollbar-track,
    [data-testid="stChatMessageContent"] pre::-webkit-scrollbar-track {
        background: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.dialog("Delete chat?")
def _confirm_delete_dialog(chat_id: str, chat_title: str) -> None:
    """Modal confirmation before deleting a chat."""
    st.write(f"Are you sure you want to delete **{chat_title}**? This cannot be undone.")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Cancel", use_container_width=True):
            st.rerun()
    with col2:
        if st.button("Delete", type="primary", use_container_width=True):
            st.session_state.chats.pop(chat_id, None)
            if not st.session_state.chats:
                fresh = create_chat()
                st.session_state.chats[fresh["id"]] = fresh
            if st.session_state.current_chat_id == chat_id:
                st.session_state.current_chat_id = max(
                    st.session_state.chats,
                    key=lambda c: st.session_state.chats[c].get("updated_at", 0),
                )
            st.session_state["_sync_storage"] = True
            st.rerun()


def _render_trace(trace: dict[str, Any]) -> None:
    """Render the internal analysis, search results, and evaluation loop."""
    analysis = trace.get("analysis", {})
    iterations = trace.get("iterations", [])
    search_results = trace.get("search_results", [])
    metrics = trace.get("metrics", {})

    total_tokens = metrics.get("total_tokens", 0)
    total_elapsed = metrics.get("total_elapsed_s", 0.0)
    mode_label = (
        f"Thought for {total_elapsed}s · Direct Answer ({total_tokens} tok)"
        if analysis.get("simple_direct")
        else f"Thought for {total_elapsed}s · {len(iterations)} loop{'s' if len(iterations) != 1 else ''} ({total_tokens} tok)"
    )
    with st.expander(mode_label, expanded=False):
        st.markdown(f"**Expected Output:** {analysis.get('expected_output', '')}")

        if analysis.get("search_query"):
            st.markdown(f"**Web Search Query:** `{analysis['search_query']}`")
            for item in search_results:
                title = item.get("title", "Result")
                href = item.get("href", "")
                body = item.get("body", "")
                if href:
                    st.markdown(f"- [{title}]({href}): {body}")
                else:
                    st.markdown(f"- **{title}**: {body}")

        for step in iterations:
            status = "Perfect" if step["is_perfect"] else "Refining"
            step_meta = f"{step.get('tokens', 0)} tok, {step.get('elapsed_s', 0.0)}s"
            st.markdown(f"---\n**Loop {step['loop']} ({status} · {step_meta})**")
            st.markdown(f"*Evaluator:* {step['feedback']}")
            if not step["is_perfect"] or len(iterations) > 1:
                st.markdown(f"*Draft:*\n{step['draft']}")


# Initialize persisted chats from browser localStorage
if "chats" not in st.session_state:
    st.session_state.chats = load_chats(local_storage)

if st.session_state.pop("_sync_storage", False):
    save_chats(local_storage, st.session_state.chats)

if not st.session_state.chats:
    new_chat = create_chat()
    st.session_state.chats[new_chat["id"]] = new_chat
    save_chats(local_storage, st.session_state.chats)

if (
    "current_chat_id" not in st.session_state
    or st.session_state.current_chat_id not in st.session_state.chats
):
    latest_id = max(
        st.session_state.chats,
        key=lambda cid: st.session_state.chats[cid].get("updated_at", 0),
    )
    st.session_state.current_chat_id = latest_id


# ChatGPT-style Sidebar
with st.sidebar:
    if st.button("＋ New Chat", type="primary", use_container_width=True):
        new_chat = create_chat()
        st.session_state.chats[new_chat["id"]] = new_chat
        st.session_state.current_chat_id = new_chat["id"]
        save_chats(local_storage, st.session_state.chats)
        st.rerun()

    st.markdown("### Chats")
    sorted_chats = sorted(
        st.session_state.chats.values(),
        key=lambda c: c.get("updated_at", 0),
        reverse=True,
    )
    for chat in sorted_chats:
        cid = chat["id"]
        is_active = cid == st.session_state.current_chat_id
        has_messages = bool(chat.get("messages"))
        col1, col2 = st.columns([0.82, 0.18])
        with col1:
            if st.button(
                chat["title"],
                key=f"select_{cid}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.current_chat_id = cid
                st.rerun()
        with col2:
            if has_messages and st.button("🗑", key=f"del_{cid}", help="Delete chat"):
                _confirm_delete_dialog(cid, chat["title"])

    st.divider()
    with st.expander("⚙️ Settings", expanded=False):
        viewer_api_key = st.text_input(
            "Groq API Key (optional)",
            value="",
            type="password",
            placeholder="Leave empty to use the app's built-in key",
            help="Use your own free-tier Groq key. It is never populated or displayed by this app.",
            key="viewer_api_key_input",
        )
        model = st.selectbox(
            "Generator Model (Fast)",
            options=[
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "openai/gpt-oss-20b",
                "openai/gpt-oss-120b",
            ],
            index=0,
            key="model_select",
        )
        critic_model = st.selectbox(
            "Critic / Evaluator Model",
            options=[
                "llama-3.1-8b-instant",
                "llama-3.3-70b-versatile",
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
            ],
            index=0,
            key="critic_model_select",
        )
        max_loop = st.slider("Max Loops (k)", min_value=1, max_value=5, value=3, key="max_loop_slider")

# Read settings from session_state so they're accessible outside sidebar
viewer_api_key = st.session_state.get("viewer_api_key_input", "").strip()
api_key = viewer_api_key or _groq_key
model = st.session_state.get("model_select", "llama-3.1-8b-instant")
critic_model = st.session_state.get("critic_model_select", "llama-3.1-8b-instant")
max_loop = st.session_state.get("max_loop_slider", 3)


current_chat = st.session_state.chats[st.session_state.current_chat_id]
st.title(current_chat["title"])
st.caption("Self-evaluating Groq chatbot · Analyzes, searches if needed, and refines up to k loops.")

for msg in current_chat["messages"]:
    with st.chat_message(msg["role"]):
        if msg.get("trace"):
            _render_trace(msg["trace"])
        st.markdown(msg["content"], unsafe_allow_html=(msg["role"] == "assistant"))

if prompt := st.chat_input("Ask anything..."):
    if not api_key:
        st.error("Please enter your Groq API key in Settings (or set GROQ_API_KEY in .env).")
        st.stop()

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in current_chat["messages"]
    ]

    # Append user message
    current_chat["messages"].append({"role": "user", "content": prompt})
    current_chat["updated_at"] = time.time()

    # Generate title immediately on first message so sidebar updates right away
    if current_chat["title"] == "New Chat" and len(current_chat["messages"]) == 1:
        current_chat["title"] = generate_chat_title(api_key, model, prompt)

    # Store the pending prompt so we can generate the assistant reply after rerun
    st.session_state["_pending_prompt"] = prompt
    st.session_state["_pending_history"] = history
    save_chats(local_storage, st.session_state.chats)
    st.rerun()

# After rerun: generate assistant response for the pending prompt
if "_pending_prompt" in st.session_state:
    pending_prompt = st.session_state.pop("_pending_prompt")
    pending_history = st.session_state.pop("_pending_history", [])

    # Render all history (user message already saved, renders in the loop above)
    with st.chat_message("assistant"):
        try:
            status_box = st.empty()

            def _on_progress(stage: str, elapsed_s: float) -> None:
                status_box.caption(f"⏳ {stage} ({elapsed_s:.1f}s)")

            answer, trace = run_chat_turn(
                api_key=api_key,
                model=model,
                query=pending_prompt,
                history=pending_history,
                max_loop=max_loop,
                critic_model=critic_model,
                on_progress=_on_progress,
            )
            status_box.empty()
            if trace:
                _render_trace(trace)
            st.markdown(answer, unsafe_allow_html=True)
            current_chat["messages"].append(
                {"role": "assistant", "content": answer, "trace": trace}
            )
            current_chat["updated_at"] = time.time()
            save_chats(local_storage, st.session_state.chats)
        except Exception as exc:
            error_text = str(exc).lower()
            if "invalid_api_key" in error_text or "401" in error_text:
                st.warning("The built-in API key is unavailable. Enter your own Groq API key in Settings.")
            elif "rate_limit" in error_text or "429" in error_text:
                st.warning("Groq is temporarily busy or has reached a usage limit. Please wait briefly and try again.")
            elif "json_validate_failed" in error_text or "failed_generation" in error_text:
                st.warning("The model returned an invalid internal format. Please retry the question.")
            else:
                st.warning("The AI service could not complete this request. Please retry in a moment.")
