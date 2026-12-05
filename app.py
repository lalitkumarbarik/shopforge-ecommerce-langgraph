"""
ShopForge AI (Simple Edition) — Streamlit Chatbot for E-Commerce Engineering.

Run locally:
    uv run streamlit run app.py
"""

import uuid
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from commerce_agent import (
    build_commerce_graph,
    get_provider_status,
    get_sqlite_checkpointer,
    resume_agent_turn,
    start_agent_turn,
)

st.set_page_config(
    page_title="ShopForge AI | E-Commerce Dev Assistant",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource
def get_checkpointer():
    return get_sqlite_checkpointer()


@st.cache_resource
def get_graph(groq_override: str, deepseek_override: str):
    return build_commerce_graph(
        checkpointer=get_checkpointer(),
        groq_override=groq_override,
        deepseek_override=deepseek_override,
    )


@st.cache_data(show_spinner=False)
def get_graph_png(_graph) -> bytes | None:
    try:
        return _graph.get_graph().draw_mermaid_png()
    except Exception:
        return None


# Session state
for key, default in {
    "threads": ["ecom-ticket-1"],
    "active_thread": "ecom-ticket-1",
    "queued_prompt": "",
    "last_trace": {},
    "groq_override": "",
    "deepseek_override": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛒 ShopForge AI")
    st.caption("Simple E-Commerce & Retail Dev Assistant")

    provider, model_name = get_provider_status(
        st.session_state.groq_override, st.session_state.deepseek_override
    )
    if provider != "none":
        st.success(f"Model: **{provider}** (`{model_name}`)")
    else:
        st.error("No API key found. Add one below or in Streamlit Secrets.")

    with st.expander("🔑 API Key (Optional)", expanded=(provider == "none")):
        groq_in = st.text_input("GROQ_API_KEY", value=st.session_state.groq_override, type="password")
        deep_in = st.text_input("DEEPSEEK_API_KEY", value=st.session_state.deepseek_override, type="password")
        if groq_in != st.session_state.groq_override or deep_in != st.session_state.deepseek_override:
            st.session_state.groq_override = groq_in.strip()
            st.session_state.deepseek_override = deep_in.strip()
            st.rerun()

    st.divider()
    st.subheader("🎫 Chat Threads")
    c1, c2 = st.columns([1, 2])
    with c1:
        if st.button("➕ New", width="stretch"):
            tid = f"ecom-{str(uuid.uuid4())[:5]}"
            st.session_state.threads.insert(0, tid)
            st.session_state.active_thread = tid
            st.rerun()
    with c2:
        chosen = st.selectbox(
            "Thread",
            st.session_state.threads,
            index=st.session_state.threads.index(st.session_state.active_thread),
            label_visibility="collapsed",
        )
        if chosen != st.session_state.active_thread:
            st.session_state.active_thread = chosen
            st.rerun()

    st.divider()
    st.subheader("⚡ Try These Examples")
    examples = [
        (
            "🟢 Low-Risk Feature (Auto-Approve)",
            "Add a 'Free Shipping' badge on product cards when cart subtotal is above $50.",
        ),
        (
            "🔴 High-Risk Checkout Fix (Asks Approval)",
            "Update the Stripe checkout webhook and orders database table to prevent duplicate orders during flash sales.",
        ),
        (
            "💬 Follow-Up Question (Chat Memory)",
            "What unit test should we write to verify that change?",
        ),
    ]
    for label, prompt in examples:
        if st.button(label, width="stretch"):
            st.session_state.queued_prompt = prompt
            st.rerun()


# ---------------------------------------------------------------------------
# Main Chat Area
# ---------------------------------------------------------------------------
st.markdown("## 🛒 ShopForge AI — E-Commerce Dev Assistant")
st.caption("LangGraph workflow: AI routing · 3 parallel checks · quality review loop · human approval for high-risk changes")

if provider == "none":
    st.stop()

graph = get_graph(st.session_state.groq_override, st.session_state.deepseek_override)

with st.expander("🕸️ View LangGraph Workflow", expanded=False):
    png = get_graph_png(graph)
    if png:
        st.image(png, width="content")
    else:
        st.code(graph.get_graph().draw_mermaid(), language="mermaid")

thread_id = st.session_state.active_thread
snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
values = snapshot.values or {}

pending = None
if snapshot.tasks:
    for task in snapshot.tasks:
        if getattr(task, "interrupts", None):
            pending = task.interrupts[0].value
            break

messages = values.get("messages", [])
if not messages and not pending:
    st.info("Ask an E-Commerce engineering question below, or click an example in the sidebar.")

for msg in messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# Latest run steps
trace_info = st.session_state.last_trace.get(thread_id) or {
    "checks": values.get("checks", []),
    "trace": values.get("trace", []),
}
if trace_info.get("trace") and not pending:
    with st.expander("🔍 What LangGraph Did (Checks & Steps)", expanded=False):
        if trace_info.get("checks"):
            cols = st.columns(len(trace_info["checks"]))
            for col, chk in zip(cols, trace_info["checks"]):
                col.info(chk)
        st.code("\n".join(f"• {step}" for step in trace_info["trace"]), language="text")

# Human-in-the-loop Approval Box
if pending is not None:
    st.warning("⏸️ **Waiting for Lead Engineer Approval** (`HIGH` risk E-Commerce change)")
    with st.container(border=True):
        st.markdown(f"**Subsystem:** `{pending['subsystem']}` · **Quality Score:** `{pending['score']}/10`")
        if pending.get("checks"):
            st.markdown("**Parallel Checks:** " + " | ".join(pending["checks"]))
        with st.expander("📄 Proposed Plan", expanded=True):
            st.markdown(pending["draft"])

        b1, b2 = st.columns(2)
        choice = None
        if b1.button("✅ Approve", type="primary", width="stretch"):
            choice = "approve"
        if b2.button("🛑 Reject", width="stretch"):
            choice = "reject"

        if choice:
            with st.spinner("Resuming workflow..."):
                res = resume_agent_turn(graph, thread_id, choice)
                st.session_state.last_trace[thread_id] = {
                    "checks": res.get("checks", []),
                    "trace": res.get("trace", []),
                }
            st.rerun()

# Chat input
typed = st.chat_input(
    "Ask about checkout, product catalog, inventory, or releases...",
    disabled=(pending is not None),
)
prompt = typed or st.session_state.queued_prompt
if st.session_state.queued_prompt:
    st.session_state.queued_prompt = ""

if prompt and pending is None:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Running LangGraph..."):
        res = start_agent_turn(graph, thread_id, prompt)
        st.session_state.last_trace[thread_id] = {
            "checks": res.get("checks", []),
            "trace": res.get("trace", []),
        }
    st.rerun()
