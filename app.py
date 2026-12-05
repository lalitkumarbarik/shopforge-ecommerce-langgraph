"""
ShopForge AI — Enterprise E-Commerce & Retail Engineering Copilot (Streamlit UI).

Run locally:
    uv run streamlit run app.py
"""

import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from commerce_agent import (
    CAB_GMV_THRESHOLD,
    MAX_REVISIONS,
    PASS_MARK,
    build_commerce_graph,
    get_provider_status,
    get_sqlite_checkpointer,
    resume_agent_turn,
    start_agent_turn,
)

st.set_page_config(
    page_title="ShopForge AI | E-Commerce Engineering Copilot",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin: 8px 0 12px 0;
    }
    .badge {
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(128,128,128,0.28);
        background: rgba(128,128,128,0.10);
    }
    .risk-LOW { background: rgba(34,197,94,0.15); color: #22c55e; border-color: rgba(34,197,94,0.35); }
    .risk-MEDIUM { background: rgba(234,179,8,0.15); color: #eab308; border-color: rgba(234,179,8,0.35); }
    .risk-HIGH { background: rgba(249,115,22,0.15); color: #f97316; border-color: rgba(249,115,22,0.35); }
    .risk-CRITICAL { background: rgba(239,68,68,0.18); color: #ef4444; border-color: rgba(239,68,68,0.45); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_checkpointer():
    return get_sqlite_checkpointer()


@st.cache_resource
def get_compiled_graph(groq_override: str, deepseek_override: str):
    return build_commerce_graph(
        checkpointer=get_checkpointer(),
        groq_override=groq_override,
        deepseek_override=deepseek_override,
    )


@st.cache_data(show_spinner=False)
def get_graph_png_bytes(_graph) -> bytes | None:
    try:
        return _graph.get_graph().draw_mermaid_png()
    except Exception:
        return None


for key, default in {
    "threads": ["ticket-ecom-101"],
    "active_thread": "ticket-ecom-101",
    "queued_prompt": "",
    "run_snapshots": {},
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
    st.caption("Enterprise E-Commerce & Retail Engineering Copilot")

    provider, model_name = get_provider_status(
        st.session_state.groq_override,
        st.session_state.deepseek_override,
    )
    if provider != "none":
        st.success(f"**LLM:** {provider} (`{model_name}`)")
    else:
        st.error("No API key detected. Add one below or in `.streamlit/secrets.toml`.")

    with st.expander("🔑 API Key Override (Optional)", expanded=(provider == "none")):
        st.caption("Locally uses `.env`; on Streamlit Cloud uses `st.secrets`.")
        groq_in = st.text_input("GROQ_API_KEY", value=st.session_state.groq_override, type="password")
        deep_in = st.text_input("DEEPSEEK_API_KEY", value=st.session_state.deepseek_override, type="password")
        if groq_in != st.session_state.groq_override or deep_in != st.session_state.deepseek_override:
            st.session_state.groq_override = groq_in.strip()
            st.session_state.deepseek_override = deep_in.strip()
            st.rerun()

    st.divider()
    st.subheader("🎫 Engineering Threads")
    col_new, col_sel = st.columns([1, 2])
    with col_new:
        if st.button("➕ New", width="stretch"):
            new_id = f"ticket-{str(uuid.uuid4())[:6]}"
            st.session_state.threads.insert(0, new_id)
            st.session_state.active_thread = new_id
            st.rerun()
    with col_sel:
        selected = st.selectbox(
            "Active Thread",
            options=st.session_state.threads,
            index=st.session_state.threads.index(st.session_state.active_thread),
            label_visibility="collapsed",
        )
        if selected != st.session_state.active_thread:
            st.session_state.active_thread = selected
            st.rerun()

    st.caption(f"Checkpointed via `SqliteSaver` (`{st.session_state.active_thread}`).")

    st.divider()
    st.subheader("⚡ E-Commerce Test Scenarios")
    scenarios = [
        (
            "🟢 Low-Risk Feature RFC (Auto-Approve)",
            "Design a Redis-backed 'Recently Viewed Products' microservice for our retail "
            "storefront with low production risk and ~$1,500/hr GMV exposure.",
        ),
        (
            "🔴 P1 Checkout Incident (Parallel + CAB Gate)",
            "P1 Incident: Black Friday checkout latency spiked to 8s and Stripe webhook "
            "retries are causing duplicate order confirmations (~$85,000/hr GMV exposure). "
            "Provide an immediate hotfix and remediation runbook.",
        ),
        (
            "🟠 Schema Migration Audit (CAB Gate)",
            "Audit our upcoming zero-downtime PostgreSQL migration adding multi-currency "
            "pricing columns to orders and cart_items before Friday peak traffic "
            "(~$40,000/hr exposure).",
        ),
        (
            "💬 Follow-Up Q&A (Fast Memory Path)",
            "What exact Redis key pattern, eviction policy, and TTL should we use for that?",
        ),
    ]
    for label, prompt_text in scenarios:
        if st.button(label, width="stretch"):
            st.session_state.queued_prompt = prompt_text
            st.rerun()

    st.divider()
    st.subheader("⚙️ Enterprise Policy Rules")
    st.markdown(
        f"- **Auto-Approve:** `< ${CAB_GMV_THRESHOLD:,}/hr` GMV & LOW/MEDIUM risk\n"
        f"- **Quality Pass Mark:** `{PASS_MARK}/10` (up to `{MAX_REVISIONS}` drafts)\n"
        "- **Human CAB Gate:** Required for HIGH/CRITICAL risk or blockers"
    )


# ---------------------------------------------------------------------------
# Main Header & Simple Flow Strip
# ---------------------------------------------------------------------------
st.markdown("## 🛒 ShopForge AI — Enterprise E-Commerce Engineering Copilot")
st.info(
    "**Simple Flow:** ① `Triage` (AI Router) → ② `3 Parallel Specialists` (Scale · PCI Security · SRE) "
    "→ ③ `Draft & Self-Review Loop` → ④ `Auto-Approve` *(low risk)* or `Human CAB Approval` *(high risk)*"
)

if provider == "none":
    st.warning("Configure `GROQ_API_KEY` or `DEEPSEEK_API_KEY` to activate the agent.")
    st.stop()

try:
    graph = get_compiled_graph(
        st.session_state.groq_override,
        st.session_state.deepseek_override,
    )
except Exception as exc:
    st.error(f"Failed to initialize LangGraph agent: {exc}")
    st.stop()


def save_snapshot(thread_id: str, values: dict[str, Any]) -> None:
    st.session_state.run_snapshots[thread_id] = {
        "intent": values.get("intent", ""),
        "domain_area": values.get("domain_area", ""),
        "risk_level": values.get("risk_level", ""),
        "estimated_gmv_impact": values.get("estimated_gmv_impact", 0),
        "triage_summary": values.get("triage_summary", ""),
        "parallel_checks": values.get("parallel_checks", []),
        "review_score": values.get("review_score", 0),
        "revisions": values.get("revisions", 0),
        "trace": values.get("trace", []),
    }


def render_telemetry_panel(snap: dict[str, Any]) -> None:
    if not snap or not snap.get("intent"):
        return

    risk = snap.get("risk_level", "LOW")
    st.markdown(
        f"""
        <div class="badge-row">
            <span class="badge">Intent: {snap.get('intent')}</span>
            <span class="badge">Subsystem: {snap.get('domain_area')}</span>
            <span class="badge risk-{risk}">Risk: {risk}</span>
            <span class="badge">GMV Exposure: ${snap.get('estimated_gmv_impact', 0):,}/hr</span>
            <span class="badge">Quality: {snap.get('review_score', 0)}/10 (v{max(1, snap.get('revisions', 0))})</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    checks = snap.get("parallel_checks", [])
    trace_items = snap.get("trace", [])
    if checks or trace_items:
        with st.expander("🔍 Parallel Specialist Checks & Graph Execution Trace", expanded=False):
            if checks:
                cols = st.columns(len(checks))
                for col, chk in zip(cols, checks):
                    with col:
                        status = chk.get("status", "PASS")
                        icon = {"PASS": "🟢", "WARN": "🟡", "BLOCK": "🔴"}.get(status, "⚪")
                        st.markdown(f"**{icon} {chk['agent']}** (`{status}` · {chk.get('seconds', 0)}s)")
                        st.caption(chk.get("summary", ""))
                        for rec in chk.get("recommendations", []):
                            st.markdown(f"- {rec}")
            if trace_items:
                st.markdown("**LangGraph Execution Trace:**")
                st.code("\n".join(f"• {t}" for t in trace_items), language="text")


# ---------------------------------------------------------------------------
# Read Persistent Checkpointed State
# ---------------------------------------------------------------------------
thread_id = st.session_state.active_thread
snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
state_values = snapshot.values or {}

pending_interrupt = None
if snapshot.tasks:
    for task in snapshot.tasks:
        if getattr(task, "interrupts", None):
            pending_interrupt = task.interrupts[0].value
            break

if state_values and thread_id not in st.session_state.run_snapshots:
    save_snapshot(thread_id, state_values)

with st.expander("🕸️ View Streamlined LangGraph Diagram", expanded=False):
    png_bytes = get_graph_png_bytes(graph)
    if png_bytes:
        st.image(png_bytes, caption="ShopForge AI Streamlined LangGraph", width="content")
    else:
        st.code(graph.get_graph().draw_mermaid(), language="mermaid")

messages = state_values.get("messages", [])
if not messages and not pending_interrupt:
    st.caption("Pick one of the E-Commerce scenarios in the sidebar or type your own engineering request below.")

for msg in messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

if thread_id in st.session_state.run_snapshots and not pending_interrupt:
    render_telemetry_panel(st.session_state.run_snapshots[thread_id])


# ---------------------------------------------------------------------------
# Human-in-the-Loop CAB Approval Card
# ---------------------------------------------------------------------------
if pending_interrupt is not None:
    st.warning(
        f"⏸️ **Workflow Paused at `cab_approval` (`thread_id={thread_id}`)** — "
        "Staff Engineer / CAB sign-off required before authorizing this production change."
    )
    with st.container(border=True):
        st.subheader("🛡️ Change Advisory Board (CAB) Review")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Intent", pending_interrupt.get("intent", "-"))
        c2.metric("Subsystem", pending_interrupt.get("domain_area", "-"))
        c3.metric("Risk Level", pending_interrupt.get("risk_level", "-"))
        c4.metric("GMV Exposure", f"${pending_interrupt.get('estimated_gmv_impact', 0):,}/hr")

        render_telemetry_panel(
            {
                "intent": pending_interrupt.get("intent", ""),
                "domain_area": pending_interrupt.get("domain_area", ""),
                "risk_level": pending_interrupt.get("risk_level", ""),
                "estimated_gmv_impact": pending_interrupt.get("estimated_gmv_impact", 0),
                "parallel_checks": pending_interrupt.get("parallel_checks", []),
                "review_score": pending_interrupt.get("review_score", 0),
                "revisions": state_values.get("revisions", 1),
                "trace": state_values.get("trace", []),
            }
        )

        with st.expander("📄 Proposed Engineering Plan / Runbook", expanded=True):
            st.markdown(pending_interrupt.get("draft_plan", ""))

        cab_notes = st.text_input(
            "Staff Engineer / CAB Notes (required for Request AI Revision, optional for Approve/Reject)",
            placeholder="e.g., Add a LaunchDarkly kill-switch and 5% canary rollout step",
            key=f"cab_notes_{thread_id}",
        )

        btn_approve, btn_revise, btn_reject = st.columns(3)
        action_chosen = None
        if btn_approve.button("✅ Approve & Authorize", type="primary", width="stretch"):
            action_chosen = "approve"
        if btn_revise.button("🔄 Request AI Revision", width="stretch"):
            action_chosen = "revise"
        if btn_reject.button("🛑 Reject / Freeze Prod", width="stretch"):
            action_chosen = "reject"

        if action_chosen:
            if action_chosen == "revise" and not cab_notes.strip():
                st.error("Please enter revision notes explaining what the AI should update.")
            else:
                with st.spinner(f"Resuming LangGraph from checkpoint with '{action_chosen}'..."):
                    resumed = resume_agent_turn(graph, thread_id, action_chosen, cab_notes.strip())
                    save_snapshot(thread_id, resumed)
                st.rerun()


# ---------------------------------------------------------------------------
# Chat Input
# ---------------------------------------------------------------------------
typed_prompt = st.chat_input(
    "Ask about checkout incidents, inventory scaling, PCI-DSS, or retail architecture..."
    if pending_interrupt is None
    else "Resolve the pending CAB approval card above before sending a new message...",
    disabled=(pending_interrupt is not None),
)

active_prompt = typed_prompt or st.session_state.queued_prompt
if st.session_state.queued_prompt:
    st.session_state.queued_prompt = ""

if active_prompt and pending_interrupt is None:
    with st.chat_message("user"):
        st.markdown(active_prompt)

    with st.spinner("Running LangGraph: Triage → 3 Parallel Checks → Draft & Review..."):
        result = start_agent_turn(graph, thread_id, active_prompt)
        save_snapshot(thread_id, result)

    st.rerun()
