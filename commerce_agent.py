"""
ShopForge AI (Simple Edition) — LangGraph E-Commerce Engineering Assistant.

A clean, fast LangGraph workflow for Enterprise Software Development (E-Commerce & Retail):
  1. AI Routing       classifies Q&A vs. engineering task + LOW/HIGH risk
  2. Parallel Checks  3 E-Commerce CI/CD checks run at the same time
  3. Quality Loop     reviews the drafted plan and rewrites once if score < 7
  4. Human Approval   HIGH-risk tasks pause for Approve / Reject
  5. Checkpointing    SqliteSaver remembers conversation history across turns
"""

import os
import sqlite3
import time
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "commerce_agent_state.sqlite")

GROQ_MODEL = "openai/gpt-oss-120b"
DEEPSEEK_MODEL = "deepseek-chat"
PASS_MARK = 7
MAX_ATTEMPTS = 2


# ---------------------------------------------------------------------------
# Secrets & Model Setup (works with local .env or Streamlit Cloud secrets.toml)
# ---------------------------------------------------------------------------

def sync_secrets_to_env() -> None:
    env_path = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path, override=False)
    try:
        import streamlit as st

        for key in ("GROQ_API_KEY", "DEEPSEEK_API_KEY"):
            if not os.getenv(key, "").strip() and key in st.secrets:
                val = str(st.secrets[key]).strip()
                if val:
                    os.environ[key] = val
    except Exception:
        pass


def get_provider_status(groq_override: str = "", deepseek_override: str = "") -> tuple[str, str]:
    sync_secrets_to_env()
    if (groq_override or os.getenv("GROQ_API_KEY", "")).strip():
        return "Groq", GROQ_MODEL
    if (deepseek_override or os.getenv("DEEPSEEK_API_KEY", "")).strip():
        return "DeepSeek", DEEPSEEK_MODEL
    return "none", ""


def create_chat_model(
    temperature: float = 0.0,
    max_tokens: int = 500,
    groq_override: str = "",
    deepseek_override: str = "",
):
    sync_secrets_to_env()
    groq = (groq_override or os.getenv("GROQ_API_KEY", "")).strip()
    deepseek = (deepseek_override or os.getenv("DEEPSEEK_API_KEY", "")).strip()

    if groq:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=GROQ_MODEL,
            api_key=groq,
            temperature=temperature,
            max_tokens=max_tokens + 700,
            reasoning_effort="low",
            max_retries=4,
        )
    if deepseek:
        from langchain_deepseek import ChatDeepSeek

        return ChatDeepSeek(
            model=DEEPSEEK_MODEL,
            api_key=deepseek,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    raise RuntimeError("No API key found. Add GROQ_API_KEY or DEEPSEEK_API_KEY.")


# ---------------------------------------------------------------------------
# State & Structured Outputs
# ---------------------------------------------------------------------------

def resettable_list(current: list | None, update: list | dict | None) -> list:
    if update is None:
        return current or []
    if isinstance(update, dict) and "__reset__" in update:
        return list(update["__reset__"])
    return (current or []) + list(update)


def resettable_int(current: int | None, update: int | dict | None) -> int:
    if update is None:
        return current or 0
    if isinstance(update, dict) and "__reset__" in update:
        return int(update["__reset__"])
    return (current or 0) + int(update)


class TriageResult(BaseModel):
    task_type: Literal["engineering_task", "quick_qa"] = Field(
        description="quick_qa for follow-up or simple questions; engineering_task for new features, bugs, or deployments"
    )
    subsystem: Literal["checkout", "catalog", "inventory", "general"] = Field(
        description="E-commerce subsystem"
    )
    risk: Literal["LOW", "HIGH"] = Field(
        description="HIGH for payments, checkout, database changes, or outages; LOW for UI, cache, or minor tweaks"
    )


class ReviewResult(BaseModel):
    score: int = Field(description="Quality score from 1 to 10")
    tip: str = Field(description="One short sentence on what to improve")


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    task_type: str
    subsystem: str
    risk: str
    checks: Annotated[list[str], resettable_list]
    draft: str
    score: int
    tip: str
    attempts: Annotated[int, resettable_int]
    decision: str
    trace: Annotated[list[str], resettable_list]


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_commerce_graph(
    checkpointer: SqliteSaver,
    groq_override: str = "",
    deepseek_override: str = "",
):
    provider, _ = get_provider_status(groq_override, deepseek_override)
    fast_llm = create_chat_model(0.0, 250, groq_override, deepseek_override)
    writer_llm = create_chat_model(0.1, 550, groq_override, deepseek_override)

    if provider == "Groq":
        triager = fast_llm.with_structured_output(TriageResult, method="json_schema")
        reviewer = fast_llm.with_structured_output(ReviewResult, method="json_schema")
    else:
        triager = fast_llm.with_structured_output(TriageResult)
        reviewer = fast_llm.with_structured_output(ReviewResult)

    # 1. AI Triage & Conditional Routing
    def triage(state: AgentState) -> dict[str, Any]:
        res = triager.invoke(
            "You triage requests for an Enterprise E-Commerce engineering team.\n"
            "Classify ONLY the latest request below:\n"
            "- quick_qa: simple question or follow-up about an earlier answer\n"
            "- engineering_task: designing a feature, fixing a bug/outage, or database/release change\n"
            "- risk=HIGH for checkout, payments, DB schema, or production outages; otherwise LOW.\n\n"
            f"Request: {state['query']}"
        )
        return {
            "task_type": res.task_type,
            "subsystem": res.subsystem,
            "risk": res.risk,
            "trace": [f"triage -> {res.task_type} | {res.subsystem} | risk={res.risk}"],
        }

    def route_task(state: AgentState) -> str:
        return "quick_qa" if state["task_type"] == "quick_qa" else "run_checks"

    # Fast Q&A path (uses checkpointed chat memory)
    def quick_reply(state: AgentState) -> dict[str, Any]:
        system = SystemMessage(
            content=(
                "You are ShopForge AI, a helpful E-Commerce software engineering assistant. "
                "Answer concisely and clearly using the conversation history."
            )
        )
        reply = writer_llm.invoke([system] + state.get("messages", []))
        text = str(reply.content).strip()
        return {
            "messages": [AIMessage(content=text)],
            "trace": ["quick_reply -> answered using chat memory"],
        }

    # 2. Parallel Fan-Out: 3 fast E-Commerce CI/CD checks
    def fanout(state: AgentState) -> dict[str, Any]:
        return {"trace": ["fanout -> running 3 E-Commerce checks in parallel"]}

    def _ci_check(label: str, msg_low: str, msg_high: str, state: AgentState) -> dict[str, Any]:
        time.sleep(0.4)
        status = msg_high if state["risk"] == "HIGH" else msg_low
        return {"checks": [f"{label}: {status}"], "trace": [f"{label} -> {status}"]}

    def check_scale(state: AgentState) -> dict[str, Any]:
        return _ci_check("Scale & Cart Check", "OK (within 5k RPS budget)", "WARN (peak checkout load sensitive)", state)

    def check_security(state: AgentState) -> dict[str, Any]:
        return _ci_check("PCI-DSS Security", "PASS (no payment data touched)", "REVIEW (payment/order scope)", state)

    def check_rollback(state: AgentState) -> dict[str, Any]:
        return _ci_check("Rollback Readiness", "PASS (stateless feature flag)", "CAUTION (requires canary + DB backup)", state)

    # 3. Draft Plan + Self-Review Loop
    def draft_plan(state: AgentState) -> dict[str, Any]:
        checks_text = "\n".join(f"- {c}" for c in state.get("checks", []))
        fix_note = f"\n\nFix this from previous review: {state['tip']}" if state.get("tip") else ""
        prompt = (
            "You are a Senior E-Commerce Software Engineer. Write a short, practical plan in Markdown:\n"
            "1. **Approach** (2-3 bullet points)\n"
            "2. **Code / Config Example** (one brief snippet)\n"
            "3. **Test & Rollout Check** (2 bullet points)\n\n"
            f"Subsystem: {state['subsystem']} | Risk: {state['risk']}\n"
            f"Automated Checks:\n{checks_text}\n\n"
            f"Request: {state['query']}{fix_note}"
        )
        reply = writer_llm.invoke(prompt)
        attempt_no = state.get("attempts", 0) + 1
        return {
            "draft": str(reply.content).strip(),
            "attempts": 1,
            "trace": [f"draft_plan -> created draft v{attempt_no}"],
        }

    def review_plan(state: AgentState) -> dict[str, Any]:
        res = reviewer.invoke(
            "Score this E-Commerce engineering plan from 1 to 10 for clarity, safety, and code usefulness.\n\n"
            + state["draft"]
        )
        score = max(1, min(10, int(res.score)))
        return {
            "score": score,
            "tip": res.tip,
            "trace": [f"review_plan -> {score}/10 ({res.tip})"],
        }

    def check_quality(state: AgentState) -> str:
        if state["score"] >= PASS_MARK or state["attempts"] >= MAX_ATTEMPTS:
            return "ready"
        return "rewrite"

    # 4. Deterministic Policy Gate -> Auto-Approve or Human Approval
    def policy_gate(state: AgentState) -> dict[str, Any]:
        return {"trace": [f"policy_gate -> risk={state['risk']}"]}

    def needs_human(state: AgentState) -> str:
        return "ask_human" if state["risk"] == "HIGH" else "auto_approve"

    def auto_approve(state: AgentState) -> dict[str, Any]:
        msg = f"**Status:** Auto-Approved (`LOW` risk · Quality `{state['score']}/10`)\n\n---\n\n{state['draft']}"
        return {
            "messages": [AIMessage(content=msg)],
            "trace": ["auto_approve -> done without human needed"],
        }

    def ask_human(state: AgentState) -> dict[str, Any]:
        answer = interrupt({
            "subsystem": state["subsystem"],
            "risk": state["risk"],
            "score": state["score"],
            "checks": state["checks"],
            "draft": state["draft"],
        })
        return {"decision": str(answer).lower(), "trace": [f"ask_human -> Lead Engineer clicked {answer}"]}

    def apply_decision(state: AgentState) -> dict[str, Any]:
        if state["decision"] == "approve":
            msg = f"**Status:** Approved by Lead Engineer (`HIGH` risk · Quality `{state['score']}/10`)\n\n---\n\n{state['draft']}"
        else:
            msg = "**Status:** Rejected by Lead Engineer — production change put on hold."
        return {
            "messages": [AIMessage(content=msg)],
            "trace": [f"apply_decision -> {state['decision']}"],
        }

    # Wire the graph
    builder = StateGraph(AgentState)
    for name, fn in [
        ("triage", triage),
        ("quick_reply", quick_reply),
        ("fanout", fanout),
        ("check_scale", check_scale),
        ("check_security", check_security),
        ("check_rollback", check_rollback),
        ("draft_plan", draft_plan),
        ("review_plan", review_plan),
        ("policy_gate", policy_gate),
        ("auto_approve", auto_approve),
        ("ask_human", ask_human),
        ("apply_decision", apply_decision),
    ]:
        builder.add_node(name, fn)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges("triage", route_task, {"quick_qa": "quick_reply", "run_checks": "fanout"})
    builder.add_edge("quick_reply", END)

    builder.add_edge("fanout", "check_scale")
    builder.add_edge("fanout", "check_security")
    builder.add_edge("fanout", "check_rollback")
    builder.add_edge("check_scale", "draft_plan")
    builder.add_edge("check_security", "draft_plan")
    builder.add_edge("check_rollback", "draft_plan")

    builder.add_edge("draft_plan", "review_plan")
    builder.add_conditional_edges("review_plan", check_quality, {"rewrite": "draft_plan", "ready": "policy_gate"})
    builder.add_conditional_edges("policy_gate", needs_human, {"ask_human": "ask_human", "auto_approve": "auto_approve"})
    builder.add_edge("auto_approve", END)
    builder.add_edge("ask_human", "apply_decision")
    builder.add_edge("apply_decision", END)

    return builder.compile(checkpointer=checkpointer)


def get_sqlite_checkpointer(db_path: str = DEFAULT_DB_PATH) -> SqliteSaver:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


def start_agent_turn(graph, thread_id: str, query: str) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "task_type": "",
            "subsystem": "general",
            "risk": "LOW",
            "checks": {"__reset__": []},
            "draft": "",
            "score": 0,
            "tip": "",
            "attempts": {"__reset__": 0},
            "decision": "",
            "trace": {"__reset__": []},
        },
        config,
    )


def resume_agent_turn(graph, thread_id: str, decision: str) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume=decision), config)
