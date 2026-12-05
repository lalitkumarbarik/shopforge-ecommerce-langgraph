"""
ShopForge AI - LangGraph Backend for Enterprise E-Commerce & Retail Engineering.

Demonstrates every core LangGraph capability in one cohesive domain agent:
1. Multi-turn conversational memory via add_messages + SqliteSaver checkpointing
2. AI conditional routing via structured Pydantic triage
3. Parallel fan-out / fan-in across 3 specialist E-commerce engineering reviewers
4. Self-critique quality loop with bounded revisions
5. Deterministic enterprise CAB risk-policy gate
6. Human-in-the-loop interrupt() & Command(resume=...) supporting Approve, Revise, or Reject
"""

import operator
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

CAB_GMV_THRESHOLD = 10000  # USD/hr revenue exposure threshold requiring CAB sign-off
PASS_MARK = 7
MAX_REVISIONS = 2


# ---------------------------------------------------------------------------
# Secrets & LLM provider configuration (supports .env locally & st.secrets on Cloud)
# ---------------------------------------------------------------------------

def sync_secrets_to_env() -> None:
    """Load .env if present locally, and mirror Streamlit secrets into os.environ."""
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
        # Running outside Streamlit or no secrets.toml present
        pass


def get_provider_status(
    groq_override: str = "",
    deepseek_override: str = "",
) -> tuple[str, str]:
    """Return (provider_name, model_name), or ('none', '') if unconfigured."""
    sync_secrets_to_env()
    groq = (groq_override or os.getenv("GROQ_API_KEY", "")).strip()
    deepseek = (deepseek_override or os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if groq:
        return "Groq", GROQ_MODEL
    if deepseek:
        return "DeepSeek", DEEPSEEK_MODEL
    return "none", ""


def create_chat_model(
    temperature: float = 0.0,
    max_tokens: int = 600,
    groq_override: str = "",
    deepseek_override: str = "",
):
    """Instantiate ChatGroq or ChatDeepSeek without crashing on missing keys."""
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
    raise RuntimeError(
        "No LLM API key found. Add GROQ_API_KEY or DEEPSEEK_API_KEY in .env, "
        ".streamlit/secrets.toml, or the sidebar."
    )


# ---------------------------------------------------------------------------
# Simulated Enterprise E-Commerce & Retail Service Telemetry
# ---------------------------------------------------------------------------

DOMAIN_TELEMETRY: dict[str, dict[str, str]] = {
    "checkout_payments": {
        "services": "checkout-api (v4.18), payment-orchestrator, stripe-webhook-consumer",
        "baseline_slo": "99.95% checkout success, p99 < 450ms, idempotency TTL 24h",
        "infra": "PostgreSQL Primary+2 Read Replicas, Redis Cluster (cart/locks), Kafka order.events",
    },
    "inventory_oms": {
        "services": "inventory-reservation-svc, oms-allocator, warehouse-sync-worker",
        "baseline_slo": "Zero negative stock oversells, allocation p99 < 180ms",
        "infra": "CockroachDB / PostgreSQL partitioned by warehouse_id, Redis Lua atomic stock locks",
    },
    "catalog_search": {
        "services": "product-catalog-svc, search-query-svc, pricing-index-cdc",
        "baseline_slo": "99.99% read availability, search p99 < 120ms, CDN hit rate > 92%",
        "infra": "OpenSearch 3-node cluster, CloudFront CDN, Debezium CDC pipeline",
    },
    "promotions_pricing": {
        "services": "promo-rules-engine, cart-pricing-svc, loyalty-ledger",
        "baseline_slo": "Deterministic rule evaluation < 40ms, zero negative order totals",
        "infra": "Redis rule cache, PostgreSQL ledger, Feature Flags (LaunchDarkly)",
    },
    "fulfillment_returns": {
        "services": "fulfillment-router, carrier-label-svc, rma-refund-worker",
        "baseline_slo": "Webhook ingestion < 2s, refund reconciliation within 15m",
        "infra": "SQS/DLQ queues, carrier API circuit breakers, S3 audit archive",
    },
    "platform_general": {
        "services": "api-gateway, auth-edge, storefront-bff",
        "baseline_slo": "99.95% edge uptime, WAF rate-limiting enabled",
        "infra": "EKS Kubernetes multi-AZ, Envoy ingress, OpenTelemetry + Datadog",
    },
}


# ---------------------------------------------------------------------------
# Custom Reducers (accumulate within a turn, cleanly reset on a new user turn)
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


# ---------------------------------------------------------------------------
# Structured Output Schemas & Graph State
# ---------------------------------------------------------------------------

class TriageAssessment(BaseModel):
    intent: Literal[
        "incident_triage",
        "feature_architecture",
        "release_audit",
        "general_qa",
    ] = Field(
        description=(
            "incident_triage for outages/bugs/latency/payment failures; "
            "feature_architecture for designing a new retail service/feature/API; "
            "release_audit for DB migrations, peak-sale readiness, or deploy reviews; "
            "general_qa for quick questions or simple follow-ups."
        )
    )
    domain_area: Literal[
        "checkout_payments",
        "inventory_oms",
        "catalog_search",
        "promotions_pricing",
        "fulfillment_returns",
        "platform_general",
    ] = Field(description="Primary E-commerce & Retail subsystem involved")
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(
        description="Production blast radius and business risk level"
    )
    estimated_gmv_impact: int = Field(
        description="Estimated hourly revenue/GMV impact in USD as a whole integer (0 if negligible)"
    )
    triage_summary: str = Field(
        description="One concise sentence explaining the classification and risk rating"
    )


class SpecialistAssessment(BaseModel):
    status: Literal["PASS", "WARN", "BLOCK"] = Field(
        description="PASS if safe/ready, WARN if mitigations needed, BLOCK if critical blocker found"
    )
    summary: str = Field(description="One concise executive sentence of the specialist finding")
    key_recommendations: list[str] = Field(
        description="2 to 3 concrete, actionable E-commerce engineering bullet points"
    )


class PlanReview(BaseModel):
    score: int = Field(description="Quality score from 1 to 10")
    feedback: str = Field(
        description="One short sentence on what must be improved (or why it is strong)"
    )


class CommerceAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    intent: str
    domain_area: str
    risk_level: str
    estimated_gmv_impact: int
    triage_summary: str
    parallel_checks: Annotated[list[dict[str, Any]], resettable_list]
    draft_plan: str
    review_score: int
    review_feedback: str
    revisions: Annotated[int, resettable_int]
    requires_cab_approval: bool
    human_decision: str
    human_notes: str
    final_response: str
    trace: Annotated[list[str], resettable_list]


# ---------------------------------------------------------------------------
# Specialist Lenses (used uniformly by the 3 parallel nodes)
# ---------------------------------------------------------------------------

SPECIALIST_SPECS: dict[str, dict[str, str]] = {
    "commerce_scale_check": {
        "label": "Commerce Domain & Scale",
        "focus": (
            "high-concurrency cart/checkout idempotency, inventory oversell prevention "
            "(optimistic locking / Redis atomic reservations), SKU cache invalidation, and flash-sale scaling"
        ),
    },
    "security_pci_check": {
        "label": "Security, PCI-DSS & Fraud",
        "focus": (
            "PCI-DSS tokenization, payment webhook HMAC verification, PII/GDPR protection, "
            "bot/scalper rate-limiting, authorization checks, and OWASP API security"
        ),
    },
    "sre_reliability_check": {
        "label": "SRE, Observability & Rollback",
        "focus": (
            "SLO impact, payment/carrier circuit breakers, Kafka/SQS dead-letter queues, "
            "zero-downtime deployment, feature-flag kill switches, and canary rollback steps"
        ),
    },
}


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def _format_recent_history(messages: list[AnyMessage], limit: int = 6) -> str:
    """Format recent conversation messages for prompt context."""
    recent = messages[-limit:] if messages else []
    lines = []
    for msg in recent:
        role = "Engineer" if isinstance(msg, HumanMessage) else "Copilot"
        content = str(msg.content)
        if len(content) > 500:
            content = content[:500] + "..."
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _structured(llm, schema_cls, provider: str):
    """Bind a Pydantic structured output schema using each provider's strictest mode."""
    if provider == "Groq":
        return llm.with_structured_output(schema_cls, method="json_schema")
    return llm.with_structured_output(schema_cls)


def build_commerce_graph(
    checkpointer: SqliteSaver,
    groq_override: str = "",
    deepseek_override: str = "",
):
    """Compile the full Enterprise E-Commerce LangGraph workflow."""
    provider, _ = get_provider_status(groq_override, deepseek_override)
    fast_llm = create_chat_model(
        temperature=0.0,
        max_tokens=300,
        groq_override=groq_override,
        deepseek_override=deepseek_override,
    )
    architect_llm = create_chat_model(
        temperature=0.1,
        max_tokens=850,
        groq_override=groq_override,
        deepseek_override=deepseek_override,
    )

    triager = _structured(fast_llm, TriageAssessment, provider)
    specialist_model = _structured(fast_llm, SpecialistAssessment, provider)
    reviewer = _structured(fast_llm, PlanReview, provider)

    # --- Node 1: AI Triage & Conditional Router ---
    def triage_router(state: CommerceAgentState) -> dict[str, Any]:
        history = _format_recent_history(state.get("messages", []), limit=4)
        prompt = (
            "You are the Principal Engineering Triage Router for an Enterprise E-Commerce & Retail platform.\n"
            "Classify ONLY the LATEST request below (use recent conversation only for context).\n"
            "Routing rules:\n"
            "- Use 'general_qa' (with LOW risk and 0 GMV impact) when the user asks a clarifying follow-up "
            "question about an earlier answer (e.g., 'What TTL did we use?', 'Explain step 2') or asks a "
            "short conceptual/how-to question without requesting a new full RFC, outage runbook, or release audit.\n"
            "- Use 'incident_triage' only for active production outages, bugs, latency spikes, or payment failures.\n"
            "- Use 'feature_architecture' when asked to design or architect a new service/feature.\n"
            "- Use 'release_audit' when asked to audit a migration, deployment, or peak-sale readiness.\n\n"
            f"Recent conversation:\n{history}\n\n"
            f"Latest request:\n{state['user_query']}"
        )
        res = triager.invoke(prompt)
        return {
            "intent": res.intent,
            "domain_area": res.domain_area,
            "risk_level": res.risk_level,
            "estimated_gmv_impact": max(0, int(res.estimated_gmv_impact)),
            "triage_summary": res.triage_summary,
            "trace": [
                f"triage_router -> intent={res.intent}, domain={res.domain_area}, "
                f"risk={res.risk_level}, gmv=${max(0, int(res.estimated_gmv_impact)):,}/hr"
            ],
        }

    def route_after_triage(state: CommerceAgentState) -> str:
        if state["intent"] == "general_qa":
            return "fast_qa"
        return "deep_workflow"

    # --- Fast Path: Multi-turn Conversational Q&A ---
    def quick_chat_reply(state: CommerceAgentState) -> dict[str, Any]:
        telemetry = DOMAIN_TELEMETRY.get(
            state["domain_area"], DOMAIN_TELEMETRY["platform_general"]
        )
        system = SystemMessage(
            content=(
                "You are ShopForge AI, an Enterprise E-Commerce & Retail Staff Software Engineer copilot. "
                "Answer concisely, accurately, and practically using the conversation history.\n"
                f"Context services ({state['domain_area']}): {telemetry['services']}.\n"
                f"Stack: {telemetry['infra']}."
            )
        )
        reply = architect_llm.invoke([system] + state.get("messages", []))
        text = str(reply.content).strip()
        return {
            "final_response": text,
            "messages": [AIMessage(content=text)],
            "trace": ["quick_chat_reply -> answered via conversational memory"],
        }

    # --- Parallel Fan-Out Hub ---
    def dispatch_specialists(state: CommerceAgentState) -> dict[str, Any]:
        return {"trace": ["dispatch_specialists -> fanning out 3 parallel engineering checks"]}

    def _run_specialist_check(state: CommerceAgentState, spec_key: str) -> dict[str, Any]:
        spec = SPECIALIST_SPECS[spec_key]
        telemetry = DOMAIN_TELEMETRY.get(
            state["domain_area"], DOMAIN_TELEMETRY["platform_general"]
        )
        started = time.time()
        prompt = (
            f"You are the {spec['label']} Specialist for an Enterprise E-Commerce platform.\n"
            f"Focus strictly on: {spec['focus']}.\n"
            f"Workflow intent: {state['intent']} | Subsystem: {state['domain_area']} | "
            f"Risk: {state['risk_level']}\n"
            f"Services: {telemetry['services']}\n"
            f"Baseline SLO: {telemetry['baseline_slo']}\n"
            f"Infrastructure: {telemetry['infra']}\n\n"
            f"Engineering request:\n{state['user_query']}"
        )
        assessment = specialist_model.invoke(prompt)
        elapsed = round(time.time() - started, 2)
        return {
            "parallel_checks": [
                {
                    "agent": spec["label"],
                    "key": spec_key,
                    "status": assessment.status,
                    "summary": assessment.summary,
                    "recommendations": assessment.key_recommendations,
                    "seconds": elapsed,
                }
            ],
            "trace": [f"{spec_key} -> {assessment.status} ({elapsed}s)"],
        }

    def commerce_scale_check(state: CommerceAgentState) -> dict[str, Any]:
        return _run_specialist_check(state, "commerce_scale_check")

    def security_pci_check(state: CommerceAgentState) -> dict[str, Any]:
        return _run_specialist_check(state, "security_pci_check")

    def sre_reliability_check(state: CommerceAgentState) -> dict[str, Any]:
        return _run_specialist_check(state, "sre_reliability_check")

    # --- Synthesis & Code/Runbook Generator (with Loop Support) ---
    def architect_draft(state: CommerceAgentState) -> dict[str, Any]:
        telemetry = DOMAIN_TELEMETRY.get(
            state["domain_area"], DOMAIN_TELEMETRY["platform_general"]
        )
        checks_text = "\n".join(
            f"- **{c['agent']} [{c['status']}]**: {c['summary']}\n  "
            + "; ".join(c["recommendations"])
            for c in state.get("parallel_checks", [])
        )
        revision_num = state.get("revisions", 0) + 1
        feedback_block = ""
        if state.get("human_notes"):
            feedback_block += (
                f"\n\n### Mandatory Human Staff Engineer Feedback to Incorporate:\n"
                f"{state['human_notes']}"
            )
        if state.get("review_feedback") and revision_num > 1:
            feedback_block += (
                f"\n\n### Previous Staff Reviewer Critique (fix this):\n"
                f"{state['review_feedback']}"
            )

        prompt = (
            "You are the Lead E-Commerce Systems Architect. Produce a clear, structured, "
            "production-grade engineering response in Markdown.\n"
            f"Intent: {state['intent']} | Domain: {state['domain_area']} | "
            f"Risk: {state['risk_level']} | GMV Exposure: ${state['estimated_gmv_impact']:,}/hr\n"
            f"Target Services: {telemetry['services']}\n"
            f"Infrastructure: {telemetry['infra']}\n\n"
            f"Original Request:\n{state['user_query']}\n\n"
            f"Parallel Specialist Findings:\n{checks_text}"
            f"{feedback_block}\n\n"
            "Structure your response with:\n"
            "1. **Executive Summary & Root Cause / Architecture Approach**\n"
            "2. **Concrete Implementation / Fix** (include a crisp code, SQL, or config snippet)\n"
            "3. **Security, Scale & Rollback Guardrails** (incorporating the specialist findings)\n"
            "4. **Verification & Rollout Checklist**"
        )
        reply = architect_llm.invoke(prompt)
        return {
            "draft_plan": str(reply.content).strip(),
            "revisions": 1,
            "human_notes": "",
            "trace": [f"architect_draft -> generated draft v{revision_num}"],
        }

    # --- Self-Critique Reviewer & Loop Gate ---
    def staff_reviewer(state: CommerceAgentState) -> dict[str, Any]:
        prompt = (
            "You are a strict Principal Engineer reviewing an E-Commerce engineering plan.\n"
            "Score from 1 to 10 based on: (a) E-commerce edge-case handling (idempotency, oversell, retries), "
            "(b) concrete code/config specificity, (c) security & rollback safety.\n\n"
            f"Request: {state['user_query']}\n\n"
            f"Draft Plan:\n{state['draft_plan']}"
        )
        res = reviewer.invoke(prompt)
        score = max(1, min(10, int(res.score)))
        return {
            "review_score": score,
            "review_feedback": res.feedback,
            "trace": [f"staff_reviewer -> score={score}/10 ({res.feedback})"],
        }

    def review_gate(state: CommerceAgentState) -> str:
        if state["review_score"] >= PASS_MARK:
            return "ready"
        if state["revisions"] >= MAX_REVISIONS:
            return "ready"
        return "rewrite"

    # --- Deterministic Enterprise CAB Policy Gate ---
    def risk_policy_gate(state: CommerceAgentState) -> dict[str, Any]:
        """Deterministic Python policy: AI never auto-approves high-risk production changes."""
        has_blocker = any(
            c.get("status") == "BLOCK" for c in state.get("parallel_checks", [])
        )
        high_risk = state["risk_level"] in ("HIGH", "CRITICAL")
        high_gmv = state["estimated_gmv_impact"] >= CAB_GMV_THRESHOLD
        needs_cab = high_risk or high_gmv or has_blocker
        reason = (
            "CAB approval required (high risk / GMV threshold / specialist blocker)"
            if needs_cab
            else "Eligible for automated approval"
        )
        return {
            "requires_cab_approval": needs_cab,
            "trace": [f"risk_policy_gate -> {reason}"],
        }

    def needs_cab_approval(state: CommerceAgentState) -> str:
        return "cab_approval" if state["requires_cab_approval"] else "auto_finalize"

    # --- Human-in-the-Loop Gate (interrupt + Command resume) ---
    def cab_human_gate(state: CommerceAgentState) -> dict[str, Any]:
        payload = {
            "question": "Change Advisory Board (CAB) Sign-Off Required",
            "intent": state["intent"],
            "domain_area": state["domain_area"],
            "risk_level": state["risk_level"],
            "estimated_gmv_impact": state["estimated_gmv_impact"],
            "review_score": state["review_score"],
            "parallel_checks": state["parallel_checks"],
            "draft_plan": state["draft_plan"],
        }
        response = interrupt(payload)
        if isinstance(response, dict):
            decision = str(response.get("decision", "reject")).lower().strip()
            notes = str(response.get("notes", "")).strip()
        else:
            decision = str(response).lower().strip()
            notes = ""

        return {
            "human_decision": decision,
            "human_notes": notes,
            "trace": [
                f"cab_human_gate -> human decided '{decision}'"
                + (f" with notes: {notes}" if notes else "")
            ],
        }

    def after_cab_human(state: CommerceAgentState) -> str:
        decision = state.get("human_decision", "reject")
        if decision == "approve":
            return "approve"
        if decision == "revise":
            return "revise"
        return "reject"

    # --- Finalize / Escalate Outcomes ---
    def finalize_deliverable(state: CommerceAgentState) -> dict[str, Any]:
        if state.get("requires_cab_approval"):
            badge = (
                f"**CAB Status:** APPROVED by Staff Engineer "
                f"(Quality Score: {state['review_score']}/10, Revisions: {state['revisions']})"
            )
            if state.get("human_notes"):
                badge += f"\n> **Approver Note:** {state['human_notes']}"
        else:
            badge = (
                f"**Policy Status:** AUTO-APPROVED (Risk: {state['risk_level']}, "
                f"Quality Score: {state['review_score']}/10)"
            )

        final_md = f"{badge}\n\n---\n\n{state['draft_plan']}"
        return {
            "final_response": final_md,
            "messages": [AIMessage(content=final_md)],
            "trace": ["finalize_deliverable -> completed and recorded in thread memory"],
        }

    def escalate_hold(state: CommerceAgentState) -> dict[str, Any]:
        notes = state.get("human_notes") or "Rejected during CAB production safety review."
        final_md = (
            f"**CAB Status:** PRODUCTION HOLD / ESCALATED\n\n"
            f"- **Domain:** `{state['domain_area']}` | **Risk:** `{state['risk_level']}` | "
            f"**GMV Exposure:** `${state['estimated_gmv_impact']:,}/hr`\n"
            f"- **Reason:** {notes}\n\n"
            "No production changes were authorized. Please address the hold items and submit a revised request."
        )
        return {
            "final_response": final_md,
            "messages": [AIMessage(content=final_md)],
            "trace": ["escalate_hold -> production freeze issued"],
        }

    # --- Wire the StateGraph ---
    builder = StateGraph(CommerceAgentState)
    builder.add_node("triage_router", triage_router)
    builder.add_node("quick_chat_reply", quick_chat_reply)
    builder.add_node("dispatch_specialists", dispatch_specialists)
    builder.add_node("commerce_scale_check", commerce_scale_check)
    builder.add_node("security_pci_check", security_pci_check)
    builder.add_node("sre_reliability_check", sre_reliability_check)
    builder.add_node("architect_draft", architect_draft)
    builder.add_node("staff_reviewer", staff_reviewer)
    builder.add_node("risk_policy_gate", risk_policy_gate)
    builder.add_node("cab_human_gate", cab_human_gate)
    builder.add_node("finalize_deliverable", finalize_deliverable)
    builder.add_node("escalate_hold", escalate_hold)

    builder.add_edge(START, "triage_router")
    builder.add_conditional_edges(
        "triage_router",
        route_after_triage,
        {"fast_qa": "quick_chat_reply", "deep_workflow": "dispatch_specialists"},
    )
    builder.add_edge("quick_chat_reply", END)

    # Parallel fan-out & fan-in
    builder.add_edge("dispatch_specialists", "commerce_scale_check")
    builder.add_edge("dispatch_specialists", "security_pci_check")
    builder.add_edge("dispatch_specialists", "sre_reliability_check")
    builder.add_edge("commerce_scale_check", "architect_draft")
    builder.add_edge("security_pci_check", "architect_draft")
    builder.add_edge("sre_reliability_check", "architect_draft")

    # Self-critique quality loop
    builder.add_edge("architect_draft", "staff_reviewer")
    builder.add_conditional_edges(
        "staff_reviewer",
        review_gate,
        {"rewrite": "architect_draft", "ready": "risk_policy_gate"},
    )

    # Deterministic policy -> Auto-approve or Human CAB gate
    builder.add_conditional_edges(
        "risk_policy_gate",
        needs_cab_approval,
        {"cab_approval": "cab_human_gate", "auto_finalize": "finalize_deliverable"},
    )
    builder.add_conditional_edges(
        "cab_human_gate",
        after_cab_human,
        {
            "approve": "finalize_deliverable",
            "revise": "architect_draft",
            "reject": "escalate_hold",
        },
    )
    builder.add_edge("finalize_deliverable", END)
    builder.add_edge("escalate_hold", END)

    return builder.compile(checkpointer=checkpointer)


def get_sqlite_checkpointer(db_path: str = DEFAULT_DB_PATH) -> SqliteSaver:
    """Create a thread-safe SqliteSaver checkpointer."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    return SqliteSaver(conn)


def start_agent_turn(graph, thread_id: str, user_query: str) -> dict[str, Any]:
    """Invoke the graph for a new user chat message on the given thread_id."""
    config = {"configurable": {"thread_id": thread_id}}
    initial_input = {
        "messages": [HumanMessage(content=user_query)],
        "user_query": user_query,
        "intent": "",
        "domain_area": "platform_general",
        "risk_level": "LOW",
        "estimated_gmv_impact": 0,
        "triage_summary": "",
        "parallel_checks": {"__reset__": []},
        "draft_plan": "",
        "review_score": 0,
        "review_feedback": "",
        "revisions": {"__reset__": 0},
        "requires_cab_approval": False,
        "human_decision": "",
        "human_notes": "",
        "final_response": "",
        "trace": {"__reset__": []},
    }
    return graph.invoke(initial_input, config)


def resume_agent_turn(
    graph, thread_id: str, decision: str, notes: str = ""
) -> dict[str, Any]:
    """Resume a paused graph at cab_human_gate using Command(resume=...)."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(
        Command(resume={"decision": decision, "notes": notes}), config
    )
