"""
ShopForge AI — Enterprise E-Commerce & Retail Engineering Copilot (LangGraph).

Clean, streamlined LangGraph flow keeping every advanced capability:
  1. AI Triage & Conditional Routing (triage -> quick_chat OR 3 parallel specialists)
  2. Parallel Fan-Out / Fan-In (Commerce Scale, PCI-DSS Security, SRE Reliability)
  3. Self-Critique Quality Loop (draft_solution <-> review_solution, bounded revisions)
  4. Deterministic Enterprise CAB Policy + Human-in-the-Loop (Approve / Revise / Reject)
  5. Durable Multi-Turn & Multi-Thread Memory via SqliteSaver
"""

import os
import sqlite3
import tempfile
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
# Secrets & LLM Configuration (works with .env locally & st.secrets on Cloud)
# ---------------------------------------------------------------------------

def sync_secrets_to_env() -> None:
    """Load .env locally if present, and mirror Streamlit secrets into os.environ."""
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


def get_provider_status(
    groq_override: str = "",
    deepseek_override: str = "",
) -> tuple[str, str]:
    """Return (provider_name, model_name), or ('none', '') if unconfigured."""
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
# Enterprise E-Commerce & Retail Service Telemetry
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
        "infra": "PostgreSQL partitioned by warehouse_id, Redis Lua atomic stock locks",
    },
    "catalog_search": {
        "services": "product-catalog-svc, search-query-svc, pricing-index-cdc",
        "baseline_slo": "99.99% read availability, search p99 < 120ms, CDN hit rate > 92%",
        "infra": "OpenSearch 3-node cluster, CloudFront CDN, Debezium CDC pipeline",
    },
    "promotions_pricing": {
        "services": "promo-rules-engine, cart-pricing-svc, loyalty-ledger",
        "baseline_slo": "Deterministic rule evaluation < 40ms, zero negative order totals",
        "infra": "Redis rule cache, PostgreSQL ledger, LaunchDarkly feature flags",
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
# Custom Reducers & Schemas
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


class TriageAssessment(BaseModel):
    intent: Literal[
        "incident_triage",
        "feature_architecture",
        "release_audit",
        "general_qa",
    ] = Field(
        description=(
            "incident_triage for outages/bugs/payment failures; "
            "feature_architecture for designing a new retail service/feature; "
            "release_audit for DB migrations or deployment audits; "
            "general_qa for quick follow-up questions."
        )
    )
    domain_area: Literal[
        "checkout_payments",
        "inventory_oms",
        "catalog_search",
        "promotions_pricing",
        "fulfillment_returns",
        "platform_general",
    ] = Field(description="Primary E-commerce subsystem involved")
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = Field(
        description="Production blast radius and business risk level"
    )
    estimated_gmv_impact: int = Field(
        description="Estimated hourly revenue/GMV exposure in USD as a whole integer"
    )
    triage_summary: str = Field(
        description="One concise sentence explaining the classification and risk rating"
    )


class SpecialistAssessment(BaseModel):
    status: Literal["PASS", "WARN", "BLOCK"] = Field(
        description="PASS if ready, WARN if mitigations needed, BLOCK if critical blocker found"
    )
    summary: str = Field(description="One concise executive sentence of the finding")
    key_recommendations: list[str] = Field(
        description="2 to 3 concrete E-commerce engineering recommendations"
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


SPECIALIST_SPECS: dict[str, dict[str, str]] = {
    "scale_check": {
        "label": "Commerce Domain & Scale",
        "focus": (
            "cart/checkout idempotency, inventory oversell prevention "
            "(optimistic locking / Redis atomic locks), SKU cache invalidation, and flash-sale scaling"
        ),
    },
    "security_check": {
        "label": "Security, PCI-DSS & Fraud",
        "focus": (
            "PCI-DSS tokenization, payment webhook HMAC verification, PII/GDPR protection, "
            "bot/scalper rate limiting, RBAC, and OWASP API security"
        ),
    },
    "sre_check": {
        "label": "SRE, Observability & Rollback",
        "focus": (
            "SLO impact, payment/carrier circuit breakers, Kafka/SQS dead-letter queues, "
            "zero-downtime rollout, feature-flag kill switches, and canary rollback"
        ),
    },
}


def _structured(llm, schema_cls, provider: str):
    if provider == "Groq":
        return llm.with_structured_output(schema_cls, method="json_schema")
    return llm.with_structured_output(schema_cls)


# ---------------------------------------------------------------------------
# Streamlined Graph Builder (10 clean nodes, zero pass-through hubs)
# ---------------------------------------------------------------------------

def build_commerce_graph(
    checkpointer: SqliteSaver,
    groq_override: str = "",
    deepseek_override: str = "",
):
    provider, _ = get_provider_status(groq_override, deepseek_override)
    fast_llm = create_chat_model(0.0, 320, groq_override, deepseek_override)
    architect_llm = create_chat_model(0.1, 950, groq_override, deepseek_override)

    triager = _structured(fast_llm, TriageAssessment, provider)
    specialist_model = _structured(fast_llm, SpecialistAssessment, provider)
    reviewer = _structured(fast_llm, PlanReview, provider)

    # 1. AI Triage & Direct Conditional Fan-Out
    def triage(state: CommerceAgentState) -> dict[str, Any]:
        has_history = len(state.get("messages", [])) > 1
        res = triager.invoke(
            "You are the Principal Engineering Triage Router for an Enterprise E-Commerce & Retail platform.\n"
            "Classify ONLY the request below:\n"
            "- Use 'general_qa' (with risk_level='LOW' and estimated_gmv_impact=0) whenever the user asks a "
            "question ('What...', 'How...', 'Why...', 'Which...', 'Explain...') or a follow-up clarification.\n"
            "- Use 'incident_triage' ONLY when reporting a new active outage, latency spike, or failure.\n"
            "- Use 'feature_architecture' ONLY when asked to design/build a new service or feature RFC.\n"
            "- Use 'release_audit' ONLY when asked to audit a migration, deployment, or peak-sale release.\n\n"
            f"Has prior conversation context: {has_history}\n"
            f"Request:\n{state['user_query']}"
        )
        gmv = max(0, int(res.estimated_gmv_impact))
        return {
            "intent": res.intent,
            "domain_area": res.domain_area,
            "risk_level": res.risk_level,
            "estimated_gmv_impact": gmv,
            "triage_summary": res.triage_summary,
            "trace": [
                f"triage -> intent={res.intent}, domain={res.domain_area}, "
                f"risk={res.risk_level}, gmv=${gmv:,}/hr"
            ],
        }

    def route_from_triage(state: CommerceAgentState) -> str | list[str]:
        if state["intent"] == "general_qa":
            return "quick_chat"
        return ["scale_check", "security_check", "sre_check"]

    # Fast Q&A Path
    def quick_chat(state: CommerceAgentState) -> dict[str, Any]:
        telemetry = DOMAIN_TELEMETRY.get(
            state["domain_area"], DOMAIN_TELEMETRY["platform_general"]
        )
        system = SystemMessage(
            content=(
                "You are ShopForge AI, an Enterprise E-Commerce & Retail Staff Engineer copilot. "
                "Answer clearly and practically using the conversation history.\n"
                f"Context services ({state['domain_area']}): {telemetry['services']}."
            )
        )
        reply = architect_llm.invoke([system] + state.get("messages", []))
        text = str(reply.content).strip()
        return {
            "final_response": text,
            "messages": [AIMessage(content=text)],
            "trace": ["quick_chat -> answered via conversational memory"],
        }

    # 2. Three Parallel Specialist Checks
    def _run_specialist(state: CommerceAgentState, spec_key: str) -> dict[str, Any]:
        spec = SPECIALIST_SPECS[spec_key]
        telemetry = DOMAIN_TELEMETRY.get(
            state["domain_area"], DOMAIN_TELEMETRY["platform_general"]
        )
        started = time.time()
        assessment = specialist_model.invoke(
            f"You are the {spec['label']} Specialist for an Enterprise E-Commerce platform.\n"
            f"Focus strictly on: {spec['focus']}.\n"
            f"Intent: {state['intent']} | Subsystem: {state['domain_area']} | Risk: {state['risk_level']}\n"
            f"Services: {telemetry['services']} | SLO: {telemetry['baseline_slo']}\n"
            f"Infra: {telemetry['infra']}\n\n"
            f"Request:\n{state['user_query']}"
        )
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

    def scale_check(state: CommerceAgentState) -> dict[str, Any]:
        return _run_specialist(state, "scale_check")

    def security_check(state: CommerceAgentState) -> dict[str, Any]:
        return _run_specialist(state, "security_check")

    def sre_check(state: CommerceAgentState) -> dict[str, Any]:
        return _run_specialist(state, "sre_check")

    # 3. Architect Draft & Staff Reviewer Loop (plus deterministic CAB policy check)
    def draft_solution(state: CommerceAgentState) -> dict[str, Any]:
        telemetry = DOMAIN_TELEMETRY.get(
            state["domain_area"], DOMAIN_TELEMETRY["platform_general"]
        )
        checks_text = "\n".join(
            f"- **{c['agent']} [{c['status']}]**: {c['summary']} — "
            + "; ".join(c["recommendations"])
            for c in state.get("parallel_checks", [])
        )
        revision_num = state.get("revisions", 0) + 1
        feedback_block = ""
        if state.get("human_notes"):
            feedback_block += f"\n\n### Mandatory Human CAB Feedback:\n{state['human_notes']}"
        if state.get("review_feedback") and revision_num > 1:
            feedback_block += f"\n\n### Previous Reviewer Critique to Fix:\n{state['review_feedback']}"

        reply = architect_llm.invoke(
            "You are the Lead E-Commerce Systems Architect. Write a sharp, actionable Markdown deliverable.\n"
            f"Intent: {state['intent']} | Domain: {state['domain_area']} | "
            f"Risk: {state['risk_level']} | GMV Exposure: ${state['estimated_gmv_impact']:,}/hr\n"
            f"Services: {telemetry['services']} | Infra: {telemetry['infra']}\n\n"
            f"Request:\n{state['user_query']}\n\n"
            f"Parallel Specialist Findings:\n{checks_text}{feedback_block}\n\n"
            "Include:\n"
            "1. **Executive Summary & Root Cause / Architecture**\n"
            "2. **Concrete Implementation / Hotfix** (include a crisp code, SQL, or config snippet)\n"
            "3. **Security, Scale & Rollback Guardrails**\n"
            "4. **Verification Checklist**"
        )
        return {
            "draft_plan": str(reply.content).strip(),
            "revisions": 1,
            "human_notes": "",
            "trace": [f"draft_solution -> generated draft v{revision_num}"],
        }

    def review_solution(state: CommerceAgentState) -> dict[str, Any]:
        res = reviewer.invoke(
            "You are a strict Principal Engineer reviewing an E-Commerce plan.\n"
            "Score 1 to 10 on edge-case safety (idempotency, oversell), concrete code specificity, "
            "and rollback clarity.\n\n"
            f"Request: {state['user_query']}\n\nDraft:\n{state['draft_plan']}"
        )
        score = max(1, min(10, int(res.score)))
        has_blocker = any(c.get("status") == "BLOCK" for c in state.get("parallel_checks", []))
        needs_cab = (
            state["risk_level"] in ("HIGH", "CRITICAL")
            or state["estimated_gmv_impact"] >= CAB_GMV_THRESHOLD
            or has_blocker
        )
        return {
            "review_score": score,
            "review_feedback": res.feedback,
            "requires_cab_approval": needs_cab,
            "trace": [
                f"review_solution -> score={score}/10 ({res.feedback})",
                f"policy_check -> {'CAB approval required' if needs_cab else 'auto-approve eligible'}",
            ],
        }

    def route_after_review(state: CommerceAgentState) -> str:
        if state["review_score"] < PASS_MARK and state["revisions"] < MAX_REVISIONS:
            return "rewrite"
        if state["requires_cab_approval"]:
            return "cab_approval"
        return "finalize"

    # 4. Human-in-the-Loop CAB Approval (Approve / Revise / Reject)
    def cab_approval(state: CommerceAgentState) -> dict[str, Any]:
        response = interrupt({
            "question": "Change Advisory Board (CAB) Sign-Off Required",
            "intent": state["intent"],
            "domain_area": state["domain_area"],
            "risk_level": state["risk_level"],
            "estimated_gmv_impact": state["estimated_gmv_impact"],
            "review_score": state["review_score"],
            "parallel_checks": state["parallel_checks"],
            "draft_plan": state["draft_plan"],
        })
        if isinstance(response, dict):
            decision = str(response.get("decision", "reject")).lower().strip()
            notes = str(response.get("notes", "")).strip()
        else:
            decision, notes = str(response).lower().strip(), ""

        return {
            "human_decision": decision,
            "human_notes": notes,
            "trace": [
                f"cab_approval -> human chose '{decision}'"
                + (f" ({notes})" if notes else "")
            ],
        }

    def route_after_cab(state: CommerceAgentState) -> str:
        decision = state.get("human_decision", "reject")
        if decision == "approve":
            return "approve"
        if decision == "revise":
            return "revise"
        return "reject"

    # 5. Finalize or Escalate
    def finalize(state: CommerceAgentState) -> dict[str, Any]:
        if state.get("requires_cab_approval"):
            badge = (
                f"**CAB Status:** APPROVED by Staff Engineer "
                f"(Score: {state['review_score']}/10 · Revisions: {state['revisions']})"
            )
            if state.get("human_notes"):
                badge += f"\n> **Approver Note:** {state['human_notes']}"
        else:
            badge = (
                f"**Policy Status:** AUTO-APPROVED "
                f"(Risk: {state['risk_level']} · Score: {state['review_score']}/10)"
            )

        final_md = f"{badge}\n\n---\n\n{state['draft_plan']}"
        return {
            "final_response": final_md,
            "messages": [AIMessage(content=final_md)],
            "trace": ["finalize -> deliverable saved to thread memory"],
        }

    def escalate_hold(state: CommerceAgentState) -> dict[str, Any]:
        notes = state.get("human_notes") or "Rejected during CAB production safety review."
        final_md = (
            f"**CAB Status:** PRODUCTION HOLD / ESCALATED\n\n"
            f"- **Domain:** `{state['domain_area']}` | **Risk:** `{state['risk_level']}` | "
            f"**GMV Exposure:** `${state['estimated_gmv_impact']:,}/hr`\n"
            f"- **Reason:** {notes}\n\n"
            "No production changes were authorized."
        )
        return {
            "final_response": final_md,
            "messages": [AIMessage(content=final_md)],
            "trace": ["escalate_hold -> production freeze issued"],
        }

    # Wire the simplified graph
    builder = StateGraph(CommerceAgentState)
    for name, fn in [
        ("triage", triage),
        ("quick_chat", quick_chat),
        ("scale_check", scale_check),
        ("security_check", security_check),
        ("sre_check", sre_check),
        ("draft_solution", draft_solution),
        ("review_solution", review_solution),
        ("cab_approval", cab_approval),
        ("finalize", finalize),
        ("escalate_hold", escalate_hold),
    ]:
        builder.add_node(name, fn)

    builder.add_edge(START, "triage")
    builder.add_conditional_edges(
        "triage",
        route_from_triage,
        {
            "quick_chat": "quick_chat",
            "scale_check": "scale_check",
            "security_check": "security_check",
            "sre_check": "sre_check",
        },
    )
    builder.add_edge("quick_chat", END)

    builder.add_edge("scale_check", "draft_solution")
    builder.add_edge("security_check", "draft_solution")
    builder.add_edge("sre_check", "draft_solution")

    builder.add_edge("draft_solution", "review_solution")
    builder.add_conditional_edges(
        "review_solution",
        route_after_review,
        {
            "rewrite": "draft_solution",
            "cab_approval": "cab_approval",
            "finalize": "finalize",
        },
    )
    builder.add_conditional_edges(
        "cab_approval",
        route_after_cab,
        {
            "approve": "finalize",
            "revise": "draft_solution",
            "reject": "escalate_hold",
        },
    )
    builder.add_edge("finalize", END)
    builder.add_edge("escalate_hold", END)

    return builder.compile(checkpointer=checkpointer)


def get_sqlite_checkpointer(db_path: str = DEFAULT_DB_PATH) -> SqliteSaver:
    try:
        conn = sqlite3.connect(db_path, check_same_thread=False)
    except sqlite3.OperationalError:
        fallback_path = os.path.join(tempfile.gettempdir(), "commerce_agent_state.sqlite")
        conn = sqlite3.connect(fallback_path, check_same_thread=False)
    return SqliteSaver(conn)


def start_agent_turn(graph, thread_id: str, user_query: str) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(
        {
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
        },
        config,
    )


def resume_agent_turn(
    graph, thread_id: str, decision: str, notes: str = ""
) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(
        Command(resume={"decision": decision, "notes": notes}), config
    )
