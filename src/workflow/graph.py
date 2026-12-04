"""LangGraph StateGraph routing, conflict resolution, and human-in-the-loop orchestration."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

from src.agents.budget_reviewer import review_budget
from src.agents.event_planner import plan_event
from src.notifications.mailer import send_email, verify_email_receipt
from src.rag.retriever import retrieve
from src.workflow.a2a_client import check_policy
from src.workflow.langgraph_state import WorkflowState

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

STATE_FILE = BASE_DIR / "state.json"
RUNS_DIR = BASE_DIR / "runs"
DECISIONS_LOG = BASE_DIR / "logs" / "decisions_log.json"


class GraphState(TypedDict, total=False):
    run_id: str
    status: str
    event_request: Dict[str, Any]
    selected_venue: Optional[str]
    requested_items: Dict[str, int]
    retrieved_context: List[Dict[str, Any]]
    proposal: Optional[str]
    budget_report: Optional[str]
    budget_line_items: List[Dict[str, Any]]
    estimated_cost: float
    budget_approved: bool
    policy_result: Optional[Dict[str, Any]]
    a2a_exchange: Optional[Dict[str, Any]]
    conflicts: List[Dict[str, Any]]
    conflict_resolution_log: List[str]
    revision_count: int
    max_revisions: int
    needs_human: bool
    escalation_reasons: List[str]
    human_decision: Optional[bool]
    human_notes: str
    email_status: Optional[Dict[str, Any]]
    error: Optional[str]


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def save_state(state: WorkflowState, also_update_active: bool = True) -> None:
    payload = state.model_dump()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(RUNS_DIR / f"{state.run_id}.json", payload)
    if also_update_active:
        _atomic_write_json(STATE_FILE, payload)


def load_state(run_id: Optional[str] = None) -> WorkflowState:
    target = (RUNS_DIR / f"{run_id}.json") if run_id else STATE_FILE
    if target.exists():
        with open(target, "r", encoding="utf-8") as f:
            return WorkflowState(**json.load(f))
    return WorkflowState()


def record_decision_audit(state: WorkflowState) -> None:
    DECISIONS_LOG.parent.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    if DECISIONS_LOG.exists():
        try:
            entries = json.loads(DECISIONS_LOG.read_text(encoding="utf-8"))
        except Exception:
            entries = []
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": state.run_id,
        "title": state.event_request.get("title"),
        "selected_venue": state.selected_venue,
        "attendees": state.event_request.get("attendees"),
        "estimated_cost": state.estimated_cost,
        "status": state.status,
        "human_decision": state.human_decision,
        "human_notes": state.human_notes,
        "revision_count": state.revision_count,
        "conflicts_remaining": [c.get("message") for c in state.conflicts],
        "conflict_resolution_log": state.conflict_resolution_log,
        "escalation_reasons": state.escalation_reasons,
        "a2a_task_id": (state.a2a_exchange or {}).get("task_id"),
        "email_verified": (state.email_status or {}).get("verified", False),
    }
    entries = [e for e in entries if e.get("run_id") != state.run_id]
    entries.append(entry)
    _atomic_write_json(DECISIONS_LOG, entries)


def retrieve_context_node(state: GraphState) -> GraphState:
    req = state.get("event_request") or {}
    query = (
        f"{req.get('title', '')} {req.get('preferred_venue', '')} "
        f"{req.get('attendees', 100)} people guidelines rules cost"
    )
    hits = retrieve(query, top_k=5)
    return {
        "status": "planning",
        "retrieved_context": hits,
    }


def event_planner_node(state: GraphState) -> GraphState:
    updated = plan_event(dict(state))
    return updated


def budget_reviewer_node(state: GraphState) -> GraphState:
    updated = review_budget(dict(state))
    return updated


def policy_check_node(state: GraphState) -> GraphState:
    req = state.get("event_request") or {}
    proposal = state.get("proposal") or ""
    selected_venue = state.get("selected_venue") or req.get("preferred_venue") or ""
    requested_items = dict(state.get("requested_items") or {})

    policy_res = check_policy(
        proposal=proposal,
        event_request=req,
        selected_venue=selected_venue,
        requested_items=requested_items,
    )

    conflicts = [c for c in (state.get("conflicts") or []) if c.get("type") not in ("venue", "policy", "security")]
    escalation_reasons = list(state.get("escalation_reasons") or [])

    for issue in policy_res.get("issues", []):
        conflicts.append(issue)

    for missing in policy_res.get("missing_evidence", []):
        entry = {"type": "missing_evidence", "message": missing}
        conflicts.append(entry)
        if missing not in escalation_reasons:
            escalation_reasons.append(missing)

    a2a_exchange = {
        "agent_name": policy_res.get("a2a_agent_name"),
        "agent_card_url": policy_res.get("a2a_agent_card_url"),
        "rpc_id": policy_res.get("a2a_rpc_id"),
        "task_id": policy_res.get("a2a_task_id"),
        "context_id": policy_res.get("a2a_context_id"),
        "status": policy_res.get("a2a_status"),
        "approved": policy_res.get("approved"),
        "citations": policy_res.get("citations"),
    }

    return {
        "policy_result": policy_res,
        "a2a_exchange": a2a_exchange,
        "conflicts": conflicts,
        "escalation_reasons": escalation_reasons,
        "needs_human": True,
    }


def route_after_policy(state: GraphState) -> str:
    conflicts = state.get("conflicts") or []
    revision_count = int(state.get("revision_count", 0))
    max_revisions = int(state.get("max_revisions", 2))

    resolvable_types = {"budget", "venue", "security"}
    has_resolvable = any(c.get("type") in resolvable_types for c in conflicts)

    if has_resolvable and revision_count < max_revisions:
        return "revise_plan"
    return "prepare_human_gate"


def revise_plan_node(state: GraphState) -> GraphState:
    rev = int(state.get("revision_count", 0)) + 1
    log = list(state.get("conflict_resolution_log") or [])
    conflict_msgs = "; ".join(c.get("message", "") for c in (state.get("conflicts") or []))
    log.append(f"Iteration {rev}: Routing conflicts back to Event Planner -> {conflict_msgs}")
    return {
        "revision_count": rev,
        "status": "resolving_conflicts",
        "conflict_resolution_log": log,
    }


def prepare_human_gate_node(state: GraphState) -> GraphState:
    reasons = list(state.get("escalation_reasons") or [])
    mandatory_rule = (
        "Mandatory Faculty Advisor Approval required for all events "
        "[event_guidelines.pdf | Page 1 | Section 1: Approval, Lead-Time, and Budget Policy]."
    )
    if mandatory_rule not in reasons:
        reasons.insert(0, mandatory_rule)

    for c in state.get("conflicts") or []:
        msg = c.get("message", "")
        if msg and msg not in reasons:
            reasons.append(f"Unresolved {c.get('type', 'policy')} conflict: {msg}")

    return {
        "status": "awaiting_human",
        "needs_human": True,
        "escalation_reasons": reasons,
    }


def build_planning_graph():
    """Compile the LangGraph StateGraph for planning, review, and conflict resolution."""
    builder = StateGraph(GraphState)
    builder.add_node("retrieve_context", retrieve_context_node)
    builder.add_node("event_planner", event_planner_node)
    builder.add_node("budget_reviewer", budget_reviewer_node)
    builder.add_node("policy_check", policy_check_node)
    builder.add_node("revise_plan", revise_plan_node)
    builder.add_node("prepare_human_gate", prepare_human_gate_node)

    builder.add_edge(START, "retrieve_context")
    builder.add_edge("retrieve_context", "event_planner")
    builder.add_edge("event_planner", "budget_reviewer")
    builder.add_edge("budget_reviewer", "policy_check")
    builder.add_conditional_edges(
        "policy_check",
        route_after_policy,
        {
            "revise_plan": "revise_plan",
            "prepare_human_gate": "prepare_human_gate",
        },
    )
    builder.add_edge("revise_plan", "event_planner")
    builder.add_edge("prepare_human_gate", END)
    return builder.compile()


def route_human_decision(state: GraphState) -> str:
    if state.get("human_decision") is True:
        return "finalize_approved"
    return "finalize_rejected"


def finalize_approved_node(state: GraphState) -> GraphState:
    policy_res = state.get("policy_result") or {}
    req = state.get("event_request") or {}
    run_id = state.get("run_id", "run")
    title = req.get("title", "College Event")
    recipient = req.get("requester_email") or os.getenv("EMAIL_TO") or os.getenv("SMTP_USER")

    body_md = (
        f"# Faculty-Approved College Event Proposal\n\n"
        f"**Run ID:** `{run_id}`  \n"
        f"**Status:** APPROVED BY FACULTY  \n"
        f"**Faculty Notes:** {state.get('human_notes') or 'Approved as submitted.'}\n\n"
        f"---\n\n"
        f"{state.get('proposal') or ''}\n\n"
        f"---\n\n"
        f"{state.get('budget_report') or ''}\n\n"
        f"---\n\n"
        f"### A2A Policy Compliance Summary\n"
        f"- **A2A Task ID:** `{policy_res.get('a2a_task_id', 'n/a')}`\n"
        f"- **Automated Policy Verdict:** {'Passed' if policy_res.get('approved') else 'Approved with Faculty Override'}\n"
        f"- **Issues Flagged:** {', '.join(policy_res.get('issue_messages', [])) or 'None'}\n"
        f"- **Citations:** {policy_res.get('citations', '')}\n"
    )

    subject = f"[Approved Event Proposal] {title} ({run_id})"
    email_info: Dict[str, Any] = {"sent": False, "verified": False}
    try:
        send_res = send_email(subject=subject, body_markdown=body_md, recipient=recipient, run_id=run_id)
        verify_res = verify_email_receipt(
            subject=subject,
            message_id=send_res.get("message_id"),
            run_id=run_id,
        )
        email_info = {**send_res, "verification": verify_res, "verified": bool(verify_res.get("verified"))}
    except Exception as exc:
        email_info = {"sent": False, "verified": False, "error": str(exc)}

    return {
        "status": "completed" if email_info.get("sent") else "approved",
        "email_status": email_info,
    }


def finalize_rejected_node(state: GraphState) -> GraphState:
    return {
        "status": "rejected",
        "email_status": {
            "sent": False,
            "verified": False,
            "reason": "Proposal rejected by faculty approver; no approval email sent.",
        },
    }


def build_decision_graph():
    """Compile the LangGraph StateGraph for executing human approval or rejection."""
    builder = StateGraph(GraphState)
    builder.add_node("finalize_approved", finalize_approved_node)
    builder.add_node("finalize_rejected", finalize_rejected_node)
    builder.add_conditional_edges(
        START,
        route_human_decision,
        {
            "finalize_approved": "finalize_approved",
            "finalize_rejected": "finalize_rejected",
        },
    )
    builder.add_edge("finalize_approved", END)
    builder.add_edge("finalize_rejected", END)
    return builder.compile()


def run_until_human_gate(
    event_request: Optional[Dict[str, Any]] = None,
    run_id: Optional[str] = None,
) -> WorkflowState:
    """Run planning + review + A2A conflict resolution up to the human approval gate."""
    rid = run_id or f"evt-{uuid.uuid4().hex[:8]}"
    initial = WorkflowState(run_id=rid, status="planning")
    if event_request:
        merged = dict(initial.event_request)
        merged.update(event_request)
        initial.event_request = merged
    save_state(initial)

    graph = build_planning_graph()
    final_dict = graph.invoke(initial.model_dump())
    final_state = WorkflowState(**final_dict)
    save_state(final_state)
    record_decision_audit(final_state)
    return final_state


def resume_after_human_decision(
    run_id: str,
    approved: bool,
    human_notes: str = "",
    skip_email: bool = False,
) -> WorkflowState:
    """Apply faculty decision, run decision LangGraph, and persist audit trail."""
    state = load_state(run_id=run_id)
    if state.run_id != run_id and STATE_FILE.exists():
        state = load_state()
    state.human_decision = approved
    state.human_notes = human_notes
    state.status = "approved" if approved else "rejected"

    if skip_email and approved:
        state.email_status = {"sent": False, "verified": False, "reason": "Handled externally (e.g., n8n email node)."}
        save_state(state)
        record_decision_audit(state)
        return state

    decision_graph = build_decision_graph()
    out_dict = decision_graph.invoke(state.model_dump())
    final_state = WorkflowState(**out_dict)
    save_state(final_state)
    record_decision_audit(final_state)
    return final_state


def get_mermaid_diagram() -> str:
    """Return the live Mermaid diagram generated directly from the compiled LangGraph."""
    return build_planning_graph().get_graph().draw_mermaid()
