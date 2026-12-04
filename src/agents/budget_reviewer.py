"""Budget Reviewer agent (CrewAI + RAG) verifying proposals against cost_catalogue.csv."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.llm_config import get_crewai_llm
from src.rag.retriever import format_citations, retrieve
from src.rag.vector_store import load_cost_catalogue


def _create_budget_reviewer_agent(llm: Optional[Any]):
    """Construct a CrewAI Budget Reviewer Agent with cost-catalogue RAG tools."""
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    from crewai import Agent
    from crewai.tools import tool

    @tool("Lookup Cost Catalogue and Budget Policy")
    def lookup_cost_tool(query: str) -> str:
        """Search cost_catalogue.csv and budget rules with citations."""
        hits = retrieve(query, top_k=4)
        return "\n".join(f"{h['citation']} {h['content']}" for h in hits)

    return Agent(
        role="College Event Budget Reviewer",
        goal=(
            "Audit every proposed event line item against cost_catalogue.csv, enforce the "
            "campus budget limit, detect missing pricing evidence, and recommend cost-saving alternatives."
        ),
        backstory=(
            "You are a meticulous university finance reviewer. You never guess prices: every "
            "cost must match an official catalogue entry, and any unlisted item must be flagged "
            "as missing evidence for faculty escalation."
        ),
        tools=[lookup_cost_tool],
        llm=llm,
        max_iter=3,
        max_execution_time=35,
        verbose=False,
        allow_delegation=False,
    )


def review_budget(state: Dict[str, Any]) -> Dict[str, Any]:
    """Audit requested items against cost_catalogue.csv and budget limit.

    Updates ``state`` with ``budget_report``, ``estimated_cost``, ``budget_approved``,
    ``conflicts``, ``escalation_reasons``, and preserves ``needs_human=True``.
    """
    catalogue = load_cost_catalogue()
    requested_items: Dict[str, int] = dict(state.get("requested_items") or {})
    event_request = dict(state.get("event_request") or {})

    try:
        limit = float(event_request.get("budget_limit") or os.getenv("PROPOSAL_BUDGET_LIMIT", "5000"))
    except (TypeError, ValueError):
        limit = 5000.0

    line_items: List[Dict[str, Any]] = []
    missing_items: List[str] = []
    citation_chunks: List[Dict[str, Any]] = []
    total = 0.0

    for item_name, qty in requested_items.items():
        qty_int = max(1, int(qty))
        entry = catalogue.get(item_name.lower())
        if entry:
            subtotal = qty_int * entry["unit_price"]
            total += subtotal
            line_items.append(
                {
                    "item": entry["item"],
                    "quantity": qty_int,
                    "unit_price": entry["unit_price"],
                    "unit": entry["unit"],
                    "subtotal": subtotal,
                    "citation": entry["citation"],
                }
            )
            citation_chunks.append({"citation": entry["citation"]})
        else:
            missing_items.append(item_name)
            line_items.append(
                {
                    "item": item_name,
                    "quantity": qty_int,
                    "unit_price": None,
                    "unit": "unknown",
                    "subtotal": 0.0,
                    "citation": "[Missing from cost_catalogue.csv]",
                }
            )

    policy_chunks = retrieve("Standard Budget Ceiling USD 5000 Catalogue Grounding", top_k=2)
    citation_chunks.extend(policy_chunks)
    citations = format_citations(citation_chunks)

    conflicts: List[Dict[str, Any]] = [
        c for c in (state.get("conflicts") or []) if c.get("type") not in ("budget", "missing_evidence")
    ]
    escalation_reasons: List[str] = list(state.get("escalation_reasons") or [])

    budget_ok = total <= limit and len(missing_items) == 0

    if missing_items:
        msg = (
            f"Missing pricing evidence in cost_catalogue.csv for: {', '.join(missing_items)} "
            "[event_guidelines.pdf | Page 1 | Section 1: Approval, Lead-Time, and Budget Policy]"
        )
        conflicts.append({"type": "missing_evidence", "message": msg, "items": missing_items})
        if msg not in escalation_reasons:
            escalation_reasons.append(msg)

    if total > limit:
        overage = total - limit
        msg = (
            f"Estimated total USD {total:.2f} exceeds budget ceiling of USD {limit:.2f} by USD {overage:.2f} "
            "[event_guidelines.pdf | Page 1 | Section 1: Approval, Lead-Time, and Budget Policy]"
        )
        conflicts.append(
            {
                "type": "budget",
                "message": msg,
                "estimated_cost": total,
                "budget_limit": limit,
                "overage": overage,
            }
        )

    # Optional CrewAI LLM narrative enrichment when a live LLM is configured
    llm_summary = ""
    llm = get_crewai_llm()
    if llm is not None:
        try:
            from crewai import Crew, Process, Task

            reviewer_agent = _create_budget_reviewer_agent(llm)
            task = Task(
                description=(
                    f"Review the following verified line items against the USD {limit:.2f} ceiling.\n"
                    f"Line items: {line_items}\n"
                    f"Total: USD {total:.2f}\n"
                    f"Missing catalogue items: {missing_items}\n"
                    f"Provide a 2-3 sentence financial assessment with citations {citations}."
                ),
                expected_output="Concise financial assessment citing cost_catalogue.csv and event_guidelines.pdf.",
                agent=reviewer_agent,
            )
            crew = Crew(agents=[reviewer_agent], tasks=[task], process=Process.sequential, verbose=False)
            llm_summary = str(crew.kickoff()).strip()
        except Exception:
            llm_summary = ""

    rows_md = "\n".join(
        f"| {li['item']} | {li['quantity']} | "
        f"{'$' + format(li['unit_price'], '.2f') if li['unit_price'] is not None else 'MISSING'} | "
        f"${li['subtotal']:.2f} | {li['citation']} |"
        for li in line_items
    )

    status_label = "APPROVED (Within Limit)" if budget_ok else "CONFLICT / ESCALATION REQUIRED"
    report = (
        f"### Budget Review ({status_label})\n\n"
        f"| Item | Qty | Unit Price | Subtotal | Citation |\n"
        f"|---|---:|---:|---:|---|\n"
        f"{rows_md}\n\n"
        f"- **Total Estimated Cost:** USD {total:.2f}\n"
        f"- **Budget Limit:** USD {limit:.2f}\n"
        f"- **Missing Evidence Items:** {', '.join(missing_items) if missing_items else 'None'}\n"
        + (f"- **Reviewer Notes:** {llm_summary}\n" if llm_summary else "")
        + f"\n**Citations:** {citations}"
    )

    state["budget_report"] = report
    state["budget_line_items"] = line_items
    state["estimated_cost"] = round(total, 2)
    state["budget_approved"] = budget_ok
    state["conflicts"] = conflicts
    state["escalation_reasons"] = escalation_reasons
    # Never clear needs_human if already True; faculty approval is mandatory
    state["needs_human"] = True
    return state
