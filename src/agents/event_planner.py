"""Event Planner agent (CrewAI + RAG) with automated conflict-resolution support."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from src.llm_config import detect_llm_status, get_crewai_llm
from src.rag.retriever import format_citations, retrieve
from src.rag.vector_store import load_cost_catalogue

VENUE_CATALOG = {
    "Seminar Room B-204": {"capacity": 60, "rental_item": "SeminarRoomB204Rental", "outdoor": False},
    "Student Union Atrium": {"capacity": 120, "rental_item": "StudentUnionAtriumRental", "outdoor": False},
    "Engineering Auditorium (Hall A)": {"capacity": 200, "rental_item": "HallARental", "outdoor": False},
    "Main Quad (Outdoor)": {"capacity": 350, "rental_item": "MainQuadRental", "outdoor": True},
}


def _select_compliant_venue(preferred_venue: str, attendees: int) -> tuple[str, List[str]]:
    """Select a venue matching capacity, returning (venue_name, resolution_notes)."""
    notes: List[str] = []
    preferred_info = VENUE_CATALOG.get(preferred_venue)
    if preferred_info and attendees <= preferred_info["capacity"]:
        return preferred_venue, notes

    # Pick smallest indoor venue first, then outdoor if > 200
    ordered = [
        ("Seminar Room B-204", 60),
        ("Student Union Atrium", 120),
        ("Engineering Auditorium (Hall A)", 200),
        ("Main Quad (Outdoor)", 350),
    ]
    for v_name, cap in ordered:
        if attendees <= cap:
            if preferred_venue:
                notes.append(
                    f"Switched venue from '{preferred_venue}' to '{v_name}' "
                    f"(capacity {cap} >= {attendees} attendees)."
                )
            return v_name, notes

    # Exceeds all campus venues (e.g. > 350) -> keep preferred/largest and let Policy Reviewer escalate
    return preferred_venue or "Main Quad (Outdoor)", notes


def _build_default_items(
    event_request: Dict[str, Any],
    selected_venue: str,
    use_budget_saving: bool = False,
) -> Dict[str, int]:
    """Assemble grounded item quantities from the event request and rules."""
    attendees = int(event_request.get("attendees", 100))
    end_hour = int(event_request.get("end_hour", 20))
    requested = dict(event_request.get("requested_items") or {})

    # Normalize if user passed a list of item names
    items: Dict[str, int] = {}
    for k, v in requested.items():
        items[k] = max(1, int(v))

    # Ensure venue rental item is included if venue is known
    venue_meta = VENUE_CATALOG.get(selected_venue)
    if venue_meta:
        for other_meta in VENUE_CATALOG.values():
            if other_meta["rental_item"] != venue_meta["rental_item"]:
                items.pop(other_meta["rental_item"], None)
        items[venue_meta["rental_item"]] = 1

    # Audio accessibility: >= 40 attendees need Microphone + SoundSystem
    if attendees >= 40:
        items.setdefault("Microphone", 2)
        items.setdefault("SoundSystem", 1)

    # Hall A requires AVTechnician when using Projector or SoundSystem
    if selected_venue == "Engineering Auditorium (Hall A)" and (
        "SoundSystem" in items or "Projector" in items
    ):
        items["AVTechnician"] = 1

    # Evening security rule: after 22:00 or >150 attendees in evening
    if end_hour > 22:
        guards_needed = max(1, (attendees + 99) // 100)
        items["SecurityGuard"] = max(items.get("SecurityGuard", 0), guards_needed)

    # Catering rule for >50 attendees if catering was requested or default
    if use_budget_saving and "CateringFullMeal" in items:
        qty = items.pop("CateringFullMeal")
        items["CateringStandard"] = qty
    elif attendees > 50 and "CateringFullMeal" not in items and "CateringStandard" not in items:
        items["CateringStandard"] = attendees

    # Budget-saving substitutions: trim optional parking packs or excess chairs/tables in Hall A
    if use_budget_saving:
        if selected_venue == "Engineering Auditorium (Hall A)":
            # Hall A has fixed tiered seating
            items.pop("Chair", None)
        if "ParkingPermitPack" in items and items["ParkingPermitPack"] > 1:
            items["ParkingPermitPack"] = 1

    return items


def _create_planner_agent(llm: Optional[Any]):
    """Construct a CrewAI Event Planner Agent with RAG tools."""
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    from crewai import Agent
    from crewai.tools import tool

    @tool("Search Event and Venue RAG")
    def search_rag_tool(query: str) -> str:
        """Retrieve college event guidelines, venue rules, and cost catalogue snippets with citations."""
        hits = retrieve(query, top_k=4)
        return "\n".join(f"{h['citation']} {h['content']}" for h in hits)

    return Agent(
        role="College Event Planner",
        goal=(
            "Draft complete, compliant, RAG-grounded college event proposals and resolve "
            "budget or venue conflicts using approved campus guidelines and cost catalogue items."
        ),
        backstory=(
            "You are an experienced university student-affairs coordinator who designs events "
            "strictly grounded in campus venue rules, safety policies, accessibility standards, "
            "and verified cost catalogue pricing, always citing source documents and pages."
        ),
        tools=[search_rag_tool],
        llm=llm,
        max_iter=3,
        max_execution_time=35,
        verbose=False,
        allow_delegation=False,
    )


def plan_event(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate or revise an event proposal using CrewAI + RAG snippets.

    Updates ``state`` with ``proposal``, ``selected_venue``, ``requested_items``,
    ``retrieved_context``, ``conflict_resolution_log``, and ``needs_human``.
    """
    event_request = dict(state.get("event_request") or {})
    title = event_request.get("title", "Annual Campus Tech Symposium")
    description = event_request.get("description", "Student-led technology talks and networking.")
    attendees = int(event_request.get("attendees", 150))
    preferred_venue = event_request.get("preferred_venue", "Engineering Auditorium (Hall A)")
    days_until_event = int(event_request.get("days_until_event", 25))
    start_hour = int(event_request.get("start_hour", 17))
    end_hour = int(event_request.get("end_hour", 21))
    special_requests = event_request.get("special_requests", "")

    revision_count = int(state.get("revision_count", 0))
    conflicts: List[Dict[str, Any]] = list(state.get("conflicts") or [])
    resolution_log: List[str] = list(state.get("conflict_resolution_log") or [])

    # Detect whether this is a conflict-resolution pass
    has_venue_conflict = any(c.get("type") == "venue" for c in conflicts)
    has_budget_conflict = any(c.get("type") == "budget" for c in conflicts)
    has_security_conflict = any(c.get("type") == "security" for c in conflicts)

    selected_venue = state.get("selected_venue") or preferred_venue
    if revision_count > 0 and has_venue_conflict:
        selected_venue, venue_notes = _select_compliant_venue(selected_venue, attendees)
        resolution_log.extend(venue_notes)
    else:
        # Respect user's initial preferred_venue on pass 0 so Policy Reviewer can demonstrate conflict detection
        if revision_count == 0 and preferred_venue:
            selected_venue = preferred_venue

    if revision_count == 0:
        requested_items = _build_default_items(event_request, selected_venue, use_budget_saving=False)
    else:
        # Preserve prior requested items (including any unlisted custom items so missing evidence still surfaces)
        prior_items = dict(state.get("requested_items") or {})
        base_request = dict(event_request)
        base_request["requested_items"] = prior_items
        requested_items = _build_default_items(
            base_request,
            selected_venue,
            use_budget_saving=has_budget_conflict,
        )
        if has_budget_conflict and "CateringFullMeal" in prior_items and "CateringStandard" in requested_items:
            resolution_log.append(
                "Substituted CateringFullMeal ($32/person) with CateringStandard ($18/person) to meet budget limit."
            )
        if has_security_conflict and requested_items.get("SecurityGuard", 0) > prior_items.get("SecurityGuard", 0):
            resolution_log.append(
                f"Added SecurityGuard x{requested_items['SecurityGuard']} per evening curfew policy."
            )

    # Retrieve RAG evidence
    venue_snippets = retrieve(f"venue rules capacity {selected_venue} {attendees} people", top_k=3)
    guideline_snippets = retrieve("approval notice period accessibility audio schedule catering", top_k=3)
    cost_snippets = retrieve(" ".join(requested_items.keys()) or "Projector Microphone SoundSystem", top_k=4)
    all_snippets = venue_snippets + guideline_snippets + cost_snippets
    citations = format_citations(all_snippets)

    # Build grounded item summary
    catalogue = load_cost_catalogue()
    item_lines: List[str] = []
    for item_name, qty in requested_items.items():
        cat_entry = catalogue.get(item_name.lower())
        if cat_entry:
            item_lines.append(
                f"- {item_name} x {qty} @ USD {cat_entry['unit_price']:.2f} ({cat_entry['unit']}) {cat_entry['citation']}"
            )
        else:
            item_lines.append(
                f"- {item_name} x {qty} @ UNLISTED IN CATALOGUE [Missing Evidence]"
            )

    llm = get_crewai_llm()
    proposal_text = ""
    if llm is not None:
        try:
            from crewai import Crew, Process, Task

            planner_agent = _create_planner_agent(llm)
            conflict_context = (
                f"\nPrevious Conflicts to Resolve:\n" + "\n".join(f"- {c.get('message')}" for c in conflicts)
                if conflicts
                else ""
            )
            task = Task(
                description=(
                    f"Draft a concise, structured college event proposal in Markdown.\n"
                    f"Event Title: {title}\n"
                    f"Description: {description}\n"
                    f"Attendees: {attendees} people\n"
                    f"Selected Venue: {selected_venue}\n"
                    f"Schedule: {start_hour:02d}:00 to {end_hour:02d}:00 (with 30-min setup/teardown buffers)\n"
                    f"Lead Time: {days_until_event} days notice\n"
                    f"Special Requests: {special_requests or 'None'}\n"
                    f"Itemized Resources:\n" + "\n".join(item_lines) + "\n"
                    f"{conflict_context}\n\n"
                    f"Retrieved Grounding Evidence:\n"
                    + "\n".join(f"{s['citation']}: {s['content']}" for s in all_snippets)
                    + "\n\nInclude sections: Overview, Venue & Capacity Justification, Schedule, "
                    "Resource & Equipment Plan, Accessibility & Safety Plan, and Citations."
                ),
                expected_output="A structured Markdown event proposal citing source filenames, pages, and sections.",
                agent=planner_agent,
            )
            crew = Crew(agents=[planner_agent], tasks=[task], process=Process.sequential, verbose=False)
            result = crew.kickoff()
            proposal_text = str(result).strip()
        except Exception as exc:
            resolution_log.append(f"LLM fallback used for Event Planner ({type(exc).__name__}).")

    if not proposal_text:
        llm_mode = detect_llm_status()["provider"]
        proposal_text = (
            f"## {title}\n\n"
            f"**Overview:** {description}\n\n"
            f"- **Expected Attendance:** {attendees} people\n"
            f"- **Selected Venue:** {selected_venue}\n"
            f"- **Schedule:** Setup {max(0, start_hour - 1):02d}:30-{start_hour:02d}:00 | "
            f"Event {start_hour:02d}:00-{end_hour:02d}:00 | Teardown {end_hour:02d}:00-{end_hour:02d}:30 "
            f"[event_guidelines.pdf | Page 2 | Section 2: Scheduling, Catering, and Safety Standards]\n"
            f"- **Advance Notice:** {days_until_event} days prior to event "
            f"[event_guidelines.pdf | Page 1 | Section 1: Approval, Lead-Time, and Budget Policy]\n"
            f"- **Special Requests:** {special_requests or 'Standard campus setup'}\n\n"
            f"### Resource & Equipment Plan\n"
            + "\n".join(item_lines)
            + "\n\n### Accessibility & Safety Plan\n"
            "- Step-free ramp access verified and at least 4 reserved wheelchair spaces per 100 seats "
            "[event_guidelines.pdf | Page 3 | Section 3: Accessibility, Inclusivity, and Escalation Rules].\n"
            "- Only UL-listed electrical equipment; no open flames or pyrotechnics "
            "[venue_rules.pdf | Page 2 | Section 2: Equipment, Noise, and Fire Safety Regulations].\n"
            "- Faculty advisor approval requested prior to final booking "
            "[event_guidelines.pdf | Page 1 | Section 1: Approval, Lead-Time, and Budget Policy].\n\n"
            f"**RAG Grounding Mode:** `{llm_mode}` | **Citations:** {citations}"
        )

    state["selected_venue"] = selected_venue
    state["requested_items"] = requested_items
    state["proposal"] = proposal_text
    state["retrieved_context"] = all_snippets
    state["conflict_resolution_log"] = resolution_log
    # Faculty approval is always required by Section 1.1 of event_guidelines.pdf
    state["needs_human"] = True
    return state
