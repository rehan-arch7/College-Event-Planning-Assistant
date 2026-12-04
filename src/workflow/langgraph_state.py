"""Shared Pydantic state schema for the LangGraph event-planning workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class WorkflowState(BaseModel):
    """Shared state persisted and passed across LangGraph nodes, API, and Streamlit UI."""

    run_id: str = Field(default="default-run", description="Unique workflow execution ID.")
    status: str = Field(
        default="pending",
        description="Workflow lifecycle status: pending, planning, awaiting_human, approved, rejected, completed, failed.",
    )
    event_request: Dict[str, Any] = Field(
        default_factory=lambda: {
            "title": "Annual Campus AI Symposium",
            "description": "Student-led AI technical talks, panel discussion, and networking reception.",
            "attendees": 150,
            "preferred_venue": "Engineering Auditorium (Hall A)",
            "days_until_event": 25,
            "start_hour": 17,
            "end_hour": 21,
            "requested_items": {"Projector": 1, "Microphone": 2, "SoundSystem": 1, "CateringStandard": 150},
            "special_requests": "Accessible seating and vegetarian meal options.",
            "requester_email": "",
        },
        description="Structured incoming event planning request.",
    )
    selected_venue: Optional[str] = Field(default=None, description="Currently selected venue.")
    requested_items: Dict[str, int] = Field(default_factory=dict, description="Itemized equipment/catering quantities.")
    retrieved_context: List[Dict[str, Any]] = Field(default_factory=list, description="RAG passages retrieved.")
    proposal: Optional[str] = Field(default=None, description="Generated event proposal markdown.")
    budget_report: Optional[str] = Field(default=None, description="Budget review markdown report.")
    budget_line_items: List[Dict[str, Any]] = Field(default_factory=list, description="Structured cost line items.")
    estimated_cost: float = Field(default=0.0, description="Total estimated cost in USD.")
    budget_approved: bool = Field(default=False, description="Whether budget is within limit with complete pricing.")
    policy_result: Optional[Dict[str, Any]] = Field(default=None, description="Result from the A2A policy check.")
    a2a_exchange: Optional[Dict[str, Any]] = Field(default=None, description="Metadata of the A2A JSON-RPC exchange.")
    conflicts: List[Dict[str, Any]] = Field(default_factory=list, description="Active conflicts detected.")
    conflict_resolution_log: List[str] = Field(default_factory=list, description="Log of automated conflict resolutions.")
    revision_count: int = Field(default=0, description="Number of planner revision cycles executed.")
    max_revisions: int = Field(default=2, description="Maximum automated conflict-resolution cycles.")
    needs_human: bool = Field(default=True, description="Whether faculty human approval is required.")
    escalation_reasons: List[str] = Field(default_factory=list, description="Reasons human review is required.")
    human_decision: Optional[bool] = Field(default=None, description="True if faculty approved, False if rejected.")
    human_notes: str = Field(default="", description="Optional faculty feedback or approval notes.")
    email_status: Optional[Dict[str, Any]] = Field(default=None, description="SMTP send and IMAP verification status.")
    error: Optional[str] = Field(default=None, description="Error message if workflow failed.")
