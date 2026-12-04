"""A2A (Agent2Agent) Policy Reviewer specialist server running in a separate process."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

# Ensure project root is importable whether run as `python src/agents/policy_reviewer.py` or `python -m src.agents.policy_reviewer`
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

from src.rag.retriever import format_citations, retrieve  # noqa: E402

HOST = os.getenv("A2A_HOST", "127.0.0.1")
PORT = int(os.getenv("A2A_PORT", "8765"))
LOGS_DIR = BASE_DIR / "logs"

VENUE_CAPACITY = {
    "seminar room b-204": 60,
    "student union atrium": 120,
    "engineering auditorium (hall a)": 200,
    "main quad (outdoor)": 350,
}

PROHIBITED_TERMS = ["open flame", "candle", "firework", "pyrotechnic", "smoke machine", "fog machine", "indoor drone"]


def _log_a2a_exchange(entry: Dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / "a2a_exchange.log"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def evaluate_policy(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate an event proposal and structured metadata against RAG policy documents."""
    proposal = str(payload.get("proposal", ""))
    event_request = dict(payload.get("event_request") or {})
    selected_venue = str(payload.get("selected_venue") or event_request.get("preferred_venue") or "").strip()
    requested_items = dict(payload.get("requested_items") or {})

    attendees = int(event_request.get("attendees", 0))
    if attendees <= 0:
        m = re.search(r"(\d{1,4})\s*(?:people|attendees)", proposal, re.IGNORECASE)
        attendees = int(m.group(1)) if m else 100

    days_until = int(event_request.get("days_until_event", 21))
    end_hour = int(event_request.get("end_hour", 20))
    special_requests = str(event_request.get("special_requests", "")).lower()
    combined_text = f"{proposal}\n{special_requests}".lower()

    issues: List[Dict[str, Any]] = []
    missing_evidence: List[str] = []

    # Retrieve relevant passages from RAG
    rag_hits = (
        retrieve(f"venue capacity {selected_venue} rules", top_k=3)
        + retrieve("advance notice period security evening noise open flame accessibility", top_k=4)
    )
    citations = format_citations(rag_hits)

    # 1. Venue existence and capacity check
    venue_key = selected_venue.lower()
    matched_cap = None
    for known_name, cap in VENUE_CAPACITY.items():
        if known_name in venue_key or venue_key in known_name:
            matched_cap = cap
            break

    if not selected_venue or matched_cap is None:
        msg = (
            f"Venue '{selected_venue or 'Unspecified'}' has no verified capacity rules in venue_rules.pdf "
            "[event_guidelines.pdf | Page 3 | Section 4: Missing Evidence & Unresolved Conflict Escalation]."
        )
        missing_evidence.append(msg)
    elif attendees > matched_cap:
        issues.append(
            {
                "type": "venue",
                "message": (
                    f"Attendee count ({attendees}) exceeds {selected_venue} max capacity of {matched_cap} "
                    "[venue_rules.pdf | Page 1 | Section 1: Approved Venues and Maximum Capacities]."
                ),
            }
        )

    # 2. Lead-time / notice period check
    required_notice = 21 if (attendees > 100 or "external" in combined_text) else 14
    if days_until < required_notice:
        issues.append(
            {
                "type": "policy",
                "message": (
                    f"Advance notice ({days_until} days) is below required minimum of {required_notice} days "
                    "[event_guidelines.pdf | Page 1 | Section 1: Approval, Lead-Time, and Budget Policy]."
                ),
            }
        )

    # 3. Evening curfew, noise, and security staffing check
    if end_hour > 22 and int(requested_items.get("SecurityGuard", 0)) < max(1, (attendees + 99) // 100):
        issues.append(
            {
                "type": "security",
                "message": (
                    f"Event ending at {end_hour:02d}:00 (after 22:00) requires 1 SecurityGuard per 100 attendees "
                    "[event_guidelines.pdf | Page 2 | Section 2: Scheduling, Catering, and Safety Standards]."
                ),
            }
        )
    if "main quad" in venue_key and end_hour > 21:
        issues.append(
            {
                "type": "venue",
                "message": (
                    "Main Quad (Outdoor) must cease amplified audio by 21:00 "
                    "[venue_rules.pdf | Page 2 | Section 2: Equipment, Noise, and Fire Safety Regulations]."
                ),
            }
        )

    # 4. Fire / prohibited equipment check (inspect request fields and non-negated proposal lines)
    request_blob = " ".join(
        [
            str(event_request.get("title", "")),
            str(event_request.get("description", "")),
            special_requests,
            " ".join(requested_items.keys()),
        ]
    ).lower()
    non_negated_proposal_lines = " ".join(
        line
        for line in proposal.splitlines()
        if not any(neg in line.lower() for neg in ("no open flame", "prohibit", "banned", "not permitted"))
    ).lower()
    safety_scan_text = f"{request_blob} {non_negated_proposal_lines}"
    for banned in PROHIBITED_TERMS:
        if banned in safety_scan_text:
            issues.append(
                {
                    "type": "policy",
                    "message": (
                        f"Prohibited item/activity detected ('{banned}'): open flames, pyrotechnics, and smoke/indoor drones are banned "
                        "[venue_rules.pdf | Page 2 | Section 2: Equipment, Noise, and Fire Safety Regulations]."
                    ),
                }
            )

    # 5. Audio accessibility for >= 40 attendees
    if attendees >= 40 and ("Microphone" not in requested_items or "SoundSystem" not in requested_items):
        issues.append(
            {
                "type": "policy",
                "message": (
                    "Events with 40+ attendees require Microphone and SoundSystem for accessibility "
                    "[event_guidelines.pdf | Page 3 | Section 3: Accessibility, Inclusivity, and Escalation Rules]."
                ),
            }
        )

    # 6. Hall A technician requirement
    if "hall a" in venue_key and ("SoundSystem" in requested_items or "Projector" in requested_items):
        if "AVTechnician" not in requested_items:
            issues.append(
                {
                    "type": "policy",
                    "message": (
                        "Engineering Auditorium (Hall A) requires an AVTechnician when Projector or SoundSystem is used "
                        "[venue_rules.pdf | Page 1 | Section 1: Approved Venues and Maximum Capacities]."
                    ),
                }
            )

    approved = len(issues) == 0 and len(missing_evidence) == 0
    return {
        "approved": approved,
        "issues": issues,
        "issue_messages": [i["message"] for i in issues],
        "missing_evidence": missing_evidence,
        "citations": citations,
        "retrieved_passages": rag_hits[:4],
        "checked_venue": selected_venue,
        "checked_attendees": attendees,
    }


def build_agent_card(base_url: str) -> Dict[str, Any]:
    """Return an A2A-compliant Agent Card JSON document."""
    return {
        "name": "College Event Policy Reviewer",
        "description": (
            "Specialist compliance agent exposed over the A2A protocol. Validates college event "
            "proposals against campus venue rules and event guidelines using FAISS RAG."
        ),
        "url": base_url,
        "version": "1.0.0",
        "protocolVersion": "0.2.5",
        "capabilities": {"streaming": False, "pushNotifications": False},
        "defaultInputModes": ["application/json", "text/plain"],
        "defaultOutputModes": ["application/json", "text/plain"],
        "skills": [
            {
                "id": "policy-compliance-review",
                "name": "Policy & Venue Compliance Review",
                "description": "Checks venue capacity, notice period, fire safety, noise curfew, and accessibility rules with RAG citations.",
                "tags": ["policy", "venue", "rag", "compliance"],
            }
        ],
    }


async def agent_card_endpoint(request: Request) -> JSONResponse:
    base_url = str(request.base_url).rstrip("/")
    return JSONResponse(build_agent_card(base_url))


async def health_endpoint(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "agent": "College Event Policy Reviewer", "protocol": "A2A-JSON-RPC-2.0"})


async def a2a_rpc_endpoint(request: Request) -> JSONResponse:
    """Handle A2A JSON-RPC 2.0 requests (`message/send` or `tasks/send`)."""
    try:
        rpc_body = await request.json()
    except Exception:
        return JSONResponse(
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            status_code=400,
        )

    rpc_id = rpc_body.get("id")
    method = rpc_body.get("method", "")
    params = rpc_body.get("params") or {}

    if method not in ("message/send", "tasks/send"):
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "error": {"code": -32601, "message": f"Unsupported A2A method: {method}"},
            },
            status_code=400,
        )

    message = params.get("message") or {}
    parts = message.get("parts") or []
    payload: Dict[str, Any] = {}
    for part in parts:
        if isinstance(part, dict):
            if part.get("kind") == "data" and isinstance(part.get("data"), dict):
                payload.update(part["data"])
            elif part.get("kind") == "text" and "proposal" not in payload:
                payload["proposal"] = part.get("text", "")

    verdict = evaluate_policy(payload)
    task_id = params.get("id") or f"task-{uuid.uuid4().hex[:12]}"
    context_id = message.get("contextId") or f"ctx-{uuid.uuid4().hex[:8]}"
    now_iso = datetime.now(timezone.utc).isoformat()

    summary_text = (
        f"Policy check PASSED for {verdict['checked_venue']} ({verdict['checked_attendees']} attendees)."
        if verdict["approved"]
        else f"Policy check FLAGGED {len(verdict['issues'])} issue(s) and {len(verdict['missing_evidence'])} missing-evidence item(s)."
    )

    task_result = {
        "id": task_id,
        "contextId": context_id,
        "kind": "task",
        "status": {
            "state": "completed",
            "timestamp": now_iso,
            "message": {
                "role": "agent",
                "kind": "message",
                "messageId": f"msg-{uuid.uuid4().hex[:8]}",
                "parts": [{"kind": "text", "text": summary_text}],
            },
        },
        "artifacts": [
            {
                "artifactId": f"artifact-{uuid.uuid4().hex[:8]}",
                "name": "policy_review_verdict",
                "parts": [
                    {"kind": "data", "data": verdict},
                    {"kind": "text", "text": summary_text},
                ],
            }
        ],
    }

    rpc_response = {"jsonrpc": "2.0", "id": rpc_id, "result": task_result}
    _log_a2a_exchange(
        {
            "timestamp": now_iso,
            "method": method,
            "rpc_id": rpc_id,
            "task_id": task_id,
            "venue": verdict["checked_venue"],
            "attendees": verdict["checked_attendees"],
            "approved": verdict["approved"],
            "issues": verdict["issue_messages"],
            "missing_evidence": verdict["missing_evidence"],
            "citations": verdict["citations"],
        }
    )
    return JSONResponse(rpc_response)


def create_a2a_app() -> Starlette:
    routes = [
        Route("/.well-known/agent.json", agent_card_endpoint, methods=["GET"]),
        Route("/.well-known/agent-card.json", agent_card_endpoint, methods=["GET"]),
        Route("/health", health_endpoint, methods=["GET"]),
        Route("/", a2a_rpc_endpoint, methods=["POST"]),
        Route("/a2a", a2a_rpc_endpoint, methods=["POST"]),
    ]
    return Starlette(routes=routes)


app = create_a2a_app()


def start_server(host: str = HOST, port: int = PORT) -> None:
    print(f"Policy Reviewer A2A server listening on http://{host}:{port}")
    print(f"Agent Card available at http://{host}:{port}/.well-known/agent.json")
    uvicorn.run(app, host=host, port=port, log_level="info")


def main() -> None:
    parser = argparse.ArgumentParser(description="College Event Policy Reviewer A2A Server")
    parser.add_argument("--mode", default="server", choices=["server"], help="Run mode")
    parser.add_argument("--host", default=HOST, help="Bind host")
    parser.add_argument("--port", type=int, default=PORT, help="Bind port")
    args = parser.parse_args()
    if args.mode == "server":
        start_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
