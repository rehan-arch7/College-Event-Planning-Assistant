"""End-to-end verification script demonstrating all assignment requirements."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.agents.policy_reviewer import app as a2a_app  # noqa: E402
from src.workflow.a2a_client import fetch_agent_card  # noqa: E402
from src.workflow.graph import resume_after_human_decision, run_until_human_gate  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end assignment verification")
    parser.add_argument("--real-email", action="store_true", help="Use real SMTP/IMAP settings from .env")
    args = parser.parse_args()

    # Boot A2A Policy Reviewer server in a background thread (separate HTTP server endpoint)
    port = _free_port()
    a2a_url = f"http://127.0.0.1:{port}"
    os.environ["A2A_SERVER_URL"] = a2a_url
    config = uvicorn.Config(a2a_app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(40):
        try:
            card = fetch_agent_card(a2a_url, timeout=0.5)
            break
        except Exception:
            time.sleep(0.1)

    mock_mail = None
    if not args.real_email:
        from tests.test_email import _InMemoryMailServer

        mock_mail = _InMemoryMailServer()
        mock_mail.start()
        os.environ["SMTP_HOST"] = "127.0.0.1"
        os.environ["SMTP_PORT"] = str(mock_mail.smtp_port)
        os.environ["SMTP_SECURITY"] = "plain"
        os.environ["SMTP_USER"] = ""
        os.environ["SMTP_PASS"] = ""
        os.environ["EMAIL_TO"] = "faculty-inbox@college.edu"
        os.environ["IMAP_HOST"] = "127.0.0.1"
        os.environ["IMAP_PORT"] = str(mock_mail.imap_port)
        os.environ["IMAP_SSL"] = "false"
        os.environ["IMAP_USER"] = "faculty-inbox@college.edu"
        os.environ["IMAP_PASS"] = "demo"
        os.environ["MAILPIT_API_URL"] = ""

    try:
        print("=== 1. A2A Agent Card Discovery ===")
        print(json.dumps(card, indent=2))

        print("\n=== 2. Scenario A: Venue + Budget Conflict Resolution + Faculty Approval ===")
        state_a = run_until_human_gate(
            event_request={
                "title": "Annual AI & Robotics Symposium",
                "attendees": 150,
                "preferred_venue": "Seminar Room B-204",
                "days_until_event": 25,
                "start_hour": 17,
                "end_hour": 21,
                "requested_items": {
                    "Projector": 1,
                    "Microphone": 2,
                    "SoundSystem": 1,
                    "CateringFullMeal": 150,
                },
            },
            run_id="demo-conflict-approved",
        )
        print("Conflict Resolution Log:", state_a.conflict_resolution_log)
        print("Resolved Venue:", state_a.selected_venue, "| Estimated Cost: USD", state_a.estimated_cost)
        print("A2A Exchange:", json.dumps(state_a.a2a_exchange, indent=2))

        final_a = resume_after_human_decision(
            run_id=state_a.run_id,
            approved=True,
            human_notes="Approved after automated venue & catering cost resolution.",
        )
        print("Final Email & Verification Status:", json.dumps(final_a.email_status, indent=2))

        print("\n=== 3. Scenario B: Missing Evidence Escalation + Faculty Rejection ===")
        state_b = run_until_human_gate(
            event_request={
                "title": "Quad Drone Night",
                "attendees": 80,
                "preferred_venue": "Student Union Atrium",
                "days_until_event": 25,
                "start_hour": 18,
                "end_hour": 21,
                "requested_items": {"DroneLightShow": 1},
            },
            run_id="demo-missing-rejected",
        )
        print("Escalation Reasons:", state_b.escalation_reasons)
        final_b = resume_after_human_decision(
            run_id=state_b.run_id,
            approved=False,
            human_notes="Rejected: DroneLightShow lacks verified pricing and indoor drone flight is banned.",
        )
        print("Scenario B Final Status:", final_b.status, "| Email Sent:", final_b.email_status.get("sent"))
    finally:
        server.should_exit = True
        t.join(timeout=3)
        if mock_mail is not None:
            mock_mail.stop()


if __name__ == "__main__":
    main()
