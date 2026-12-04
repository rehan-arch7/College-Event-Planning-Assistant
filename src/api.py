"""HTTP API server exposing LangGraph workflow endpoints for n8n and Streamlit."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")

from src.notifications.mailer import verify_email_receipt  # noqa: E402
from src.workflow.graph import (  # noqa: E402
    DECISIONS_LOG,
    load_state,
    record_decision_audit,
    resume_after_human_decision,
    run_until_human_gate,
)


async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "college-event-planning-api"})


async def plan_event_endpoint(request: Request) -> JSONResponse:
    """Trigger the LangGraph + CrewAI + RAG + A2A pipeline for an event request."""
    try:
        body: Dict[str, Any] = await request.json()
    except Exception:
        body = {}

    run_id = body.pop("run_id", None)
    try:
        state = run_until_human_gate(event_request=body or None, run_id=run_id)
        return JSONResponse(state.model_dump(), status_code=200)
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def get_active_status(_: Request) -> JSONResponse:
    state = load_state()
    return JSONResponse(state.model_dump())


async def get_run_status(request: Request) -> JSONResponse:
    run_id = request.path_params["run_id"]
    state = load_state(run_id=run_id)
    if state.run_id != run_id:
        return JSONResponse({"error": f"Run '{run_id}' not found."}, status_code=404)
    return JSONResponse(state.model_dump())


async def submit_decision_endpoint(request: Request) -> JSONResponse:
    """Record faculty approval/rejection, optionally sending and verifying email."""
    run_id = request.path_params["run_id"]
    body = await request.json()
    approved = bool(body.get("approved"))
    human_notes = str(body.get("human_notes", ""))
    skip_email = bool(body.get("skip_email", False))

    try:
        state = resume_after_human_decision(
            run_id=run_id,
            approved=approved,
            human_notes=human_notes,
            skip_email=skip_email,
        )
        return JSONResponse(state.model_dump())
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=500)


async def record_audit_endpoint(request: Request) -> JSONResponse:
    """Allow n8n to record external workflow execution results and email verification."""
    body = await request.json()
    run_id = body.get("run_id")
    state = load_state(run_id=run_id)
    if body.get("email_status"):
        state.email_status = body["email_status"]
        if body["email_status"].get("verified"):
            state.status = "completed"
    record_decision_audit(state)
    return JSONResponse({"recorded": True, "run_id": state.run_id, "log_path": str(DECISIONS_LOG)})


async def verify_email_endpoint(request: Request) -> JSONResponse:
    """Verify via IMAP or Mailpit that the approved email actually landed in the test inbox."""
    body = await request.json()
    subject = str(body.get("subject", ""))
    message_id = body.get("message_id")
    run_id = body.get("run_id")
    res = verify_email_receipt(subject=subject, message_id=message_id, run_id=run_id)
    status_code = 200 if res.get("verified") else 404
    return JSONResponse(res, status_code=status_code)


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/api/events/plan", plan_event_endpoint, methods=["POST"]),
        Route("/api/events/active", get_active_status, methods=["GET"]),
        Route("/api/events/{run_id}", get_run_status, methods=["GET"]),
        Route("/api/events/{run_id}/decision", submit_decision_endpoint, methods=["POST"]),
        Route("/api/events/record", record_audit_endpoint, methods=["POST"]),
        Route("/api/email/verify", verify_email_endpoint, methods=["POST"]),
    ]
)


def main() -> None:
    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    print(f"College Event Planning API listening on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
