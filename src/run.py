"""CLI entry point for the College Event Planning Assistant workflow."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.workflow.graph import (  # noqa: E402
    load_state,
    resume_after_human_decision,
    run_until_human_gate,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run College Event Planning Assistant")
    parser.add_argument("--request-json", type=str, default=None, help="Path to event request JSON file")
    parser.add_argument("--auto-approve", action="store_true", help="Automatically approve (for scripted demos)")
    parser.add_argument("--skip-email", action="store_true", help="Skip SMTP send/IMAP verify on decision")
    args = parser.parse_args()

    event_request = None
    if args.request_json:
        event_request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))

    state = run_until_human_gate(event_request=event_request)
    print(f"Run {state.run_id} reached status={state.status} | Estimated Cost=${state.estimated_cost:.2f}")
    if state.conflict_resolution_log:
        print("Conflict resolution log:")
        for line in state.conflict_resolution_log:
            print(f"  - {line}")

    if args.auto_approve:
        final_state = resume_after_human_decision(
            run_id=state.run_id,
            approved=True,
            human_notes="Approved via CLI --auto-approve.",
            skip_email=args.skip_email,
        )
        print(f"Final status: {final_state.status} | Email: {final_state.email_status}")
        return

    print("Waiting for human approval in Streamlit UI (state.json)...")
    while True:
        time.sleep(2)
        current = load_state(run_id=state.run_id)
        if current.human_decision is not None:
            final_state = resume_after_human_decision(
                run_id=state.run_id,
                approved=bool(current.human_decision),
                human_notes=current.human_notes,
                skip_email=args.skip_email,
            )
            print(f"Final status: {final_state.status} | Email: {final_state.email_status}")
            break


if __name__ == "__main__":
    main()
