"""Tests for LangGraph workflow routing, conflict resolution loop, and human decision branches."""

import os
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

import uvicorn

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ["LLM_PROVIDER"] = "deterministic-rag"

from src.agents.policy_reviewer import app as a2a_app  # noqa: E402
from src.workflow.a2a_client import fetch_agent_card  # noqa: E402
from src.workflow.graph import (  # noqa: E402
    get_mermaid_diagram,
    resume_after_human_decision,
    run_until_human_gate,
)


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestLangGraphWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _get_free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        os.environ["A2A_SERVER_URL"] = cls.base_url
        config = uvicorn.Config(a2a_app, host="127.0.0.1", port=cls.port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        for _ in range(40):
            try:
                fetch_agent_card(cls.base_url, timeout=0.5)
                break
            except Exception:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=3)

    def test_conflict_resolution_and_rejection_flow(self):
        # 150 attendees in Seminar Room B-204 (max 60) + FullMeal ($4800 -> over $5000 budget)
        state = run_until_human_gate(
            event_request={
                "title": "Dept Research Expo",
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
            run_id="test-conflict-run",
        )
        self.assertEqual(state.status, "awaiting_human")
        self.assertGreaterEqual(state.revision_count, 1)
        self.assertEqual(state.selected_venue, "Engineering Auditorium (Hall A)")
        self.assertLessEqual(state.estimated_cost, 5000.0)
        self.assertTrue(state.policy_result["approved"])
        self.assertGreater(len(state.conflict_resolution_log), 0)

        # Human rejects -> status rejected and no email sent
        rejected = resume_after_human_decision(
            run_id="test-conflict-run",
            approved=False,
            human_notes="Reschedule to next month.",
        )
        self.assertEqual(rejected.status, "rejected")
        self.assertFalse(rejected.email_status["sent"])

    def test_mermaid_diagram_generation(self):
        mermaid = get_mermaid_diagram()
        self.assertIn("event_planner", mermaid)
        self.assertIn("policy_check", mermaid)
        self.assertIn("prepare_human_gate", mermaid)


if __name__ == "__main__":
    unittest.main()
