"""Tests for the standalone A2A Policy Reviewer HTTP + JSON-RPC 2.0 server and client."""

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

from src.agents.policy_reviewer import app  # noqa: E402
from src.workflow.a2a_client import check_policy, fetch_agent_card  # noqa: E402


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestA2APolicyReviewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _get_free_port()
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        config = uvicorn.Config(app, host="127.0.0.1", port=cls.port, log_level="warning")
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

    def test_agent_card_discovery(self):
        card = fetch_agent_card(self.base_url)
        self.assertEqual(card["name"], "College Event Policy Reviewer")
        self.assertIn("skills", card)
        self.assertEqual(card["skills"][0]["id"], "policy-compliance-review")

    def test_a2a_rejects_venue_capacity_and_open_flames(self):
        res = check_policy(
            proposal="Hosting 150 people in Seminar Room B-204 with candles.",
            event_request={
                "attendees": 150,
                "preferred_venue": "Seminar Room B-204",
                "days_until_event": 10,
                "end_hour": 23,
                "special_requests": "candles on tables",
            },
            selected_venue="Seminar Room B-204",
            requested_items={"Projector": 1},
            server_url=self.base_url,
        )
        self.assertFalse(res["approved"])
        self.assertEqual(res["a2a_status"], "completed")
        self.assertTrue(res["a2a_task_id"].startswith("task-"))
        msgs = " ".join(res["issue_messages"])
        self.assertIn("exceeds", msgs)
        self.assertIn("Advance notice", msgs)
        self.assertIn("SecurityGuard", msgs)
        self.assertIn("candle", msgs.lower())

    def test_a2a_approves_compliant_proposal(self):
        res = check_policy(
            proposal="Hosting 150 people in Engineering Auditorium (Hall A).",
            event_request={
                "attendees": 150,
                "preferred_venue": "Engineering Auditorium (Hall A)",
                "days_until_event": 25,
                "end_hour": 21,
                "special_requests": "Accessible seating",
            },
            selected_venue="Engineering Auditorium (Hall A)",
            requested_items={"Projector": 1, "Microphone": 2, "SoundSystem": 1, "AVTechnician": 1},
            server_url=self.base_url,
        )
        self.assertTrue(res["approved"])
        self.assertEqual(res["issues"], [])
        self.assertIn("venue_rules.pdf", res["citations"])


if __name__ == "__main__":
    unittest.main()
