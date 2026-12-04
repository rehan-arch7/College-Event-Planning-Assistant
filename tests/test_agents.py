"""Tests for Event Planner and Budget Reviewer agents (conflict detection & missing evidence)."""

import os
import sys
import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

os.environ["LLM_PROVIDER"] = "deterministic-rag"

from src.agents.budget_reviewer import review_budget  # noqa: E402
from src.agents.event_planner import plan_event  # noqa: E402


class TestAgents(unittest.TestCase):
    def test_planner_and_budget_overage_conflict(self):
        state = {
            "event_request": {
                "title": "AI Hackathon",
                "attendees": 150,
                "preferred_venue": "Engineering Auditorium (Hall A)",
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
            "revision_count": 0,
            "conflicts": [],
        }
        planned = plan_event(state)
        self.assertIn("Engineering Auditorium (Hall A)", planned["proposal"])
        self.assertEqual(planned["requested_items"]["AVTechnician"], 1)

        reviewed = review_budget(planned)
        # 150*32 (4800) + HallA (600) + Projector (150) + Mic*2 (100) + Sound (300) + AVTech (180) = 6130 > 5000
        self.assertGreater(reviewed["estimated_cost"], 5000.0)
        self.assertFalse(reviewed["budget_approved"])
        self.assertTrue(any(c["type"] == "budget" for c in reviewed["conflicts"]))

    def test_planner_resolves_budget_and_venue_conflicts(self):
        state = {
            "event_request": {
                "title": "AI Hackathon",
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
            "selected_venue": "Seminar Room B-204",
            "requested_items": {
                "Projector": 1,
                "Microphone": 2,
                "SoundSystem": 1,
                "CateringFullMeal": 150,
                "SeminarRoomB204Rental": 1,
            },
            "revision_count": 1,
            "conflicts": [
                {"type": "venue", "message": "Exceeds capacity 60"},
                {"type": "budget", "message": "Over budget"},
            ],
        }
        revised = plan_event(state)
        self.assertEqual(revised["selected_venue"], "Engineering Auditorium (Hall A)")
        self.assertIn("CateringStandard", revised["requested_items"])
        self.assertNotIn("CateringFullMeal", revised["requested_items"])

        reviewed = review_budget(revised)
        # 150*18 (2700) + HallA (600) + Projector (150) + Mic*2 (100) + Sound (300) + AVTech (180) = 4030 <= 5000
        self.assertLessEqual(reviewed["estimated_cost"], 5000.0)
        self.assertTrue(reviewed["budget_approved"])

    def test_missing_evidence_escalation(self):
        state = {
            "event_request": {
                "title": "Laser Night",
                "attendees": 50,
                "preferred_venue": "Student Union Atrium",
                "days_until_event": 25,
                "start_hour": 18,
                "end_hour": 21,
                "requested_items": {"DroneLightShow": 1},
            },
            "revision_count": 0,
            "conflicts": [],
        }
        planned = plan_event(state)
        reviewed = review_budget(planned)
        self.assertFalse(reviewed["budget_approved"])
        self.assertTrue(any(c["type"] == "missing_evidence" for c in reviewed["conflicts"]))
        self.assertTrue(any("DroneLightShow" in r for r in reviewed["escalation_reasons"]))


if __name__ == "__main__":
    unittest.main()
