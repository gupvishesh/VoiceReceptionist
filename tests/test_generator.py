"""
Tests for the Generator (Response Framing) module.
"""

import pytest
from src.brain.generator import Generator
from src.brain.planner import PlannerAction


class TestTemplateSelection:
    """Tests for template selection and interpolation."""

    @pytest.fixture
    def generator(self):
        return Generator()

    def test_greeting_generates_text(self, generator):
        action = PlannerAction(
            action_type="greet",
            prompt_key="greeting",
            context={"filled_slots": {}, "stage": "GREETING"},
        )
        response = generator.generate(action)
        assert len(response) > 0
        assert any(w in response.lower() for w in ["hello", "hi", "welcome", "good"])

    def test_greeting_with_name(self, generator):
        action = PlannerAction(
            action_type="greet",
            prompt_key="greeting_and_ask_reason",
            context={"filled_slots": {"patient_name": "Vishesh"}, "stage": "GATHERING"},
        )
        response = generator.generate(action)
        assert "Vishesh" in response

    def test_ask_name(self, generator):
        action = PlannerAction(
            action_type="ask",
            prompt_key="ask_name",
            context={"filled_slots": {}, "stage": "GATHERING"},
        )
        response = generator.generate(action)
        assert any(w in response.lower() for w in ["name", "speaking", "who"])

    def test_ask_reason_with_name(self, generator):
        action = PlannerAction(
            action_type="ask",
            prompt_key="ask_reason",
            context={"filled_slots": {"patient_name": "Vishesh"}, "stage": "GATHERING"},
        )
        response = generator.generate(action)
        assert len(response) > 0

    def test_confirm_booking(self, generator):
        action = PlannerAction(
            action_type="confirm",
            prompt_key="confirm_booking",
            context={
                "filled_slots": {
                    "patient_name": "Vishesh",
                    "reason_for_visit": "checkup",
                    "preferred_date": "tomorrow",
                    "phone_number": "9876543210",
                },
                "stage": "CONFIRMING",
            },
        )
        response = generator.generate(action)
        assert "Vishesh" in response
        assert "checkup" in response.lower() or "tomorrow" in response.lower()

    def test_farewell(self, generator):
        action = PlannerAction(
            action_type="farewell",
            prompt_key="farewell",
            context={"filled_slots": {}, "stage": "FAREWELL"},
        )
        response = generator.generate(action)
        assert any(w in response.lower() for w in ["thank", "bye", "day", "care"])

    def test_clarify(self, generator):
        action = PlannerAction(
            action_type="clarify",
            prompt_key="clarify",
            context={"raw_text": "mumble mumble"},
        )
        response = generator.generate(action)
        assert any(w in response.lower() for w in ["sorry", "repeat", "rephrase", "catch"])

    def test_unknown_template_fallback(self, generator):
        action = PlannerAction(
            action_type="ask",
            prompt_key="nonexistent_key_xyz",
            context={"filled_slots": {}},
        )
        response = generator.generate(action)
        assert len(response) > 0  # Should return fallback, not crash


class TestBookingSummary:
    """Tests for the booking summary builder."""

    def test_full_summary(self):
        summary = Generator._build_booking_summary({
            "patient_name": "Vishesh",
            "reason_for_visit": "general checkup",
            "preferred_date": "Feb 20",
            "preferred_time": "3 PM",
            "phone_number": "9876543210",
        })
        assert "Vishesh" in summary
        assert "general checkup" in summary
        assert "Feb 20" in summary
        assert "3 PM" in summary

    def test_partial_summary(self):
        summary = Generator._build_booking_summary({
            "patient_name": "Vishesh",
        })
        assert "Vishesh" in summary

    def test_empty_summary(self):
        summary = Generator._build_booking_summary({})
        assert "appointment" in summary.lower() or len(summary) > 0
