"""
Tests for the Planner (Slot Filling & Dialog Management) module.
"""

import pytest
from src.brain.planner import Planner, ConversationStage, PlannerAction
from src.brain.interpreter import NLUResult


class TestSlotManagement:
    """Tests for slot loading and filling."""

    @pytest.fixture
    def planner(self):
        p = Planner()
        p.load("data/slots_config.json")
        return p

    def test_load_slots(self, planner):
        status = planner.get_slot_status()
        assert "patient_name" in status
        assert "reason_for_visit" in status
        assert "preferred_date" in status
        assert "phone_number" in status
        assert all(not s["filled"] for s in status.values())

    def test_load_defaults_when_missing(self):
        p = Planner()
        p.load("nonexistent_path.json")
        status = p.get_slot_status()
        assert len(status) > 0
        assert "patient_name" in status

    def test_fill_name_slot(self, planner):
        nlu = NLUResult(intent="identify_self", confidence=0.9, entities={"PERSON": "Vishesh"})
        filled = planner.update_slots(nlu)
        assert "patient_name" in filled
        assert planner.get_filled_slots()["patient_name"] == "Vishesh"

    def test_fill_multiple_slots(self, planner):
        nlu = NLUResult(
            intent="state_reason",
            confidence=0.85,
            entities={"PERSON": "Vishesh", "REASON": "general checkup"},
        )
        filled = planner.update_slots(nlu)
        assert "patient_name" in filled
        assert "reason_for_visit" in filled

    def test_no_double_fill(self, planner):
        nlu1 = NLUResult(intent="identify_self", confidence=0.9, entities={"PERSON": "Vishesh"})
        planner.update_slots(nlu1)

        nlu2 = NLUResult(intent="identify_self", confidence=0.9, entities={"PERSON": "Rahul"})
        filled = planner.update_slots(nlu2)
        assert "patient_name" not in filled  # Should not re-fill
        assert planner.get_filled_slots()["patient_name"] == "Vishesh"

    def test_is_complete_false(self, planner):
        assert not planner.is_complete()

    def test_is_complete_true(self, planner):
        required_entities = [
            NLUResult(intent="x", confidence=0.9, entities={"PERSON": "V"}),
            NLUResult(intent="x", confidence=0.9, entities={"REASON": "checkup"}),
            NLUResult(intent="x", confidence=0.9, entities={"DATE": "tomorrow"}),
            NLUResult(intent="x", confidence=0.9, entities={"PHONE": "1234567890"}),
        ]
        for nlu in required_entities:
            planner.update_slots(nlu)
        assert planner.is_complete()


class TestDialogManagement:
    """Tests for conversation stage transitions and action planning."""

    @pytest.fixture
    def planner(self):
        p = Planner()
        p.load("data/slots_config.json")
        return p

    def test_initial_stage(self, planner):
        assert planner.stage == ConversationStage.GREETING

    def test_greeting_transitions_to_gathering(self, planner):
        nlu = NLUResult(intent="greeting", confidence=0.9, entities={})
        action = planner.get_next_action(nlu)
        assert action.action_type == "greet"
        assert planner.stage == ConversationStage.GATHERING

    def test_greeting_with_name_asks_reason(self, planner):
        nlu = NLUResult(intent="identify_self", confidence=0.9, entities={"PERSON": "Vishesh"})
        planner.update_slots(nlu)
        action = planner.get_next_action(nlu)
        assert action.action_type == "greet"
        assert "ask_reason" in action.prompt_key

    def test_low_confidence_triggers_clarify(self, planner):
        # Move past greeting stage
        greeting_nlu = NLUResult(intent="greeting", confidence=0.9, entities={})
        planner.get_next_action(greeting_nlu)

        # Low confidence utterance
        nlu = NLUResult(intent="unknown", confidence=0.3, entities={})
        action = planner.get_next_action(nlu)
        assert action.action_type == "clarify"

    def test_all_filled_triggers_confirm(self, planner):
        # Move past greeting
        greeting_nlu = NLUResult(intent="greeting", confidence=0.9, entities={})
        planner.get_next_action(greeting_nlu)

        # Fill all required slots
        entities_list = [
            {"PERSON": "V"},
            {"REASON": "checkup"},
            {"DATE": "tomorrow"},
            {"PHONE": "1234567890"},
        ]
        for ents in entities_list:
            nlu = NLUResult(intent="x", confidence=0.9, entities=ents)
            planner.update_slots(nlu)

        nlu = NLUResult(intent="provide_phone", confidence=0.9, entities={})
        action = planner.get_next_action(nlu)
        assert action.action_type == "confirm"
        assert planner.stage == ConversationStage.CONFIRMING

    def test_farewell_intent(self, planner):
        greeting_nlu = NLUResult(intent="greeting", confidence=0.9, entities={})
        planner.get_next_action(greeting_nlu)

        nlu = NLUResult(intent="farewell", confidence=0.9, entities={})
        action = planner.get_next_action(nlu)
        assert action.action_type == "farewell"
        assert planner.stage == ConversationStage.FAREWELL

    def test_reset(self, planner):
        nlu = NLUResult(intent="identify_self", confidence=0.9, entities={"PERSON": "Vishesh"})
        planner.update_slots(nlu)
        planner.get_next_action(nlu)

        planner.reset()
        assert planner.stage == ConversationStage.GREETING
        assert len(planner.get_filled_slots()) == 0
