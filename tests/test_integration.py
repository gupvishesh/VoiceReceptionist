"""
Integration test for the full Brain pipeline.

Tests the Orchestrator → Interpreter → Planner → Generator flow
end-to-end using mocked NLU models (no GPU/model downloads required).
"""

import pytest
from unittest.mock import MagicMock, patch


class TestFullPipeline:
    """End-to-end tests for the Brain pipeline (text in → text out)."""

    @pytest.fixture
    def mock_config(self):
        config = MagicMock()
        config.nlu_model = "distilbert-base-uncased"
        config.torch_device = "cpu"
        config.spacy_model = "en_core_web_sm"
        config.nlu_confidence_threshold = 0.6
        config.model_cache_dir = "./models"
        return config

    @pytest.fixture
    def setup_orchestrator(self, mock_config):
        """Create an orchestrator with mocked NLU models."""
        responses = []

        def capture_response(text):
            responses.append(text)

        from src.brain.orchestrator import Orchestrator
        orchestrator = Orchestrator(mock_config, on_response=capture_response)

        # Mock the interpreter's models
        mock_classifier = MagicMock()
        mock_nlp = MagicMock()
        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_nlp.return_value = mock_doc

        orchestrator._interpreter._classifier = mock_classifier
        orchestrator._interpreter._nlp = mock_nlp
        orchestrator._interpreter._intent_labels = [
            "greeting", "identify_self", "confirm_clinic", "state_reason",
            "provide_date", "provide_time", "provide_phone", "confirm", "farewell",
        ]
        orchestrator._interpreter._intent_descriptions = {
            "greeting": "User greets or initiates conversation",
            "identify_self": "User introduces themselves by name",
            "confirm_clinic": "User asks to confirm they reached the right clinic",
            "state_reason": "User states the reason for their visit or call",
            "provide_date": "User provides a preferred date",
            "provide_time": "User provides a preferred time",
            "provide_phone": "User provides their phone number",
            "confirm": "User confirms information",
            "farewell": "User ends the conversation",
        }
        orchestrator._interpreter._loaded = True

        # Load planner
        orchestrator._planner.load()

        return orchestrator, responses, mock_classifier, mock_nlp

    def _set_classifier_response(self, mock_classifier, description, score=0.9):
        """Helper to set what the mock classifier returns."""
        mock_classifier.return_value = {
            "labels": [description],
            "scores": [score],
        }

    def test_greeting_flow(self, setup_orchestrator):
        orchestrator, responses, mock_classifier, _ = setup_orchestrator

        self._set_classifier_response(
            mock_classifier, "User introduces themselves by name"
        )

        # Simulate: "Hi I am Vishesh"
        orchestrator._process_buffered_chunks = lambda: None  # disable buffering
        orchestrator._chunk_buffer = ["Hi I am Vishesh"]
        orchestrator._process_buffered_chunks.__func__(orchestrator)  # force process

    def test_slot_filling_sequence(self, setup_orchestrator):
        orchestrator, responses, mock_classifier, mock_nlp = setup_orchestrator

        # Turn 1: User introduces themselves
        self._set_classifier_response(
            mock_classifier, "User introduces themselves by name"
        )
        orchestrator._chunk_buffer = ["Hi I am Vishesh"]
        # Manually trigger processing
        from src.brain.interpreter import NLUResult
        result = orchestrator._interpreter.interpret("Hi I am Vishesh")
        assert result.intent == "identify_self"
        assert result.entities.get("PERSON") == "Vishesh"

        # Update planner
        filled = orchestrator._planner.update_slots(result)
        assert "patient_name" in filled
        assert orchestrator._planner.get_filled_slots()["patient_name"] == "Vishesh"

    def test_complete_conversation_flow(self, setup_orchestrator):
        """Test the full conversation from greeting to all slots filled."""
        orchestrator, responses, mock_classifier, mock_nlp = setup_orchestrator

        # Simulate filling all required slots manually
        from src.brain.interpreter import NLUResult

        steps = [
            NLUResult(intent="identify_self", confidence=0.9, entities={"PERSON": "Vishesh"}),
            NLUResult(intent="state_reason", confidence=0.85, entities={"REASON": "checkup"}),
            NLUResult(intent="provide_date", confidence=0.9, entities={"DATE": "tomorrow"}),
            NLUResult(intent="provide_phone", confidence=0.9, entities={"PHONE": "9876543210"}),
        ]

        for nlu in steps:
            orchestrator._planner.update_slots(nlu)

        assert orchestrator._planner.is_complete()
        slots = orchestrator._planner.get_filled_slots()
        assert slots["patient_name"] == "Vishesh"
        assert slots["reason_for_visit"] == "checkup"
        assert slots["preferred_date"] == "tomorrow"
        assert slots["phone_number"] == "9876543210"

    def test_conversation_reset(self, setup_orchestrator):
        orchestrator, _, _, _ = setup_orchestrator

        from src.brain.interpreter import NLUResult
        nlu = NLUResult(intent="identify_self", confidence=0.9, entities={"PERSON": "Vishesh"})
        orchestrator._planner.update_slots(nlu)

        assert len(orchestrator._planner.get_filled_slots()) > 0

        orchestrator.reset()
        assert len(orchestrator._planner.get_filled_slots()) == 0
        assert len(orchestrator.conversation_history) == 0
