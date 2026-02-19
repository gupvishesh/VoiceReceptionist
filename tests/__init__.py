"""
Tests for the Interpreter (NLU) module.

Tests intent classification and entity extraction without requiring
GPU or full model downloads — uses mocking for the classifier pipeline.
"""

import pytest
from unittest.mock import patch, MagicMock
from src.brain.interpreter import Interpreter, NLUResult


class TestNLUResult:
    """Tests for the NLUResult dataclass."""

    def test_creation(self):
        result = NLUResult(
            intent="greeting",
            confidence=0.95,
            entities={"PERSON": "Vishesh"},
            raw_text="Hi I am Vishesh",
        )
        assert result.intent == "greeting"
        assert result.confidence == 0.95
        assert result.entities["PERSON"] == "Vishesh"

    def test_repr(self):
        result = NLUResult(intent="greeting", confidence=0.5, entities={})
        assert "greeting" in repr(result)
        assert "0.50" in repr(result)

    def test_empty_entities(self):
        result = NLUResult(intent="farewell", confidence=0.8)
        assert result.entities == {}


class TestInterpreterExtraction:
    """Tests for entity extraction helper methods."""

    def test_extract_name_i_am(self):
        name = Interpreter._extract_name_fallback("I am Vishesh")
        assert name == "Vishesh"

    def test_extract_name_my_name_is(self):
        name = Interpreter._extract_name_fallback("My name is Rahul Sharma")
        assert name == "Rahul Sharma"

    def test_extract_name_this_is(self):
        name = Interpreter._extract_name_fallback("This is Priya calling")
        # "Priya" should be extracted (not "calling")
        assert name is not None
        assert "Priya" in name

    def test_extract_name_no_match(self):
        name = Interpreter._extract_name_fallback("I want to book an appointment")
        assert name is None

    def test_extract_reason_strips_prefix(self):
        reason = Interpreter._extract_reason("I want to book an appointment")
        assert "book an appointment" in reason.lower()

    def test_extract_reason_preserves_content(self):
        reason = Interpreter._extract_reason("general checkup")
        assert reason == "general checkup"

    def test_extract_reason_strips_i_need(self):
        reason = Interpreter._extract_reason("I need a checkup")
        assert "checkup" in reason.lower()


class TestInterpreterIntegration:
    """Integration tests for the full Interpreter (requires models)."""

    @pytest.fixture
    def mock_config(self):
        config = MagicMock()
        config.nlu_model = "distilbert-base-uncased"
        config.torch_device = "cpu"
        config.spacy_model = "en_core_web_sm"
        return config

    @patch("src.brain.interpreter.Interpreter._load_classifier")
    @patch("src.brain.interpreter.Interpreter._load_spacy")
    def test_interpret_with_mocks(self, mock_spacy, mock_classifier, mock_config):
        """Test interpret method with mocked models."""
        interpreter = Interpreter(mock_config)

        # Mock classifier
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = {
            "labels": ["User introduces themselves by name"],
            "scores": [0.87],
        }
        interpreter._classifier = mock_pipeline

        # Mock spaCy
        mock_nlp = MagicMock()
        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_nlp.return_value = mock_doc
        interpreter._nlp = mock_nlp

        # Mock intent descriptions
        interpreter._intent_labels = ["identify_self", "greeting"]
        interpreter._intent_descriptions = {
            "identify_self": "User introduces themselves by name",
            "greeting": "User greets or initiates conversation",
        }
        interpreter._loaded = True

        result = interpreter.interpret("Hi I am Vishesh")

        assert result.intent == "identify_self"
        assert result.confidence == 0.87
        assert result.entities.get("PERSON") == "Vishesh"  # from fallback extraction

    def test_phone_extraction(self, mock_config):
        """Test phone number extraction via regex."""
        interpreter = Interpreter(mock_config)

        # Mock spaCy
        mock_nlp = MagicMock()
        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_nlp.return_value = mock_doc
        interpreter._nlp = mock_nlp

        entities = interpreter._extract_entities("My number is 9876543210", "provide_phone")
        assert "PHONE" in entities
        assert entities["PHONE"] == "9876543210"

    def test_phone_with_dashes(self, mock_config):
        """Test phone number extraction with dashes."""
        interpreter = Interpreter(mock_config)

        mock_nlp = MagicMock()
        mock_doc = MagicMock()
        mock_doc.ents = []
        mock_nlp.return_value = mock_doc
        interpreter._nlp = mock_nlp

        entities = interpreter._extract_entities("Call me at 98765-43210", "provide_phone")
        assert "PHONE" in entities
        assert entities["PHONE"] == "9876543210"
