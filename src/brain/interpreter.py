"""
Voice Receptionist — Interpreter Module (NLU)

Performs intent classification and entity extraction on user text.
Uses zero-shot classification (DistilBERT/HF pipeline) for intents
and spaCy NER for entity extraction as a v1 bootstrap approach.
"""

import json
import re
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("interpreter")


@dataclass
class NLUResult:
    """Result of NLU analysis on a text chunk."""
    intent: str
    confidence: float
    entities: dict[str, str] = field(default_factory=dict)
    raw_text: str = ""

    def __repr__(self) -> str:
        ents = ", ".join(f"{k}={v}" for k, v in self.entities.items())
        return f"NLUResult(intent={self.intent}({self.confidence:.2f}), entities=[{ents}])"


class Interpreter:
    """Natural Language Understanding engine.

    Combines zero-shot intent classification with entity extraction
    to understand what the user said and extract key information.
    """

    def __init__(self, config):
        """
        Args:
            config: Application configuration with NLU model settings.
        """
        self._config = config
        self._classifier = None
        self._nlp = None  # spaCy model
        self._intent_labels: list[str] = []
        self._intent_descriptions: dict[str, str] = {}
        self._loaded = False

    def load(self) -> None:
        """Load NLU models and intent definitions."""
        logger.info("Loading NLU models...")

        # Load intent definitions
        self._load_intents()

        # Load zero-shot classification pipeline
        self._load_classifier()

        # Load spaCy for entity extraction
        self._load_spacy()

        self._loaded = True
        logger.info("✅ NLU models loaded successfully")

    def _load_intents(self) -> None:
        """Load intent definitions from data/intents.json."""
        intents_path = Path("data/intents.json")
        if not intents_path.exists():
            logger.warning("intents.json not found, using default intents")
            self._intent_labels = [
                "greeting", "identify_self", "confirm_clinic", "state_reason",
                "provide_date", "provide_time", "provide_phone", "provide_doctor",
                "confirm", "deny", "ask_question", "farewell",
            ]
            self._intent_descriptions = {label: label.replace("_", " ") for label in self._intent_labels}
            return

        with open(intents_path, "r") as f:
            data = json.load(f)

        self._intent_labels = [intent["tag"] for intent in data["intents"]]
        self._intent_descriptions = {
            intent["tag"]: intent["description"] for intent in data["intents"]
        }
        logger.info(f"Loaded {len(self._intent_labels)} intent definitions")

    def _load_classifier(self) -> None:
        """Load the zero-shot classification pipeline."""
        from transformers import pipeline

        logger.info(f"Loading classifier: {self._config.nlu_model}")
        self._classifier = pipeline(
            "zero-shot-classification",
            model=self._config.nlu_model,
            device=-1 if self._config.torch_device == "cpu" else 0,
        )

    def _load_spacy(self) -> None:
        """Load spaCy model for entity extraction."""
        import spacy

        logger.info(f"Loading spaCy: {self._config.spacy_model}")
        try:
            self._nlp = spacy.load(self._config.spacy_model)
        except OSError:
            logger.warning(
                f"spaCy model '{self._config.spacy_model}' not found. "
                "Downloading..."
            )
            import subprocess
            subprocess.run(
                ["python", "-m", "spacy", "download", self._config.spacy_model],
                check=True,
            )
            self._nlp = spacy.load(self._config.spacy_model)

    def interpret(self, text: str) -> NLUResult:
        """Analyze text to extract intent and entities.

        Args:
            text: User's transcribed text chunk.

        Returns:
            NLUResult with classified intent, confidence, and extracted entities.
        """
        if not self._loaded:
            self.load()

        # Classify intent
        intent, confidence = self._classify_intent(text)

        # Extract entities
        entities = self._extract_entities(text, intent)

        result = NLUResult(
            intent=intent,
            confidence=confidence,
            entities=entities,
            raw_text=text,
        )
        logger.info(f"🧠 NLU: {result}")
        return result

    def _classify_intent(self, text: str) -> tuple[str, float]:
        """Classify the intent of the text.

        Uses zero-shot classification with intent descriptions as candidate labels.

        Returns:
            Tuple of (intent_tag, confidence_score).
        """
        # Use descriptions for better zero-shot performance
        candidate_labels = list(self._intent_descriptions.values())

        result = self._classifier(
            text,
            candidate_labels=candidate_labels,
            multi_label=False,
        )

        # Map description back to tag
        top_description = result["labels"][0]
        top_confidence = result["scores"][0]

        # Reverse lookup: description → tag
        tag_map = {v: k for k, v in self._intent_descriptions.items()}
        intent_tag = tag_map.get(top_description, "unknown")

        return intent_tag, top_confidence

    def _extract_entities(self, text: str, intent: str) -> dict[str, str]:
        """Extract named entities from text using spaCy + custom patterns.

        Combines spaCy NER with regex patterns for domain-specific entities
        like phone numbers.

        Args:
            text: User's text.
            intent: Detected intent (used to guide entity extraction).

        Returns:
            Dict of entity_type → value.
        """
        entities = {}

        # spaCy NER
        doc = self._nlp(text)
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                entities["PERSON"] = ent.text
            elif ent.label_ == "DATE":
                entities["DATE"] = ent.text
            elif ent.label_ == "TIME":
                entities["TIME"] = ent.text
            elif ent.label_ == "ORG":
                # Could be a clinic or doctor name
                entities["ORG"] = ent.text

        # Custom pattern: phone numbers
        phone_match = re.search(r'\b(\d[\d\s\-]{8,}\d)\b', text)
        if phone_match:
            entities["PHONE"] = re.sub(r'[\s\-]', '', phone_match.group(1))

        # Intent-guided extraction for names when spaCy misses
        if intent == "identify_self" and "PERSON" not in entities:
            name = self._extract_name_fallback(text)
            if name:
                entities["PERSON"] = name

        # Reason extraction from state_reason intent
        if intent == "state_reason" and "REASON" not in entities:
            entities["REASON"] = self._extract_reason(text)

        return entities

    @staticmethod
    def _extract_name_fallback(text: str) -> Optional[str]:
        """Fallback name extraction using common patterns.

        Handles: 'I am X', 'My name is X', 'This is X', 'I'm X'
        """
        patterns = [
            r"(?:i am|i'm|my name is|this is|name's)\s+(\w+(?:\s+\w+)?)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                # Filter out common non-names
                if name.lower() not in {"calling", "here", "looking", "fine", "good"}:
                    return name.title()
        return None

    @staticmethod
    def _extract_reason(text: str) -> str:
        """Extract the reason for visit from text.

        Strips common prefixes like 'I want to', 'I need', etc.
        """
        # Remove common prefixes
        cleaned = re.sub(
            r"^(i\s+)?(want|need|would like|'d like)\s+(to\s+)?",
            "",
            text,
            flags=re.IGNORECASE,
        ).strip()

        # Remove trailing punctuation
        cleaned = cleaned.rstrip(".,!?")

        return cleaned if cleaned else text
