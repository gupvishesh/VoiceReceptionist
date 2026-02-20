"""
Voice Receptionist — Planner Module (Slot Filling & Dialog Management)

Manages conversation state through slot filling. Tracks which information
has been collected, determines what to ask next, and manages conversation
stage transitions.
"""

import json
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from src.brain.interpreter import NLUResult

logger = logging.getLogger("planner")


class ConversationStage(str, Enum):
    """Stages of the receptionist conversation flow."""
    GREETING = "GREETING"
    GATHERING = "GATHERING"
    CONFIRMING = "CONFIRMING"
    FAREWELL = "FAREWELL"


@dataclass
class SlotInfo:
    """Metadata and state for a single conversation slot."""
    name: str
    required: bool
    prompt_key: str
    entity_type: str
    description: str
    filled: bool = False
    value: Optional[str] = None


@dataclass
class PlannerAction:
    """What the planner decided should happen next."""
    action_type: str           # "ask", "confirm", "greet", "farewell", "clarify"
    prompt_key: str            # Template key for generator (e.g., "ask_name")
    slot_name: Optional[str] = None  # Which slot this action targets
    context: dict = field(default_factory=dict)  # Extra context for generator


class Planner:
    """Dialog manager using slot-filling strategy.

    Tracks conversation state, fills slots from extracted entities,
    determines the next question to ask, and manages stage transitions.
    """

    def __init__(self):
        self._slots: dict[str, SlotInfo] = {}
        self._slot_priority: list[str] = []
        self._stage = ConversationStage.GREETING
        self._turn_count = 0
        self._is_first_turn = True

    def load(self, config_path: str = "data/slots_config.json") -> None:
        """Load slot definitions from config file.

        Args:
            config_path: Path to the slots configuration JSON.
        """
        path = Path(config_path)
        if not path.exists():
            logger.warning(f"Slots config not found at {config_path}, using defaults")
            self._load_defaults()
            return

        with open(path, "r") as f:
            data = json.load(f)

        for slot_name, slot_data in data["slots"].items():
            self._slots[slot_name] = SlotInfo(
                name=slot_name,
                required=slot_data["required"],
                prompt_key=slot_data["prompt_key"],
                entity_type=slot_data["entity_type"],
                description=slot_data["description"],
            )

        self._slot_priority = data.get("slot_priority_order", list(self._slots.keys()))
        logger.info(f"Loaded {len(self._slots)} slot definitions")
        self._log_slot_status()

    def _load_defaults(self) -> None:
        """Load default slot definitions if config file is missing."""
        defaults = {
            "patient_name": ("ask_name", "PERSON", True),
            "reason_for_visit": ("ask_reason", "REASON", True),
            "preferred_date": ("ask_date", "DATE", True),
            "preferred_time": ("ask_time", "TIME", False),
            "doctor_preference": ("ask_doctor", "DOCTOR", False),
            "phone_number": ("ask_phone", "PHONE", True),
        }
        for name, (prompt_key, entity_type, required) in defaults.items():
            self._slots[name] = SlotInfo(
                name=name,
                required=required,
                prompt_key=prompt_key,
                entity_type=entity_type,
                description=f"The {name.replace('_', ' ')}",
            )
        self._slot_priority = list(defaults.keys())

    def update_slots(self, nlu_result: NLUResult) -> list[str]:
        """Update slots based on extracted entities from NLU.

        Args:
            nlu_result: The NLU analysis result containing entities.

        Returns:
            List of slot names that were newly filled.
        """
        filled_slots = []

        # Map entity types to slot names
        entity_to_slot = {
            slot.entity_type: slot_name
            for slot_name, slot in self._slots.items()
        }

        for entity_type, value in nlu_result.entities.items():
            slot_name = entity_to_slot.get(entity_type)
            if slot_name and not self._slots[slot_name].filled:
                self._slots[slot_name].filled = True
                self._slots[slot_name].value = value
                filled_slots.append(slot_name)
                logger.info(f"📋 Slot filled: {slot_name} = \"{value}\"")

        if filled_slots:
            self._log_slot_status()

        return filled_slots

    def get_next_action(self, nlu_result: NLUResult) -> PlannerAction:
        """Determine the next action based on current state and NLU result.

        Args:
            nlu_result: Latest NLU result from the interpreter.

        Returns:
            PlannerAction describing what the generator should produce.
        """
        self._turn_count += 1

        # Handle first greeting
        if self._is_first_turn or self._stage == ConversationStage.GREETING:
            self._is_first_turn = False
            self._stage = ConversationStage.GATHERING
            return self._plan_greeting_response(nlu_result)

        # Handle farewell
        if nlu_result.intent == "farewell":
            self._stage = ConversationStage.FAREWELL
            return PlannerAction(
                action_type="farewell",
                prompt_key="farewell",
                context=self._get_context(),
            )

        # Handle confirmation/denial during CONFIRMING stage
        if self._stage == ConversationStage.CONFIRMING:
            if nlu_result.intent == "confirm":
                self._stage = ConversationStage.FAREWELL
                return PlannerAction(
                    action_type="farewell",
                    prompt_key="booking_confirmed",
                    context=self._get_context(),
                )
            elif nlu_result.intent == "deny":
                self._stage = ConversationStage.GATHERING
                return PlannerAction(
                    action_type="clarify",
                    prompt_key="correction_prompt",
                    context=self._get_context(),
                )

        # Handle low confidence — ask for clarification
        if nlu_result.confidence < 0.5:
            return PlannerAction(
                action_type="clarify",
                prompt_key="clarify",
                context={"raw_text": nlu_result.raw_text},
            )

        # Check if all required slots are filled
        if self.is_complete():
            self._stage = ConversationStage.CONFIRMING
            return PlannerAction(
                action_type="confirm",
                prompt_key="confirm_booking",
                context=self._get_context(),
            )

        # Find next unfilled slot to ask about
        next_slot = self._get_next_unfilled_slot()
        if next_slot:
            return PlannerAction(
                action_type="ask",
                prompt_key=next_slot.prompt_key,
                slot_name=next_slot.name,
                context=self._get_context(),
            )

        # Fallback — ask a general follow-up
        return PlannerAction(
            action_type="ask",
            prompt_key="general_followup",
            context=self._get_context(),
        )

    def _plan_greeting_response(self, nlu_result: NLUResult) -> PlannerAction:
        """Plan the response for the first turn (greeting).

        Combines greeting with the first question if possible.
        """
        context = self._get_context()

        # If we already know the name from the first message, greet + ask reason
        if self._slots.get("patient_name", SlotInfo("", False, "", "", "")).filled:
            next_slot = self._get_next_unfilled_slot()
            if next_slot:
                return PlannerAction(
                    action_type="greet",
                    prompt_key=f"greeting_and_{next_slot.prompt_key}",
                    slot_name=next_slot.name,
                    context=context,
                )

        # Otherwise just greet (name will be first thing to ask)
        next_slot = self._get_next_unfilled_slot()
        prompt = "greeting"
        if next_slot:
            prompt = f"greeting_and_{next_slot.prompt_key}"

        return PlannerAction(
            action_type="greet",
            prompt_key=prompt,
            context=context,
        )

    def _get_next_unfilled_slot(self) -> Optional[SlotInfo]:
        """Get the next unfilled slot in priority order.

        Required slots are prioritized first.
        """
        # First pass: required unfilled slots
        for slot_name in self._slot_priority:
            slot = self._slots.get(slot_name)
            if slot and slot.required and not slot.filled:
                return slot

        # Second pass: optional unfilled slots
        for slot_name in self._slot_priority:
            slot = self._slots.get(slot_name)
            if slot and not slot.required and not slot.filled:
                return slot

        return None

    def is_complete(self) -> bool:
        """Check if all required slots have been filled."""
        return all(
            slot.filled
            for slot in self._slots.values()
            if slot.required
        )

    def get_filled_slots(self) -> dict[str, str]:
        """Get all filled slots as a dict."""
        return {
            name: slot.value
            for name, slot in self._slots.items()
            if slot.filled and slot.value is not None
        }

    def get_slot_status(self) -> dict[str, dict]:
        """Get status of all slots for debugging."""
        return {
            name: {
                "filled": slot.filled,
                "value": slot.value,
                "required": slot.required,
            }
            for name, slot in self._slots.items()
        }

    @property
    def stage(self) -> ConversationStage:
        """Current conversation stage."""
        return self._stage

    def _get_context(self) -> dict:
        """Build context dict for the generator."""
        return {
            "filled_slots": self.get_filled_slots(),
            "stage": self._stage.value,
            "turn_count": self._turn_count,
        }

    def _log_slot_status(self) -> None:
        """Log current slot status."""
        filled = sum(1 for s in self._slots.values() if s.filled)
        total = len(self._slots)
        required_filled = sum(1 for s in self._slots.values() if s.required and s.filled)
        required_total = sum(1 for s in self._slots.values() if s.required)
        logger.info(
            f"📋 Slots: {filled}/{total} filled "
            f"(required: {required_filled}/{required_total}) "
            f"| Stage: {self._stage.value}"
        )

    def reset(self) -> None:
        """Reset all slots and conversation state."""
        for slot in self._slots.values():
            slot.filled = False
            slot.value = None
        self._stage = ConversationStage.GREETING
        self._turn_count = 0
        self._is_first_turn = True
        logger.info("📋 Planner state reset")
