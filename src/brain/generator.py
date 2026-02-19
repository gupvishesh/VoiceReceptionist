"""
Voice Receptionist — Generator Module

Takes the planner's action and generates a natural language response.
Uses template-based generation with slot interpolation and style variation.
"""

import random
import logging
from typing import Optional

from src.brain.planner import PlannerAction

logger = logging.getLogger("generator")


# ============================================
# Response Templates
# ============================================
# Each key maps to a list of template variants for natural variation.
# Templates use {slot_name} placeholders filled from context.

TEMPLATES = {
    # ---- Greetings (with combined questions) ----
    "greeting": [
        "Hello! Welcome to the clinic. How can I help you today?",
        "Hi there! Thank you for calling. How may I assist you?",
        "Good day! Welcome to our clinic. What can I do for you?",
    ],
    "greeting_and_ask_name": [
        "Hello! Welcome to the clinic. May I know your name, please?",
        "Hi there! Thank you for calling. Could I get your name?",
        "Good day! Welcome. May I know who I'm speaking with?",
    ],
    "greeting_and_ask_reason": [
        "Hi {patient_name}! Welcome to the clinic. What brings you in today?",
        "Hello {patient_name}! Thank you for calling. How can I help you today?",
        "Hi {patient_name}! Great to have you. What are you looking for today?",
    ],

    # ---- Individual slot questions ----
    "ask_name": [
        "May I know your name, please?",
        "Could I get your name?",
        "And who am I speaking with?",
    ],
    "ask_reason": [
        "What can I help you with today, {patient_name}?",
        "How may I assist you today?",
        "What brings you to the clinic?",
        "What are you looking for today?",
    ],
    "ask_date": [
        "When would you like to come in?",
        "What date works best for you?",
        "Do you have a preferred date for your appointment?",
        "When would be convenient for your visit?",
    ],
    "ask_time": [
        "And what time would you prefer?",
        "Do you have a preferred time slot?",
        "What time works for you?",
        "Morning or afternoon — what's better for you?",
    ],
    "ask_doctor": [
        "Do you have a preferred doctor?",
        "Would you like to see a specific doctor?",
        "Is there a particular doctor you'd like to consult with?",
        "Any doctor preference, or should I book whoever is available?",
    ],
    "ask_phone": [
        "Could I get your phone number for the booking?",
        "May I have a contact number, please?",
        "What phone number should we have on file?",
        "And your phone number for confirmation?",
    ],

    # ---- Confirmations ----
    "confirm_booking": [
        "Let me confirm your details. {booking_summary}. Does that sound right?",
        "Just to make sure I have everything correct: {booking_summary}. Is that all correct?",
        "Here's what I have: {booking_summary}. Shall I go ahead and book this?",
    ],
    "booking_confirmed": [
        "Your appointment has been booked. Thank you, {patient_name}! We'll see you soon.",
        "All set! Your appointment is confirmed. Thank you for choosing our clinic, {patient_name}!",
        "Done! Your booking is confirmed. See you soon, {patient_name}!",
    ],

    # ---- Clarifications ----
    "clarify": [
        "I'm sorry, I didn't quite catch that. Could you repeat?",
        "I didn't understand that fully. Could you say that again?",
        "Sorry, could you rephrase that for me?",
    ],
    "correction_prompt": [
        "No problem! What would you like to change?",
        "Sure, let me correct that. What should I update?",
        "Of course! Tell me what needs to be changed.",
    ],

    # ---- Farewell ----
    "farewell": [
        "Thank you for calling! Have a great day!",
        "Thanks for reaching out! Take care!",
        "Thank you! Have a wonderful day!",
    ],

    # ---- Fallback ----
    "general_followup": [
        "Is there anything else you'd like to add?",
        "Anything else I can help with?",
        "Do you have any other questions?",
    ],
}


class Generator:
    """Response generator using template-based generation.

    Selects appropriate templates based on the planner's action,
    interpolates slot values, and produces natural language responses.
    """

    def __init__(self):
        self._templates = TEMPLATES.copy()

    def generate(self, action: PlannerAction) -> str:
        """Generate a response for the given planner action.

        Args:
            action: PlannerAction from the planner with prompt_key and context.

        Returns:
            Generated response string ready for TTS.
        """
        prompt_key = action.prompt_key
        context = action.context or {}
        filled_slots = context.get("filled_slots", {})

        # Try to find matching template
        template = self._select_template(prompt_key)

        if template is None:
            # Fallback: try without prefix
            base_key = prompt_key.split("_and_")[-1] if "_and_" in prompt_key else prompt_key
            template = self._select_template(base_key)

        if template is None:
            # Last resort fallback
            logger.warning(f"No template found for prompt_key: {prompt_key}")
            template = "How can I help you further?"

        # Build the interpolation context
        interp_context = self._build_interpolation_context(filled_slots)

        # Interpolate template with context
        try:
            response = template.format(**interp_context)
        except KeyError as e:
            logger.warning(f"Template interpolation error for key {e}, using raw template")
            response = template.replace("{" + str(e).strip("'") + "}", "")

        logger.info(f"✍️ Generated: \"{response}\"")
        return response

    def _select_template(self, prompt_key: str) -> Optional[str]:
        """Select a random template for the given prompt key.

        Args:
            prompt_key: Key into the template dictionary.

        Returns:
            A template string, or None if key not found.
        """
        templates = self._templates.get(prompt_key)
        if templates:
            return random.choice(templates)
        return None

    def _build_interpolation_context(self, filled_slots: dict[str, str]) -> dict[str, str]:
        """Build a context dict for template interpolation.

        Merges filled slot values with generated summaries.

        Args:
            filled_slots: Currently filled slot values.

        Returns:
            Dict of interpolation variables.
        """
        context = dict(filled_slots)

        # Build booking summary for confirmation templates
        context["booking_summary"] = self._build_booking_summary(filled_slots)

        return context

    @staticmethod
    def _build_booking_summary(filled_slots: dict[str, str]) -> str:
        """Build a human-readable booking summary from filled slots.

        Args:
            filled_slots: All filled slot values.

        Returns:
            Summary string like "Vishesh, appointment for general checkup on Feb 20 at 3 PM"
        """
        parts = []

        name = filled_slots.get("patient_name")
        if name:
            parts.append(f"Name: {name}")

        reason = filled_slots.get("reason_for_visit")
        if reason:
            parts.append(f"Reason: {reason}")

        date = filled_slots.get("preferred_date")
        if date:
            parts.append(f"Date: {date}")

        time_val = filled_slots.get("preferred_time")
        if time_val:
            parts.append(f"Time: {time_val}")

        doctor = filled_slots.get("doctor_preference")
        if doctor:
            parts.append(f"Doctor: {doctor}")

        phone = filled_slots.get("phone_number")
        if phone:
            parts.append(f"Phone: {phone}")

        return "; ".join(parts) if parts else "your appointment details"
