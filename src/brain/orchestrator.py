"""
Voice Receptionist — Orchestrator Module

Central coordinator that manages the flow between Interpreter, Planner,
and Generator. Maintains conversation history and processes text chunks
from the STT module.
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Callable, Optional

from src.config import Config
from src.brain.interpreter import Interpreter, NLUResult
from src.brain.planner import Planner, ConversationStage
from src.brain.generator import Generator

logger = logging.getLogger("orchestrator")


@dataclass
class ConversationTurn:
    """A single turn in the conversation."""
    role: str           # "user" or "assistant"
    text: str
    timestamp: float
    nlu_result: Optional[NLUResult] = None


class Orchestrator:
    """Main pipeline coordinator for the Brain module.

    Receives text chunks from STT, runs them through:
    1. Interpreter (NLU) — intent + entity extraction
    2. Planner — slot filling + next action planning
    3. Generator — response text generation

    Then passes the response to the TTS callback.
    """

    def __init__(self, config: Config, on_response: Callable[[str], None]):
        """
        Args:
            config: Application configuration.
            on_response: Callback invoked with the generated response text.
                         This is typically the TTS speak function.
        """
        self._config = config
        self._on_response = on_response

        # Brain components
        self._interpreter = Interpreter(config)
        self._planner = Planner()
        self._generator = Generator()

        # Conversation state
        self._history: list[ConversationTurn] = []
        self._chunk_buffer: list[str] = []
        self._last_chunk_time: float = 0.0
        self._chunk_timeout = 1.5  # seconds to wait before processing buffered chunks
        self._is_processing = False

    def load(self) -> None:
        """Load all brain component models."""
        logger.info("Loading Brain components...")
        self._interpreter.load()
        self._planner.load()
        logger.info("✅ Brain fully loaded and ready")

    def process_chunk(self, text: str) -> None:
        """Process an incoming text chunk from STT.

        Chunks are buffered and combined if they arrive in quick succession
        (within chunk_timeout). This allows multi-chunk utterances to be
        processed as a single turn.

        Args:
            text: Transcribed text chunk from STT.
        """
        current_time = time.time()

        # If there's a gap, process existing buffer first
        if (self._chunk_buffer and
                current_time - self._last_chunk_time > self._chunk_timeout):
            self._process_buffered_chunks()

        # Add to buffer
        self._chunk_buffer.append(text)
        self._last_chunk_time = current_time

        # Set a timer to process if no more chunks arrive
        # (handled in the main loop via flush_pending)

    def flush_pending(self) -> None:
        """Process any pending buffered chunks.

        Called periodically from the main loop to handle the case where
        the user stops speaking and no more chunks arrive.
        """
        if (self._chunk_buffer and
                time.time() - self._last_chunk_time > self._chunk_timeout):
            self._process_buffered_chunks()

    def _process_buffered_chunks(self) -> None:
        """Combine buffered chunks into a single turn and process."""
        if not self._chunk_buffer or self._is_processing:
            return

        self._is_processing = True

        # Combine chunks into a single utterance
        combined_text = " ".join(self._chunk_buffer)
        self._chunk_buffer.clear()

        logger.info(f"🗣️ Processing turn: \"{combined_text}\"")

        try:
            response = self._process_turn(combined_text)
            if response:
                # Add assistant turn to history
                self._history.append(ConversationTurn(
                    role="assistant",
                    text=response,
                    timestamp=time.time(),
                ))

                # Send to TTS
                self._on_response(response)

        except Exception as e:
            logger.error(f"Error processing turn: {e}", exc_info=True)
            # Fallback response
            fallback = "I'm sorry, I didn't catch that. Could you please repeat?"
            self._on_response(fallback)

        finally:
            self._is_processing = False

    def _process_turn(self, text: str) -> Optional[str]:
        """Process a complete user turn through the full pipeline.

        Args:
            text: Combined user utterance.

        Returns:
            Generated response text, or None if no response needed.
        """
        # 1. Interpret — NLU analysis
        nlu_result = self._interpreter.interpret(text)

        # Add user turn to history
        self._history.append(ConversationTurn(
            role="user",
            text=text,
            timestamp=time.time(),
            nlu_result=nlu_result,
        ))

        # 2. Plan — update slots and determine next action
        filled_slots = self._planner.update_slots(nlu_result)
        action = self._planner.get_next_action(nlu_result)

        logger.info(
            f"📋 Action: {action.action_type} → {action.prompt_key} "
            f"(stage={self._planner.stage.value})"
        )

        # 3. Generate — create response text
        response = self._generator.generate(action)

        return response

    @property
    def conversation_history(self) -> list[ConversationTurn]:
        """Full conversation history."""
        return self._history

    @property
    def is_conversation_complete(self) -> bool:
        """Whether the conversation has reached its end."""
        return self._planner.stage == ConversationStage.FAREWELL

    @property
    def filled_slots(self) -> dict[str, str]:
        """Currently filled slot values."""
        return self._planner.get_filled_slots()

    def reset(self) -> None:
        """Reset the conversation state for a new call."""
        self._history.clear()
        self._chunk_buffer.clear()
        self._planner.reset()
        self._is_processing = False
        logger.info("🔄 Conversation reset")
