"""
Voice Receptionist — Main Entry Point

Initializes all components, wires the pipeline (STT → Brain → TTS),
and runs the main event loop. Handles graceful shutdown.

Usage:
    python -m src.main                  # Mic input mode
    TEXT_MODE=true python -m src.main   # Text input mode (stdin)
"""

import signal
import sys
import time
import logging

from src.config import config
from src.utils.logging_config import setup_logging

logger = logging.getLogger("main")


def main():
    """Main entry point — start the Voice Receptionist."""

    # ---- Setup logging ----
    setup_logging(config.log_level)

    logger.info("=" * 60)
    logger.info("  🏥 Voice Receptionist — Starting Up")
    logger.info("=" * 60)

    # ---- Validate config ----
    config.validate()

    # ---- Initialize TTS ----
    from src.tts.speaker import Speaker
    speaker = Speaker(config)
    speaker.load()

    # ---- Initialize Brain ----
    from src.brain.orchestrator import Orchestrator
    orchestrator = Orchestrator(config, on_response=speaker.speak)
    orchestrator.load()

    # ---- Initialize STT ----
    if config.text_mode:
        from src.stt.transcriber import TextInputTranscriber
        transcriber = TextInputTranscriber(on_chunk=orchestrator.process_chunk)
        mic = None
    else:
        from src.stt.microphone import MicrophoneStream
        from src.stt.transcriber import Transcriber
        mic = MicrophoneStream()
        transcriber = Transcriber(config, on_chunk=orchestrator.process_chunk)

    # ---- Graceful shutdown handler ----
    shutdown_requested = False

    def _signal_handler(signum, frame):
        nonlocal shutdown_requested
        if shutdown_requested:
            logger.info("Force exit")
            sys.exit(1)
        shutdown_requested = True
        logger.info("\n🛑 Shutting down gracefully...")

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # ---- Start pipeline ----
    logger.info("")
    logger.info("🚀 Voice Receptionist is ready!")
    logger.info("   Speak into your microphone or type (if text mode)")
    logger.info("   Press Ctrl+C to stop")
    logger.info("")

    try:
        if config.text_mode:
            # Text mode — read from stdin
            transcriber.start()

            while not shutdown_requested:
                orchestrator.flush_pending()
                time.sleep(0.1)

                if orchestrator.is_conversation_complete:
                    logger.info("📞 Conversation complete!")
                    time.sleep(1)
                    break
        else:
            # Mic mode — start audio capture
            mic.start()
            transcriber.start(mic.audio_queue)

            while not shutdown_requested:
                orchestrator.flush_pending()
                time.sleep(0.1)

                if orchestrator.is_conversation_complete:
                    logger.info("📞 Conversation complete!")
                    time.sleep(2)
                    break

    except KeyboardInterrupt:
        pass
    finally:
        # ---- Cleanup ----
        logger.info("Cleaning up...")
        if not config.text_mode and mic:
            mic.stop()
        transcriber.stop()

        # Print final summary
        _print_summary(orchestrator)

        logger.info("👋 Voice Receptionist stopped. Goodbye!")


def _print_summary(orchestrator):
    """Print a summary of the conversation and collected information."""
    logger.info("")
    logger.info("=" * 60)
    logger.info("  📋 Conversation Summary")
    logger.info("=" * 60)

    filled = orchestrator.filled_slots
    if filled:
        for slot_name, value in filled.items():
            label = slot_name.replace("_", " ").title()
            logger.info(f"  {label}: {value}")
    else:
        logger.info("  No information collected.")

    logger.info("")
    logger.info(f"  Total turns: {len(orchestrator.conversation_history)}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
