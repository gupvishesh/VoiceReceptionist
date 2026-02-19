"""
Voice Receptionist — Transcriber Module

Uses Faster Whisper with built-in Silero VAD for real-time speech-to-text.
Detects pauses to produce natural text chunks and emits them via callback.
"""

import time
import queue
import threading
import logging
import numpy as np
from typing import Callable, Optional

from src.config import Config

logger = logging.getLogger("stt")

# Accumulation buffer: how many seconds of audio to batch before transcribing
ACCUMULATION_SECONDS = 2.0
SAMPLE_RATE = 16000


class Transcriber:
    """Real-time speech-to-text using Faster Whisper with VAD-based chunking.

    Consumes audio from a queue (fed by MicrophoneStream), runs VAD to detect
    speech segments, transcribes them with Whisper, and emits text chunks
    via a callback function.
    """

    def __init__(self, config: Config, on_chunk: Callable[[str], None]):
        """
        Args:
            config: Application configuration.
            on_chunk: Callback function invoked with each transcribed text chunk.
        """
        self._config = config
        self._on_chunk = on_chunk
        self._model = None
        self._is_running = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Audio accumulation buffer
        self._audio_buffer: list[np.ndarray] = []
        self._buffer_duration = 0.0  # seconds of audio in buffer

        # Silence tracking for chunk boundaries
        self._silence_start: Optional[float] = None
        self._min_silence_sec = config.vad_min_silence_ms / 1000.0

    def _load_model(self) -> None:
        """Load the Faster Whisper model."""
        from faster_whisper import WhisperModel

        logger.info(
            f"Loading Whisper model: {self._config.whisper_model_size} "
            f"(device={self._config.whisper_device}, "
            f"compute_type={self._config.whisper_compute_type})"
        )

        self._model = WhisperModel(
            self._config.whisper_model_size,
            device=self._config.whisper_device,
            compute_type=self._config.whisper_compute_type,
            download_root=self._config.model_cache_dir,
        )
        logger.info("✅ Whisper model loaded successfully")

    def start(self, audio_queue: queue.Queue) -> None:
        """Start the transcription loop in a background thread.

        Args:
            audio_queue: Queue of numpy float32 audio chunks from MicrophoneStream.
        """
        if self._is_running.is_set():
            logger.warning("Transcriber is already running")
            return

        # Load model on first start
        if self._model is None:
            self._load_model()

        self._is_running.set()
        self._thread = threading.Thread(
            target=self._transcription_loop,
            args=(audio_queue,),
            name="transcriber",
            daemon=True,
        )
        self._thread.start()
        logger.info("🎙️ Transcriber started — listening for speech...")

    def stop(self) -> None:
        """Stop the transcription loop."""
        self._is_running.clear()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        # Flush remaining buffer
        self._flush_buffer()
        logger.info("🎙️ Transcriber stopped")

    def _transcription_loop(self, audio_queue: queue.Queue) -> None:
        """Background thread: read audio chunks, accumulate, and transcribe.

        Uses a simple accumulation strategy:
        1. Collect audio until we have enough (ACCUMULATION_SECONDS)
        2. Run Whisper transcription with VAD filtering
        3. Emit text chunks via callback
        """
        while self._is_running.is_set():
            try:
                # Read audio chunk from queue (blocking with timeout)
                chunk = audio_queue.get(timeout=0.5)
                self._audio_buffer.append(chunk)
                self._buffer_duration += len(chunk) / SAMPLE_RATE

                # Check if we have enough audio to process
                if self._buffer_duration >= ACCUMULATION_SECONDS:
                    self._process_buffer()

            except queue.Empty:
                # No audio available — if we have buffered audio, process it
                if self._buffer_duration > 0.5:  # At least 500ms
                    self._process_buffer()
                continue
            except Exception as e:
                logger.error(f"Transcription error: {e}", exc_info=True)

    def _process_buffer(self) -> None:
        """Concatenate buffered audio and run transcription."""
        if not self._audio_buffer:
            return

        # Concatenate all buffered chunks into one array
        audio_data = np.concatenate(self._audio_buffer)
        self._audio_buffer.clear()
        self._buffer_duration = 0.0

        # Skip near-silent audio
        rms = float(np.sqrt(np.mean(audio_data ** 2)))
        if rms < 0.005:
            return

        # Run Whisper transcription with VAD filtering
        try:
            segments, info = self._model.transcribe(
                audio_data,
                language="en",
                beam_size=5,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": self._config.vad_min_silence_ms,
                    "speech_pad_ms": self._config.vad_speech_pad_ms,
                    "max_speech_duration_s": self._config.vad_max_speech_duration_s,
                },
                without_timestamps=True,
            )

            # Process each segment
            for segment in segments:
                text = segment.text.strip()
                if text and not self._is_noise(text):
                    logger.info(f"📝 Transcribed: \"{text}\"")
                    self._on_chunk(text)

        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}", exc_info=True)

    def _flush_buffer(self) -> None:
        """Process any remaining audio in the buffer."""
        if self._audio_buffer:
            self._process_buffer()

    @staticmethod
    def _is_noise(text: str) -> bool:
        """Filter out common Whisper hallucinations and noise.

        Args:
            text: Transcribed text to check.

        Returns:
            True if the text is likely noise/hallucination.
        """
        noise_patterns = {
            "thank you",
            "thanks for watching",
            "subscribe",
            "you",
            "bye",
            ".",
            "..",
            "...",
            "(music)",
            "[music]",
            "(applause)",
            "(silence)",
        }

        text_lower = text.lower().strip().rstrip(".")
        if text_lower in noise_patterns:
            return True

        # Too short to be meaningful (single character/word artifacts)
        if len(text_lower) < 2:
            return True

        return False


class TextInputTranscriber:
    """Fallback 'transcriber' that reads text from stdin instead of mic.

    Used when TEXT_MODE=true for testing without a microphone.
    """

    def __init__(self, on_chunk: Callable[[str], None]):
        self._on_chunk = on_chunk
        self._is_running = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self, audio_queue: Optional[queue.Queue] = None) -> None:
        """Start reading from stdin in a background thread."""
        self._is_running.set()
        self._thread = threading.Thread(
            target=self._input_loop,
            name="text-input",
            daemon=True,
        )
        self._thread.start()
        logger.info("⌨️ Text input mode — type your messages (Ctrl+C to quit)")

    def stop(self) -> None:
        """Stop reading input."""
        self._is_running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _input_loop(self) -> None:
        """Read lines from stdin and emit as text chunks."""
        while self._is_running.is_set():
            try:
                text = input("You: ").strip()
                if text:
                    logger.info(f"📝 Input: \"{text}\"")
                    self._on_chunk(text)
            except EOFError:
                logger.info("Input stream ended")
                self._is_running.clear()
                break
            except KeyboardInterrupt:
                self._is_running.clear()
                break
