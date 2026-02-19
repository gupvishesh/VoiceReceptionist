"""
Voice Receptionist — Microphone Capture Module

Continuously captures audio from the system microphone in a background thread.
Pushes raw audio frames into a queue for consumption by the transcriber.
"""

import queue
import threading
import logging
import numpy as np

logger = logging.getLogger("stt")

# Audio parameters matching Whisper's requirements
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION_MS = 100  # 100ms chunks
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)  # 1600 frames per chunk


class MicrophoneStream:
    """Continuous microphone audio stream running in a background thread.

    Captures audio at 16kHz mono and pushes frames into a queue.
    The transcriber consumes frames from this queue.
    """

    def __init__(self):
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
        self._is_running = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None

    @property
    def audio_queue(self) -> queue.Queue:
        """Queue containing audio chunks as numpy float32 arrays."""
        return self._audio_queue

    def start(self) -> None:
        """Start capturing audio from the microphone."""
        if self._is_running.is_set():
            logger.warning("Microphone is already running")
            return

        self._is_running.set()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="mic-capture",
            daemon=True,
        )
        self._thread.start()
        logger.info("🎤 Microphone capture started (16kHz, mono)")

    def stop(self) -> None:
        """Stop capturing audio and clean up resources."""
        self._is_running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("🎤 Microphone capture stopped")

    def _capture_loop(self) -> None:
        """Background thread: continuously read audio from mic."""
        try:
            import sounddevice as sd

            def _audio_callback(indata: np.ndarray, frames: int, time_info, status):
                """Called by sounddevice for each audio chunk."""
                if status:
                    logger.warning(f"Audio input status: {status}")
                if self._is_running.is_set():
                    # indata is (frames, channels) — squeeze to 1D
                    audio_chunk = indata[:, 0].copy()
                    try:
                        self._audio_queue.put_nowait(audio_chunk)
                    except queue.Full:
                        # Drop oldest chunk if queue is full
                        try:
                            self._audio_queue.get_nowait()
                        except queue.Empty:
                            pass
                        self._audio_queue.put_nowait(audio_chunk)

            self._stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=CHUNK_SIZE,
                callback=_audio_callback,
            )
            self._stream.start()
            logger.info("Audio stream opened successfully")

            # Keep thread alive while running
            while self._is_running.is_set():
                self._is_running.wait(timeout=0.1)

        except Exception as e:
            logger.error(f"Microphone capture error: {e}")
            self._is_running.clear()

    @property
    def is_running(self) -> bool:
        """Whether the mic capture is currently active."""
        return self._is_running.is_set()
