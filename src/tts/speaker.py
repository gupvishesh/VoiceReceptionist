"""
Voice Receptionist — TTS Speaker Module

Converts generated text to speech and plays it on the system speaker.
Supports two backends:
  - GPU mode: Indic Parler TTS (high quality, streaming)
  - CPU mode: pyttsx3 fallback (low latency, offline)
"""

import logging
import threading
from typing import Optional

from src.config import Config

logger = logging.getLogger("tts")


class Speaker:
    """Text-to-Speech engine with GPU/CPU backend switching.

    On GPU: Uses Indic Parler TTS for high-quality, expressive speech.
    On CPU: Falls back to pyttsx3 for zero-latency offline speech.
    """

    def __init__(self, config: Config):
        self._config = config
        self._backend: Optional[_TTSBackend] = None
        self._lock = threading.Lock()
        self._is_speaking = False

    def load(self) -> None:
        """Load the appropriate TTS backend based on config."""
        if self._config.use_gpu and self._config.torch_device == "cuda":
            logger.info("Loading Indic Parler TTS (GPU mode)...")
            self._backend = _ParlerTTSBackend(self._config)
        else:
            logger.info(f"Loading {self._config.tts_cpu_fallback} (CPU fallback)...")
            self._backend = _Pyttsx3Backend(self._config)

        self._backend.load()
        logger.info("✅ TTS loaded successfully")

    def speak(self, text: str) -> None:
        """Convert text to speech and play it.

        Blocks until audio playback is complete.
        Thread-safe: concurrent calls are serialized.

        Args:
            text: The text to speak.
        """
        if not self._backend:
            self.load()

        with self._lock:
            self._is_speaking = True
            try:
                logger.info(f"🔊 Speaking: \"{text}\"")
                self._backend.speak(text)
            except Exception as e:
                logger.error(f"TTS error: {e}", exc_info=True)
            finally:
                self._is_speaking = False

    @property
    def is_speaking(self) -> bool:
        """Whether the speaker is currently playing audio."""
        return self._is_speaking


class _TTSBackend:
    """Abstract base for TTS backends."""

    def load(self) -> None:
        raise NotImplementedError

    def speak(self, text: str) -> None:
        raise NotImplementedError


class _ParlerTTSBackend(_TTSBackend):
    """Indic Parler TTS backend for GPU inference.

    Uses ai4bharat/indic-parler-tts with streaming for low time-to-first-audio.
    """

    def __init__(self, config: Config):
        self._config = config
        self._model = None
        self._tokenizer = None

    def load(self) -> None:
        """Load the Parler TTS model and tokenizer."""
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        model_name = self._config.tts_model
        logger.info(f"Loading Parler TTS model: {model_name}")

        self._model = ParlerTTSForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=self._config.model_cache_dir,
        ).to(self._config.torch_device)

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=self._config.model_cache_dir,
        )

        # Optimize with torch.compile if available
        try:
            self._model = torch.compile(self._model, mode="reduce-overhead")
            logger.info("Applied torch.compile optimization")
        except Exception as e:
            logger.warning(f"torch.compile not available: {e}")

        logger.info("Indic Parler TTS model loaded")

    def speak(self, text: str) -> None:
        """Generate speech from text and play it."""
        import torch
        import sounddevice as sd
        import numpy as np

        # Prepare inputs
        description = self._config.tts_voice_description
        description_tokens = self._tokenizer(
            description, return_tensors="pt"
        ).to(self._config.torch_device)

        prompt_tokens = self._tokenizer(
            text, return_tensors="pt"
        ).to(self._config.torch_device)

        # Generate audio
        with torch.no_grad():
            generation = self._model.generate(
                input_ids=description_tokens.input_ids,
                attention_mask=description_tokens.attention_mask,
                prompt_input_ids=prompt_tokens.input_ids,
                prompt_attention_mask=prompt_tokens.attention_mask,
            )

        # Convert to numpy and play
        audio_array = generation.cpu().numpy().squeeze()

        # Normalize audio
        if audio_array.max() > 0:
            audio_array = audio_array / np.max(np.abs(audio_array))

        # Get sample rate from model config
        sample_rate = self._model.config.sampling_rate

        # Play audio
        sd.play(audio_array, samplerate=sample_rate)
        sd.wait()  # Block until playback finishes


class _Pyttsx3Backend(_TTSBackend):
    """pyttsx3 TTS backend for CPU fallback.

    Lightweight, offline, zero-latency. Lower quality but works everywhere.
    """

    def __init__(self, config: Config):
        self._config = config
        self._engine = None

    def load(self) -> None:
        """Initialize the pyttsx3 engine."""
        import pyttsx3

        self._engine = pyttsx3.init()

        # Configure voice properties
        self._engine.setProperty("rate", 160)     # Words per minute
        self._engine.setProperty("volume", 0.9)   # Volume (0.0 to 1.0)

        # Try to set a female voice if available
        voices = self._engine.getProperty("voices")
        for voice in voices:
            if "female" in voice.name.lower() or voice.id.endswith("2"):
                self._engine.setProperty("voice", voice.id)
                logger.info(f"Selected voice: {voice.name}")
                break

        logger.info("pyttsx3 engine initialized")

    def speak(self, text: str) -> None:
        """Speak the text using pyttsx3."""
        if self._engine is None:
            self.load()

        self._engine.say(text)
        self._engine.runAndWait()
