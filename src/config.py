"""
Voice Receptionist — Configuration Module

Reads environment variables and provides a typed Config dataclass
used by all components. Supports GPU/CPU auto-detection.
"""

import os
import logging
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()


def _parse_bool(value: str) -> bool:
    """Parse string to boolean."""
    return value.lower() in ("true", "1", "yes")


@dataclass
class Config:
    """Central configuration for all Voice Receptionist components."""

    # ---- Device ----
    use_gpu: bool = field(default_factory=lambda: _parse_bool(os.getenv("USE_GPU", "false")))

    # ---- STT (Faster Whisper) ----
    whisper_model_size: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL_SIZE", "base"))
    whisper_compute_type: str = field(default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "int8"))
    vad_min_silence_ms: int = field(default_factory=lambda: int(os.getenv("VAD_MIN_SILENCE_MS", "500")))
    vad_speech_pad_ms: int = field(default_factory=lambda: int(os.getenv("VAD_SPEECH_PAD_MS", "200")))
    vad_max_speech_duration_s: float = field(
        default_factory=lambda: float(os.getenv("VAD_MAX_SPEECH_DURATION_S", "15"))
    )

    # ---- NLU (Brain - Interpreter) ----
    nlu_model: str = field(default_factory=lambda: os.getenv("NLU_MODEL", "cross-encoder/nli-deberta-v3-small"))
    nlu_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("NLU_CONFIDENCE_THRESHOLD", "0.6"))
    )
    spacy_model: str = field(default_factory=lambda: os.getenv("SPACY_MODEL", "en_core_web_sm"))

    # ---- TTS ----
    tts_model: str = field(default_factory=lambda: os.getenv("TTS_MODEL", "ai4bharat/indic-parler-tts"))
    tts_voice_description: str = field(
        default_factory=lambda: os.getenv(
            "TTS_VOICE_DESCRIPTION",
            "A female speaker delivers a clear, professional, and warm message in a conversational tone.",
        )
    )
    tts_cpu_fallback: str = field(default_factory=lambda: os.getenv("TTS_CPU_FALLBACK", "coqui"))
    coqui_model_name: str = field(default_factory=lambda: os.getenv("COQUI_MODEL_NAME", "tts_models/en/vctk/vits"))

    # ---- General ----
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    text_mode: bool = field(default_factory=lambda: _parse_bool(os.getenv("TEXT_MODE", "false")))
    model_cache_dir: str = field(default_factory=lambda: os.getenv("MODEL_CACHE_DIR", "./models"))

    @property
    def whisper_device(self) -> str:
        """Compute device for Whisper model."""
        if self.use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
            except ImportError:
                pass
        return "cpu"

    @property
    def torch_device(self) -> str:
        """Compute device for PyTorch models (NLU, TTS)."""
        if self.use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
            except ImportError:
                pass
        return "cpu"

    def validate(self) -> None:
        """Validate configuration and log warnings."""
        logger = logging.getLogger("config")

        if self.use_gpu and self.whisper_device == "cpu":
            logger.warning(
                "USE_GPU=true but CUDA is not available. Falling back to CPU."
            )

        valid_whisper_sizes = {"tiny", "base", "small", "medium", "large-v3"}
        if self.whisper_model_size not in valid_whisper_sizes:
            logger.warning(
                f"Unknown WHISPER_MODEL_SIZE '{self.whisper_model_size}'. "
                f"Valid options: {valid_whisper_sizes}"
            )

        valid_compute_types = {"int8", "float16", "int8_float16", "float32"}
        if self.whisper_compute_type not in valid_compute_types:
            logger.warning(
                f"Unknown WHISPER_COMPUTE_TYPE '{self.whisper_compute_type}'. "
                f"Valid options: {valid_compute_types}"
            )

        logger.info(f"Device: {'GPU (CUDA)' if self.use_gpu and self.whisper_device == 'cuda' else 'CPU'}")
        logger.info(f"Whisper model: {self.whisper_model_size} ({self.whisper_compute_type})")
        logger.info(f"NLU model: {self.nlu_model}")
        logger.info(f"TTS: {'Indic Parler' if self.use_gpu else 'Coqui TTS'}")
        logger.info(f"Text mode: {self.text_mode}")


# Singleton config instance
config = Config()
