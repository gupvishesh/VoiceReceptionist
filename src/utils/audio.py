"""
Voice Receptionist — Audio Utilities

Common audio helpers for recording, playback, and format conversion.
"""

import numpy as np
import logging

logger = logging.getLogger("audio")

# Audio constants
SAMPLE_RATE = 16000       # 16kHz for Whisper
CHANNELS = 1              # Mono
SAMPLE_WIDTH = 2          # 16-bit (2 bytes)
CHUNK_SIZE = 1024          # Frames per buffer


def audio_bytes_to_numpy(audio_bytes: bytes) -> np.ndarray:
    """Convert raw PCM audio bytes to numpy float32 array.

    Args:
        audio_bytes: Raw PCM 16-bit audio data.

    Returns:
        Normalized float32 numpy array in [-1, 1] range.
    """
    audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
    return audio_array.astype(np.float32) / 32768.0


def numpy_to_audio_bytes(audio_array: np.ndarray) -> bytes:
    """Convert numpy float32 array back to PCM bytes.

    Args:
        audio_array: Float32 numpy array in [-1, 1] range.

    Returns:
        Raw PCM 16-bit audio bytes.
    """
    audio_int16 = (audio_array * 32768.0).astype(np.int16)
    return audio_int16.tobytes()


def calculate_rms(audio_array: np.ndarray) -> float:
    """Calculate Root Mean Square (volume level) of audio.

    Args:
        audio_array: Audio data as numpy array.

    Returns:
        RMS value (0.0 = silence, 1.0 = max volume).
    """
    return float(np.sqrt(np.mean(audio_array ** 2)))
