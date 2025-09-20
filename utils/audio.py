"""Audio utilities for the voice assistant."""

import numpy as np

from config.settings import SAMPLE_RATE


def float32_to_pcm16(float32_array):
    """Convert float32 audio array to PCM16 bytes."""
    return (np.clip(float32_array, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def pcm16_to_float32(pcm16_bytes):
    """Convert PCM16 bytes to float32 audio array."""
    return np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0