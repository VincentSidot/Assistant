"""Data contracts for the voice assistant pipeline."""

from dataclasses import dataclass
import numpy as np


@dataclass
class PCM16Frame:
    pcm: bytes
    t0: float  # seconds, frame start
    t1: float  # seconds, frame end


@dataclass
class SpeechChunk:
    pcm: bytes
    t0: float
    t1: float


@dataclass
class Transcript:
    text: str
    t0: float
    t1: float


@dataclass
class LLMReply:
    text: str
    t0: float
    t1: float


@dataclass
class AudioSegment:
    data: np.ndarray  # Audio data as a NumPy array
    t0: float  # Start time in seconds
    t1: float  # End time in seconds


# Sentinel for shutdown
EOF = object()
