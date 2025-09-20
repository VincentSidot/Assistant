"""Data contracts for the voice assistant pipeline."""

from dataclasses import dataclass
from typing import Optional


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


# Sentinel for shutdown
EOF = object()