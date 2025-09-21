"""Main pipeline orchestration for the voice assistant."""

import queue
import threading
import time

from config.settings import TARGET_LANG
from core.types import EOF
from logger import get_logger
from stages.audio_capture import AudioCaptureStage
from stages.vad import VADStage
from stages.asr import VoxtralTranscribeStage
from stages.llm import LLMStage
from stages.tts import TTSStage

logger = get_logger(level="DEBUG", name="Pipeline")


def create_pipeline():
    """Create and connect all pipeline stages."""
    # Queues between stages (size tunes backpressure)
    q_pcm = queue.Queue(maxsize=64)  # Audio PCM data
    q_vad = queue.Queue(maxsize=16)  # VAD segments
    q_asr = queue.Queue(maxsize=16)  # ASR results
    q_llm = queue.Queue(maxsize=16)  # LLM prompts

    capture = AudioCaptureStage(out_q=q_pcm)  # Audio capture stage
    vad = VADStage(in_q=q_pcm, out_q=q_vad)  # VAD stage
    asr = VoxtralTranscribeStage(
        in_q=q_vad, out_q=q_asr, language=TARGET_LANG
    )  # ASR stage
    llm = LLMStage(in_q=q_asr, out_q=q_llm)  # LLM stage
    tts = TTSStage(in_q=q_llm)  # TTS stage

    return [capture, vad, asr, llm, tts]


def start_pipeline(stages):
    """Start all pipeline stages."""
    for stage in stages:
        stage.start()


def stop_pipeline(stages):
    """Stop all pipeline stages in order."""
    # orderly shutdown from head to tail
    for stage in stages:
        stage.stop()
    for stage in stages:
        stage.join()
