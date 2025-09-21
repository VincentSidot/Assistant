"""Main pipeline orchestration for the voice assistant."""

import queue

from typing import Optional

from config.settings import TARGET_LANG
from core.types import EOF
from logger import get_logger
from stages.audio_capture import AudioCaptureStage
from stages.audio_player import AudioPlayerStage
from stages.vad import VADStage
from stages.asr import VoxtralTranscribeStage
from stages.llm import LLMStage
from stages.tts import TTSStage
from core.interruption import InterruptionCoordinator

logger = get_logger(level="DEBUG", name="Pipeline")


def create_pipeline(is_interruptible=True, tts_model_name: Optional[str] = None):
    """Create and connect all pipeline stages."""
    # Queues between stages (size tunes backpressure)
    q_pcm = queue.Queue(maxsize=64)  # Audio PCM data
    q_vad = queue.Queue(maxsize=16)  # VAD segments
    q_asr = queue.Queue(maxsize=16)  # ASR results
    q_llm = queue.Queue(maxsize=16)  # LLM prompts
    q_spe = queue.Queue(maxsize=16)  # TTS audio segments

    # Create interruption coordinator
    if is_interruptible:
        interruption_coordinator = InterruptionCoordinator()
    else:
        interruption_coordinator = None

    if tts_model_name is None:
        tts_model_name = "siwis"  # default TTS model

    capture = AudioCaptureStage(out_q=q_pcm)  # Audio capture stage
    vad = VADStage(
        in_q=q_pcm, out_q=q_vad, interruption_coordinator=interruption_coordinator
    )  # VAD stage
    asr = VoxtralTranscribeStage(
        in_q=q_vad, out_q=q_asr, language=TARGET_LANG
    )  # ASR stage
    llm = LLMStage(
        in_q=q_asr, out_q=q_llm, interruption_coordinator=interruption_coordinator
    )  # LLM stage
    tts = TTSStage(
        in_q=q_llm,
        out_q=q_spe,
        interruption_coordinator=interruption_coordinator,
        model_name=tts_model_name,
    )  # TTS stage
    player = AudioPlayerStage(
        in_q=q_spe, interruption_coordinator=interruption_coordinator
    )  # Audio player stage

    logger.info("Pipeline created.")
    if is_interruptible:
        logger.debug("Interruption coordinator enabled.")
    else:
        logger.debug("Interruption coordinator disabled.")

    return [capture, vad, asr, llm, tts, player], interruption_coordinator


def start_pipeline(stages, initial_message: Optional[str] = None):
    """Start all pipeline stages."""
    llm_stage_idx = None
    for idx, stage in enumerate(stages):
        if isinstance(stage, LLMStage):
            llm_stage_idx = idx
        stage.start()

    if initial_message:
        # Initialize the LLM stage with the initial message
        if llm_stage_idx is not None:
            # Okay to call init() because everybody is started already
            stages[llm_stage_idx].init(initial_message)
        else:
            logger.warning("No LLM stage found to initialize with the initial message.")


def stop_pipeline(stages):
    """Stop all pipeline stages in order."""
    # orderly shutdown from head to tail
    for stage in stages:
        stage.stop()
    for stage in stages:
        stage.join()
