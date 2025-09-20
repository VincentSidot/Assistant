"""TTS (Text-to-Speech) stage for the voice assistant pipeline."""

import queue

from core.types import LLMReply, EOF
from logger import get_logger
from stages.base import Stage

logger = get_logger(level="DEBUG")


class TTSStage(Stage):
    """
    Stub stage — connect your TTS engine here.
    Receives LLMReply, would play or emit audio bytes.
    """

    def __init__(self, in_q: queue.Queue, out_q: queue.Queue = None):
        super().__init__("TTS", in_q, out_q)

    def run(self):
        while not self._stop.is_set():
            item = self.in_q.get()
            if item is EOF:
                # end of pipeline
                break
            if not isinstance(item, LLMReply):
                continue
            logger.info(f"[LLM] {item.text}")
            # TODO: synthesize & play audio here.