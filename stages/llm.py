"""LLM (Large Language Model) stage for the voice assistant pipeline."""

import queue

from core.types import Transcript, LLMReply, EOF
from logger import get_logger
from stages.base import Stage

logger = get_logger(level="DEBUG")


class LLMStage(Stage):
    """
    Stub stage — wire your chat model here.
    Receives Transcript, emits LLMReply.
    """

    def __init__(self, in_q: queue.Queue, out_q: queue.Queue):
        super().__init__("LLM", in_q, out_q)

    def run(self):
        while not self._stop.is_set():
            item = self.in_q.get()
            if item is EOF:
                self.out_q.put(EOF)
                break
            if not isinstance(item, Transcript):
                continue
            # TODO: call your real LLM here.
            reply = f"⟪echo⟫ {item.text}"
            self.out_q.put(LLMReply(reply, item.t0, item.t1))