"""Base stage for the voice assistant pipeline."""

import queue
import threading
import time
from typing import Optional

from core.types import EOF
from logger import get_logger

logger = get_logger(level="DEBUG", name="StageBase")


class Stage:
    def __init__(
        self, name: str, in_q: Optional[queue.Queue], out_q: Optional[queue.Queue]
    ):
        self.name = name
        self.in_q = in_q
        self.out_q = out_q
        self._thr: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self):
        self._thr = threading.Thread(target=self.run, name=self.name, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        # push sentinel downstream to help unwinding
        if self.out_q is not None:
            try:
                self.out_q.put_nowait(EOF)
            except Exception:
                pass

    def join(self):
        if self._thr:
            self._thr.join()

    def run(self):
        raise NotImplementedError
