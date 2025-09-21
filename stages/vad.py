"""VAD (Voice Activity Detection) stage for the voice assistant pipeline."""

import collections
import queue
import time

import webrtcvad

from config.settings import (
    VAD_MODE,
    PAUSE_TAIL,
    FRAME_MS,
    MAX_SEG_SEC,
    MIN_SEC,
    SAMPLE_RATE,
)
from core.types import PCM16Frame, SpeechChunk, EOF
from logger import get_logger
from stages.base import Stage

logger = get_logger(level="DEBUG", name="VAD")


class VADStage(Stage):
    def __init__(self, in_q: queue.Queue, out_q: queue.Queue):
        super().__init__("VAD", in_q, out_q)

    def run(self):
        vad = webrtcvad.Vad(VAD_MODE)
        ring = collections.deque(maxlen=int(PAUSE_TAIL * 1000 // FRAME_MS))

        voiced = bytearray()
        seg_t0 = None
        in_voiced = False
        voiced_started = 0.0

        while not self._stop.is_set():
            item = self.in_q.get()
            if item is EOF:
                self.out_q.put(EOF)
                break
            if not isinstance(item, PCM16Frame):
                continue

            frame = item.pcm
            is_speech = vad.is_speech(frame, SAMPLE_RATE)

            if is_speech:
                if not in_voiced:
                    # prepend buffered tail
                    if ring:
                        seg_t0 = ring[0].t0
                        for f in ring:
                            voiced.extend(f.pcm)
                    else:
                        seg_t0 = item.t0
                    ring.clear()
                    in_voiced = True
                    voiced_started = time.time()
                voiced.extend(frame)
                seg_t1 = item.t1
            else:
                if in_voiced:
                    ring.append(item)  # keep tail frames
                    # time or tail condition
                    if (
                        len(ring) == ring.maxlen
                        or (time.time() - voiced_started) > MAX_SEG_SEC
                    ):
                        for f in ring:
                            voiced.extend(f.pcm)
                            seg_t1 = f.t1
                        ring.clear()
                        # length filter
                        if len(voiced) >= int(MIN_SEC * SAMPLE_RATE) * 2:
                            self.out_q.put(
                                SpeechChunk(bytes(voiced), seg_t0 or 0.0, seg_t1)
                            )
                        voiced = bytearray()
                        in_voiced = False
                        seg_t0 = None
                else:
                    ring.append(item)
