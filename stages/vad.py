"""VAD (Voice Activity Detection) stage for the voice assistant pipeline."""

import collections
import queue
from collections.abc import Iterator
import contextlib

import webrtcvad

from config.settings import (
    VAD_MODE,
    PAUSE_TAIL,
    FRAME_MS,
    MAX_SEG_SEC,
    MIN_SEC,
    SAMPLE_RATE,
)
from core.types import PCM16Frame, SpeechChunk
from stages.base import Stage


class VADStage(Stage):
    def __init__(
        self, in_q: queue.Queue, out_q: queue.Queue, interruption_coordinator=None
    ):
        super().__init__(
            "VAD",
            in_q,
            out_q,
            expected_input_class=PCM16Frame,
            expected_output_class=SpeechChunk,
            interruption_coordinator=interruption_coordinator,
            should_listen_for_interrupt=False,  # VAD does not listen to interrupts
        )

    def prepare(self):
        # webrtcvad requires 16-bit mono PCM at 8/16/32/48 kHz and frame sizes of 10/20/30 ms
        if FRAME_MS not in (10, 20, 30):
            self.logger.warning(
                f"FRAME_MS={FRAME_MS} not in {{10,20,30}}; VAD may misbehave."
            )
        self.vad = webrtcvad.Vad(VAD_MODE)

        # Tail buffer to include a bit of trailing silence with voiced segments
        self.ring = collections.deque(maxlen=int(PAUSE_TAIL * 1000 // FRAME_MS))

        # State
        self.voiced = bytearray()
        self.seg_t0 = None
        self.seg_t1 = None
        self.in_voiced = False
        self.attack_frames = 2  # ~20–60 ms depending on FRAME_MS
        self._voiced_run = 0

    def _close_segment_if_ready(self, raw_data: PCM16Frame) -> Iterator[SpeechChunk]:
        """
        Called when in_voiced and the current frame is unvoiced.
        Decides whether to close the segment (tail filled or max duration exceeded).
        """
        # Keep tail frames while we're in a voiced segment
        self.ring.append(raw_data)

        # Close if tail full OR max segment duration exceeded
        max_duration_exceeded = (
            raw_data.t1 - (self.seg_t0 or raw_data.t1)
        ) > MAX_SEG_SEC
        tail_full = len(self.ring) == self.ring.maxlen

        if tail_full or max_duration_exceeded:
            for f in self.ring:
                self.voiced.extend(f.pcm)
                self.seg_t1 = f.t1
            self.ring.clear()

            # Duration-based minimal length filter
            duration = (
                (self.seg_t1 - (self.seg_t0 or self.seg_t1)) if self.seg_t1 else 0.0
            )
            if duration >= MIN_SEC:
                yield SpeechChunk(bytes(self.voiced), self.seg_t0 or 0.0, self.seg_t1)

            # Reset state
            self.voiced = bytearray()
            self.in_voiced = False
            self.seg_t0 = None
            self.seg_t1 = None

    @contextlib.contextmanager
    def _busy(self):
        """VAD stage does not support interruption, he is in charge of interrupting others."""
        yield

    def do_work(self, raw_data: PCM16Frame) -> Iterator[SpeechChunk]:
        frame = raw_data.pcm
        is_speech = self.vad.is_speech(frame, SAMPLE_RATE)

        # onset hysteresis
        self._voiced_run = (self._voiced_run + 1) if is_speech else 0
        speech_started_now = (not self.in_voiced) and (
            self._voiced_run >= self.attack_frames
        )

        if is_speech:
            # Speech just started: fire a single interruption and initialize the segment
            if speech_started_now:
                if self._is_busy():
                    self.logger.debug("🔇 Interrupting ongoing LLM/TTS work")
                    self._interrupt()
                # else:
                # self.logger.debug("Nobody is busy, no interruption needed")

                # Prepend buffered tail (pre-roll)
                if self.ring:
                    self.seg_t0 = self.ring[0].t0
                    for f in self.ring:
                        self.voiced.extend(f.pcm)
                else:
                    self.seg_t0 = raw_data.t0
                self.ring.clear()
                self.in_voiced = True

            # Extend the ongoing voiced segment
            self.voiced.extend(frame)
            self.seg_t1 = raw_data.t1

        else:
            # Currently in a voiced segment: decide if it should be closed
            if self.in_voiced:
                yield from self._close_segment_if_ready(raw_data)
            else:
                # Idle: keep tail frames to provide context before next speech start
                self.ring.append(raw_data)

    def on_eof(self):
        """
        Flush any pending voiced segment on EOF.
        Called by the base Stage just before the run loop terminates.
        """
        if self.in_voiced:
            # Append tail we have buffered
            for f in self.ring:
                self.voiced.extend(f.pcm)
                self.seg_t1 = f.t1
            self.ring.clear()

            # Emit if long enough
            duration = (
                (self.seg_t1 - (self.seg_t0 or self.seg_t1)) if self.seg_t1 else 0.0
            )
            if duration >= MIN_SEC and self.out_q is not None:
                try:
                    self.out_q.put_nowait(
                        SpeechChunk(bytes(self.voiced), self.seg_t0 or 0.0, self.seg_t1)
                    )
                except Exception:
                    pass

        # Reset state
        self.voiced = bytearray()
        self.in_voiced = False
        self.seg_t0 = None
        self.seg_t1 = None
        self.ring.clear()
