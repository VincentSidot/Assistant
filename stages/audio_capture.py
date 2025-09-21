"""Audio capture stage for the voice assistant pipeline."""

import queue
import time

import numpy as np
import sounddevice as sd

from config.settings import SAMPLE_RATE, FRAME_SAMP
from core.types import PCM16Frame
from stages.base import Stage


class AudioCaptureStage(Stage):
    def __init__(self, out_q: queue.Queue):
        super().__init__(
            "AudioCapture",
            None,
            out_q,
            expected_input_class=None,
            expected_output_class=PCM16Frame,
            interruption_coordinator=None,
        )
        self._stream: sd.InputStream = None
        self._samples_sent = 0

    def _callback(self, indata, frames, time_info, status):
        if status:
            self.logger.warning(status)
        # float32 -> int16 bytes
        pcm16 = (np.clip(indata[:, 0], -1.0, 1.0) * 32767).astype(np.int16).tobytes()
        # timestamps based on emitted sample count
        t0 = self._samples_sent / SAMPLE_RATE
        t1 = t0 + frames / SAMPLE_RATE
        self._samples_sent += frames
        # MUST NOT block in sounddevice callback
        try:
            self.out_q.put_nowait(PCM16Frame(pcm16, t0, t1))
        except queue.Full:
            # drop on backpressure (better than blocking the callback)
            pass

    # Override run method completely here.
    def run(self):
        self._stream = sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMP,
            dtype="float32",
            callback=self._callback,
        )
        self.logger.info("🎙️  Listening… speak! (Ctrl+C to stop)")
        with self._stream:
            while not self._stop.is_set():
                time.sleep(0.05)
