"""Audio player stage for the voice assistant pipeline."""

import contextlib
import queue
import threading
import time
import sounddevice as sd

from core.types import AudioSegment
from stages.base import Stage


class AudioPlayerStage(Stage):
    """
    Audio player stage that plays raw int16 PCM bytes.
    Receives AudioSegment, writes to the audio device asynchronously.
    """

    def __init__(
        self,
        in_q: queue.Queue,
        out_q: queue.Queue | None = None,
        sample_rate: int = 22050,
        interruption_coordinator=None,
    ):
        super().__init__(
            "AudioPlayer",
            in_q,
            out_q,
            expected_input_class=AudioSegment,
            expected_output_class=None,  # sink stage
            interruption_coordinator=interruption_coordinator,
        )
        self.sample_rate = sample_rate
        self.stream = None

    @contextlib.contextmanager
    def context(self):
        with sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=0,
        ) as stream:
            self.stream = stream
            try:
                yield
            finally:
                self.stream = None

    def _is_busy(self):
        return self.stream is not None and self.stream.active and self.stream.writable()

    def on_interruption(self):
        # On interruption, stop the stream to cut ongoing playback
        if self.stream is not None:
            try:
                self.stream.abort()
                self.stream.start()  # restart to be ready for next playback
            except Exception:
                pass

    def do_work(self, audio_segment: AudioSegment) -> None:
        data = audio_segment.data
        if len(data) == 0:
            return None  # nothing to play here

        # If an interruption just arrived, cut immediately
        if self._interrupted_level() or self._interruption_edge():
            # Drop queued/ongoing audio by aborting and restarting the stream
            try:
                self.stream.abort()
                self.stream.start()
            except Exception:
                pass
            return None

        # Write bytes to the device (async playback)
        self.stream.write(data)
        return None

    def on_eof(self):
        # Optionally stop/flush on shutdown
        if self.stream is not None:
            try:
                self.stream.stop()
                sd.wait()  # waits for all streams to become inactive
            except Exception:
                pass
