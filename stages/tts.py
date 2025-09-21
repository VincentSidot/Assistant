"""TTS (Text-to-Speech) stage for the voice assistant pipeline."""

import queue

from core.types import LLMReply, EOF
from logger import get_logger
from stages.base import Stage
from piper import PiperVoice
import sounddevice as sd

logger = get_logger(level="DEBUG", name="TTS")


def fetch_onnx_model(path: str):
    import os

    # Extract the path of the onnx model from the given folder path
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".onnx"):
                return os.path.join(root, file)


class TTSStage(Stage):
    """
    Stub stage — connect your TTS engine here.
    Receives LLMReply, would play or emit audio bytes.
    """

    def __init__(
        self,
        in_q: queue.Queue,
        out_q: queue.Queue = None,
        model_name: str = "siwis",
        sample_rate: int = 22050,
    ):
        super().__init__("TTS", in_q, out_q)
        self.sample_rate = sample_rate
        self.voice = PiperVoice.load(fetch_onnx_model(f"data/{model_name}"))

    def run(self):
        with sd.RawOutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=0,
        ) as stream:
            while not self._stop.is_set():
                item = self.in_q.get()
                if item is EOF:
                    # end of pipeline
                    break
                if not isinstance(item, LLMReply):
                    continue

                text = item.text
                logger.debug(f'Speaking: "{text}"')

                for rawChunk in self.voice.synthesize(text):
                    chunk = rawChunk.audio_int16_array
                    stream.write(chunk)
