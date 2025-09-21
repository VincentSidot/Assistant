"""TTS (Text-to-Speech) stage for the voice assistant pipeline."""

from collections.abc import Iterator
import queue

from core.types import AudioSegment, LLMReply, EOF
from stages.base import Stage
from piper import PiperVoice


def fetch_onnx_model(path: str):
    import os

    # Extract the path of the onnx model from the given folder path
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith(".onnx"):
                return os.path.join(root, file)


class TTSStage(Stage):
    """
    TTS stage that converts text to speech using Piper.
    Receives LLMReply, plays audio bytes.
    """

    def __init__(
        self,
        in_q: queue.Queue,
        out_q: queue.Queue,
        model_name: str = "siwis",
        interruption_coordinator=None,
    ):
        super().__init__(
            "TTS",
            in_q,
            out_q,
            expected_input_class=LLMReply,
            expected_output_class=AudioSegment,
            interruption_coordinator=interruption_coordinator,
        )
        self.voice = PiperVoice.load(fetch_onnx_model(f"data/{model_name}"))

    def do_work(self, llm_reply: LLMReply) -> Iterator[AudioSegment]:
        text = llm_reply.text
        self.logger.debug(f'Speaking: "{text}"')

        for rawChunk in self.voice.synthesize(text):
            chunk = rawChunk.audio_int16_array
            if len(chunk) == 0:
                continue  # nothing to yield here
            yield AudioSegment(data=chunk, t0=llm_reply.t0, t1=llm_reply.t1)
