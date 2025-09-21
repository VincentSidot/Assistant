"""LLM (Large Language Model) stage for the voice assistant pipeline."""

import queue

from core.types import Transcript, LLMReply, EOF
from logger import get_logger
from stages.base import Stage
from openai import OpenAI
from config.settings import (
    OPENAI_API_KEY,
    OPENAI_API_BASE_URL,
    TARGET_LANG,
    LLM_MODEL_ID,
)

logger = get_logger(level="DEBUG", name="LLM")


def sentence_iterator(stream):
    buffer = ""
    for chunk in stream:
        for choice in chunk.choices:
            content = choice.delta.content
            if content is not None:
                buffer += content
                while "." in buffer:
                    sentence, buffer = buffer.split(".", 1)
                    yield sentence.strip() + "."

    if buffer:
        yield buffer.strip()


class LLMStage(Stage):
    """
    Stub stage — wire your chat model here.
    Receives Transcript, emits LLMReply.
    """

    def __init__(self, in_q: queue.Queue, out_q: queue.Queue):
        super().__init__("LLM", in_q, out_q)

        # Setup the openai connection here
        self.llm = OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_API_BASE_URL,
        )
        self.chat_history = [
            {
                "role": "system",
                "content": f"You are a helpful voice assistant. Respond \
                concisely like if you were speaking in a conversation. \
                The user will speak to you in {TARGET_LANG}, respond \
                accordingly.",
            }
        ]

    def run(self):
        while not self._stop.is_set():
            item = self.in_q.get()
            if item is EOF:
                self.out_q.put(EOF)
                break
            if not isinstance(item, Transcript):
                continue

            self.chat_history.append({"role": "user", "content": item.text})

            output = self.llm.chat.completions.create(
                model=LLM_MODEL_ID,
                messages=self.chat_history,
                max_tokens=500,
                temperature=0.7,
                stream=True,
            )

            assistant_output = ""

            for sentence in sentence_iterator(output):
                self.out_q.put(LLMReply(sentence, item.t0, item.t1))
                assistant_output += sentence

            self.chat_history.append({"role": "assistant", "content": assistant_output})
