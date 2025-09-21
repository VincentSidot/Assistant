"""LLM (Large Language Model) stage for the voice assistant pipeline."""

import queue
from collections.abc import Iterator
from typing import Optional
import re

from core.types import Transcript, LLMReply, EOF
from stages.base import Stage
from openai import OpenAI
from config.settings import (
    OPENAI_API_KEY,
    OPENAI_API_BASE_URL,
    TARGET_LANG,
    LLM_MODEL_ID,
)


# Sentence boundary: ., ?, !, ellipsis … (unicode), followed by space or EOL
_SENTENCE_END_RE = re.compile(r"([^\r\n]*?[\.!?…])(\s+|$)", flags=re.UNICODE)


def sentence_iterator(stream, should_interrupt, min_chunk_chars: Optional[int] = None):
    """
    Consume a token stream and yield sentence-like chunks.
    - Emits on punctuation boundaries (.?!…)
    - Also emits if buffer grows past `min_chunk_chars` to reduce latency
    - Checks `should_interrupt()` frequently to bail out
    """
    buffer = []
    buf_len = 0

    def flush_all():
        nonlocal buffer, buf_len
        if buf_len:
            chunk = "".join(buffer).strip()
            buffer = []
            buf_len = 0
            if chunk:
                yield chunk

    for chunk in stream:
        if should_interrupt():
            # Stop early on interruption
            yield from flush_all()
            return

        # Defensive: different SDKs expose delta in slightly different shapes
        # Try to pull incremental content; skip empty deltas
        try:
            choices = getattr(chunk, "choices", None) or []
            for choice in choices:
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                content = getattr(delta, "content", None)
                if not content:
                    continue
                buffer.append(content)
                buf_len += len(content)

                # Emit complete sentences greedily
                text = "".join(buffer)
                pos = 0
                out = []
                for m in _SENTENCE_END_RE.finditer(text):
                    out.append(text[pos : m.end(1)].strip())
                    pos = m.end(1)
                if out:
                    # Keep remainder in buffer
                    remainder = text[pos:]
                    buffer = [remainder]
                    buf_len = len(remainder)
                    for s in out:
                        if s:
                            yield s

                # If we've buffered quite a bit without punctuation, emit a chunk
                elif min_chunk_chars is not None and buf_len >= min_chunk_chars:
                    chunk_out = "".join(buffer).strip()
                    buffer = []
                    buf_len = 0
                    if chunk_out:
                        yield chunk_out

        except Exception:
            # If stream chunk shape changes unexpectedly, best-effort flush and continue
            continue

    # Flush any trailing text when stream ends
    tail = "".join(buffer).strip()
    if tail:
        yield tail


class LLMStage(Stage):
    """
    LLM stage that generates responses using OpenAI API.
    Receives Transcript, emits LLMReply.
    """

    def __init__(
        self, in_q: queue.Queue, out_q: queue.Queue, interruption_coordinator=None
    ):
        super().__init__(
            "LLM",
            in_q,
            out_q,
            expected_input_class=Transcript,
            expected_output_class=LLMReply,
            interruption_coordinator=interruption_coordinator,
        )

        # Setup the openai connection here
        self.llm = OpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_API_BASE_URL,
        )
        self.chat_history = [
            {
                "role": "system",
                "content": "You are a helpful voice assistant. Respond concisely"
                "like if you were speaking in a conversation. The user will speak"
                f"to you in {TARGET_LANG}, respond accordingly. Your goal is to"
                "respond to the user's queries and assist them as best as you can."
                "Keep your responses brief as you are only a voice assistant. Do"
                "not try to make connection with the user. If you are unsure"
                "about something, just say you don't know. Never break the"
                "fourth wall.",
            }
        ]

    def _append_message(self, role, text):
        self.chat_history.append({"role": role, "content": text})

    def _append_user_message(self, text):
        self._append_message("user", text)

    def _append_assistant_message(self, text):
        self._append_message("assistant", text)

    def init(self, message: str):
        with self._busy():
            # Initialize the chat history with an assistant message
            self._append_assistant_message(message)
            # Send the initial message as an LLMReply with t0 and t1 as 0.0
            self._send(LLMReply(message, 0.0, 0.0))  # Trigger the tts pipeline

    def do_work(self, transcript: Transcript) -> Iterator[LLMReply]:
        self._append_user_message(transcript.text)
        output = self.llm.chat.completions.create(
            model=LLM_MODEL_ID,
            messages=self.chat_history,
            max_tokens=500,
            temperature=0.7,
            stream=True,
        )

        assistant_accum = []
        is_interrupted = False

        for sentence in sentence_iterator(output, self._should_interrupt):
            if self._should_interrupt():
                self.logger.debug("Interruption detected, stopping LLM response.")
                is_interrupted = True
                break
            assistant_accum.append(sentence)
            yield LLMReply(sentence, transcript.t0, transcript.t1)

        if not is_interrupted:
            # Append final assistant message to chat history
            final_text = " ".join(assistant_accum).strip()
            if final_text:
                self._append_assistant_message(final_text)
