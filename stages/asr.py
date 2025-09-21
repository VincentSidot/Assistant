"""Voxtral ASR (Automatic Speech Recognition) stage for the voice assistant pipeline."""

import os
import queue
import tempfile
import time

import numpy as np
import soundfile as sf
import torch
from transformers import (
    VoxtralForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)

from config.settings import (
    VOICE_ASSISTANT_MODEL_ID,
    TARGET_LANG,
    VOXSTRAL_GEN_KW,
    SAMPLE_RATE,
)
from core.types import SpeechChunk, Transcript, EOF
from logger import get_logger
from stages.base import Stage

logger = get_logger(level="DEBUG", name="VoxtralASR")


class VoxtralTranscribeStage(Stage):
    def __init__(self, in_q: queue.Queue, out_q: queue.Queue, language: str):
        super().__init__("VoxtralASR", in_q, out_q)
        self.language = language
        # init model once here
        device = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        compute_dtype = (
            torch.bfloat16
            if (device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self.dtype = (
            compute_dtype
            if device == "cuda"
            else (torch.bfloat16 if device == "mps" else torch.float32)
        )
        self.device = device

        self.processor = AutoProcessor.from_pretrained(VOICE_ASSISTANT_MODEL_ID)
        if device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            self.model = VoxtralForConditionalGeneration.from_pretrained(
                VOICE_ASSISTANT_MODEL_ID,
                quantization_config=bnb_config,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        else:
            self.model = VoxtralForConditionalGeneration.from_pretrained(
                VOICE_ASSISTANT_MODEL_ID,
                dtype=self.dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        self.model.eval()

    def _transcribe(self, chunk: SpeechChunk) -> str:
        # Write a temp WAV path (Windows-safe), then call processor
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            # bytes -> float32 array for writing (libsndfile wants array)
            audio_np = (
                np.frombuffer(chunk.pcm, dtype=np.int16).astype(np.float32) / 32768.0
            )
            sf.write(path, audio_np, SAMPLE_RATE, subtype="PCM_16")

            inputs = self.processor.apply_transcription_request(
                language=TARGET_LANG,
                audio=path,
                model_id=VOICE_ASSISTANT_MODEL_ID,
            ).to(self.device, dtype=self.dtype)

            with torch.inference_mode():
                outputs = self.model.generate(**inputs, **VOXSTRAL_GEN_KW)
            decoded = self.processor.batch_decode(
                outputs[:, inputs.input_ids.shape[1] :],
                skip_special_tokens=True,
            )
            return decoded[0].strip()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass

    def run(self):
        while not self._stop.is_set():
            item = self.in_q.get()
            if item is EOF:
                self.out_q.put(EOF)
                break
            if not isinstance(item, SpeechChunk):
                continue
            try:
                t0 = time.time()
                text = self._transcribe(item)
                dt = time.time() - t0
                if text:
                    logger.info(f"[ASR {dt:.2f}s] {text}")
                    self.out_q.put(Transcript(text, item.t0, item.t1))
                else:
                    # forward empty? up to you; here we skip
                    pass
            except Exception as e:
                logger.error(f"Voxtral error '{e}'")
