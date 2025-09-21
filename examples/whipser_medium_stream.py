# whisper_medium_stream.py — Streaming transcription with WebRTC VAD (Whisper-Medium, transformers)
# Usage: uv run .\examples\whisper_medium_stream.py
#
# Install:
#   pip install "transformers>=4.41.0" torch sounddevice webrtcvad numpy soundfile

import os
import sys
import time
import queue
import threading
import collections

import numpy as np
import sounddevice as sd
import webrtcvad
import torch
from transformers import (
    AutoProcessor,
    AutoModelForSpeechSeq2Seq,
    TextIteratorStreamer,
)

# -------- logger (uses your project logger if available) --------
try:
    from ..logger import get_logger  # if running inside your package
except Exception:

    def get_logger(level="DEBUG"):
        class _L:
            def info(self, *a, **k):
                print(*a, **k)

            def debug(self, *a, **k):
                print(*a, **k)

            def error(self, *a, **k):
                print(*a, **k)

        return _L()


logger = get_logger(level="DEBUG")

# ---------------- Config ----------------
SAMPLE_RATE = 16000  # Whisper expects 16 kHz mono
FRAME_MS = 30  # WebRTC VAD supports 10/20/30 ms frames
FRAME_SAMP = SAMPLE_RATE * FRAME_MS // 1000
VAD_MODE = 3  # 0=least aggressive, 3=most aggressive
MAX_SEG_SEC = 15  # cut very long speech into chunks
PAUSE_TAIL = 0.5  # seconds of trailing audio after VAD says "silence"
MIN_SEC = 0.25  # ignore segments shorter than 250 ms
TARGET_LANG = "fr"  # set to None for auto language, else "fr", "en", ...

REPO_ID = "openai/whisper-medium"

# --------------- Model load ---------------
device = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)
model_dtype = (
    torch.float16
    if device == "cuda"
    else (torch.bfloat16 if device == "mps" else torch.float32)
)

processor = AutoProcessor.from_pretrained(REPO_ID)

model = (
    AutoModelForSpeechSeq2Seq.from_pretrained(
        REPO_ID,
        dtype=model_dtype,  # <- use 'dtype' (not deprecated torch_dtype)
        low_cpu_mem_usage=True,
    )
    .to(device)
    .eval()
)

# Prefer config flags over forced_decoder_ids
model.generation_config.task = "transcribe"
if TARGET_LANG:
    model.generation_config.language = TARGET_LANG

# -------------- Audio capture ---------------
audio_q = queue.Queue()


def audio_callback(indata, frames, time_info, status):
    if status:
        print(status, file=sys.stderr)
    # float32 [-1,1] -> int16 PCM bytes
    pcm16 = (np.clip(indata[:, 0], -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    audio_q.put(pcm16)


stream = sd.InputStream(
    channels=1,
    samplerate=SAMPLE_RATE,
    blocksize=FRAME_SAMP,
    dtype="float32",
    callback=audio_callback,
)


# --------------- VAD segmenter ---------------
def vad_segments():
    vad = webrtcvad.Vad(VAD_MODE)
    ring = collections.deque(maxlen=int(PAUSE_TAIL * 1000 // FRAME_MS))
    voiced_bytes = bytearray()
    in_voiced = False
    voiced_started = time.time()

    while True:
        frame = audio_q.get()
        if frame is None:
            break
        is_speech = vad.is_speech(frame, SAMPLE_RATE)

        if is_speech:
            if not in_voiced:
                voiced_bytes.extend(b"".join(ring))
                ring.clear()
                in_voiced = True
                voiced_started = time.time()
            voiced_bytes.extend(frame)
        else:
            if in_voiced:
                ring.append(frame)
                if (
                    len(ring) == ring.maxlen
                    or (time.time() - voiced_started) > MAX_SEG_SEC
                ):
                    voiced_bytes.extend(b"".join(ring))
                    ring.clear()
                    seg = bytes(voiced_bytes)
                    if (
                        len(seg) >= int(MIN_SEC * SAMPLE_RATE) * 2
                    ):  # 2 bytes per int16 sample
                        yield seg
                    voiced_bytes = bytearray()
                    in_voiced = False
            else:
                ring.append(frame)


# --------------- Whisper worker (streaming) ---------------
def transcribe_chunk_pcm16(pcm16_bytes: bytes) -> str:
    # PCM16 bytes -> float32 mono waveform in [-1, 1]
    audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    # 1) Extract log-mel features the way Whisper expects
    feats = processor.feature_extractor(
        audio, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_features.to(device)

    # 2) Stream decoded tokens for responsiveness
    streamer = TextIteratorStreamer(
        processor.tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    gen_kwargs = dict(
        input_features=feats,
        max_new_tokens=128,
        do_sample=False,
        num_beams=1,
        streamer=streamer,
    )

    with torch.inference_mode():
        th = threading.Thread(target=model.generate, kwargs=gen_kwargs)
        th.start()

        partial = []
        for tok in streamer:
            sys.stdout.write(tok)
            sys.stdout.flush()
            partial.append(tok)
        th.join()
        sys.stdout.write("\n")
        sys.stdout.flush()
        return "".join(partial).strip()


def transcribe_loop():
    print("🎙️  Listening… speak! (Ctrl+C to stop)")
    for chunk in vad_segments():
        try:
            start = time.time()
            text = transcribe_chunk_pcm16(chunk)
            logger.debug(f"Transcription time: {time.time() - start:.2f}s")
            if text:
                logger.info(f"Transcription: {text}")
            else:
                logger.debug("Empty segment skipped")
        except Exception as e:
            logger.error(f"[Whisper error] {e}")


# --------------- Run ---------------
try:
    with stream:
        worker = threading.Thread(target=transcribe_loop, daemon=True)
        worker.start()
        while worker.is_alive():
            time.sleep(0.1)
except KeyboardInterrupt:
    pass
finally:
    audio_q.put(None)
