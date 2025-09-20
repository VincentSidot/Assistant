# pipeline_asr.py
# pip install "transformers>=4.54.0" torch sounddevice webrtcvad numpy soundfile mistral_common[audio]
import os
import sys
import time
import queue
import threading
import collections
import tempfile
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd
import webrtcvad
import soundfile as sf
import torch
from transformers import (
    VoxtralForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)
from logger import get_logger

logger = get_logger(level="DEBUG")


# ---------- Config ----------
SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMP = SAMPLE_RATE * FRAME_MS // 1000
VAD_MODE = 3
MAX_SEG_SEC = 10  # keep chunks shorter for latency/VRAM
PAUSE_TAIL = 0.35  # trailing audio after VAD says silence
MIN_SEC = 0.25  # ignore tiny blips
TARGET_LANG = "fr"
REPO_ID = "mistralai/Voxtral-Mini-3B-2507"

# Generation flags (deterministic, short)
GEN_KW = dict(
    max_new_tokens=128,
    do_sample=False,
    num_beams=1,
)


# ---------- Data contracts ----------
@dataclass
class PCM16Frame:
    pcm: bytes
    t0: float  # seconds, frame start
    t1: float  # seconds, frame end


@dataclass
class SpeechChunk:
    pcm: bytes
    t0: float
    t1: float


@dataclass
class Transcript:
    text: str
    t0: float
    t1: float


@dataclass
class LLMReply:
    text: str
    t0: float
    t1: float


# Sentinel for shutdown
EOF = object()


# ---------- Stage base ----------
class Stage:
    def __init__(
        self, name: str, in_q: Optional[queue.Queue], out_q: Optional[queue.Queue]
    ):
        self.name = name
        self.in_q = in_q
        self.out_q = out_q
        self._thr: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self):
        self._thr = threading.Thread(target=self.run, name=self.name, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop.set()
        # push sentinel downstream to help unwinding
        if self.out_q is not None:
            try:
                self.out_q.put_nowait(EOF)
            except Exception:
                pass

    def join(self):
        if self._thr:
            self._thr.join()

    def run(self):
        raise NotImplementedError


# ---------- Audio capture (mic → PCM16Frame) ----------
class AudioCaptureStage(Stage):
    def __init__(self, out_q: queue.Queue):
        super().__init__("AudioCapture", None, out_q)
        self._stream: Optional[sd.InputStream] = None
        self._samples_sent = 0

    def _callback(self, indata, frames, time_info, status):
        if status:
            logger.warning(status)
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

    def run(self):
        self._stream = sd.InputStream(
            channels=1,
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMP,
            dtype="float32",
            callback=self._callback,
        )
        logger.info("🎙️  Listening… speak! (Ctrl+C to stop)")
        with self._stream:
            while not self._stop.is_set():
                time.sleep(0.05)


# ---------- VAD (PCM16Frame → SpeechChunk) ----------
class VADStage(Stage):
    def __init__(self, in_q: queue.Queue, out_q: queue.Queue):
        super().__init__("VAD", in_q, out_q)

    def run(self):
        vad = webrtcvad.Vad(VAD_MODE)
        ring = collections.deque(maxlen=int(PAUSE_TAIL * 1000 // FRAME_MS))

        voiced = bytearray()
        seg_t0: Optional[float] = None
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


# ---------- Voxtral (SpeechChunk → Transcript) ----------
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

        self.processor = AutoProcessor.from_pretrained(REPO_ID)
        if device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            self.model = VoxtralForConditionalGeneration.from_pretrained(
                REPO_ID,
                quantization_config=bnb_config,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
        else:
            self.model = VoxtralForConditionalGeneration.from_pretrained(
                REPO_ID,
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
                model_id=REPO_ID,
            ).to(self.device, dtype=self.dtype)

            with torch.inference_mode():
                outputs = self.model.generate(**inputs, **GEN_KW)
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


# ---------- LLM (Transcript → LLMReply) ----------
class LLMStage(Stage):
    """
    Stub stage — wire your chat model here.
    Receives Transcript, emits LLMReply.
    """

    def __init__(self, in_q: queue.Queue, out_q: queue.Queue):
        super().__init__("LLM", in_q, out_q)

    def run(self):
        while not self._stop.is_set():
            item = self.in_q.get()
            if item is EOF:
                self.out_q.put(EOF)
                break
            if not isinstance(item, Transcript):
                continue
            # TODO: call your real LLM here.
            reply = f"⟪echo⟫ {item.text}"
            self.out_q.put(LLMReply(reply, item.t0, item.t1))


# ---------- TTS (LLMReply → audio) ----------
class TTSStage(Stage):
    """
    Stub stage — connect your TTS engine here.
    Receives LLMReply, would play or emit audio bytes.
    """

    def __init__(self, in_q: queue.Queue, out_q: Optional[queue.Queue] = None):
        super().__init__("TTS", in_q, out_q)

    def run(self):
        while not self._stop.is_set():
            item = self.in_q.get()
            if item is EOF:
                # end of pipeline
                break
            if not isinstance(item, LLMReply):
                continue
            logger.info(f"[LLM] {item.text}")
            # TODO: synthesize & play audio here.


# ---------- Wire it all up ----------
def main():
    # Queues between stages (size tunes backpressure)
    q_pcm = queue.Queue(maxsize=64)
    q_vad = queue.Queue(maxsize=16)
    q_asr = queue.Queue(maxsize=16)
    q_llm = queue.Queue(maxsize=16)

    capture = AudioCaptureStage(out_q=q_pcm)
    vad = VADStage(in_q=q_pcm, out_q=q_vad)
    asr = VoxtralTranscribeStage(in_q=q_vad, out_q=q_asr, language=TARGET_LANG)
    llm = LLMStage(in_q=q_asr, out_q=q_llm)
    tts = TTSStage(in_q=q_llm)

    # Start all
    for s in (capture, vad, asr, llm, tts):
        s.start()

    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.info("\nStopping…")
    finally:
        # orderly shutdown from head to tail
        for s in (capture, vad, asr, llm, tts):
            s.stop()
        for s in (capture, vad, asr, llm, tts):
            s.join()


if __name__ == "__main__":
    main()
