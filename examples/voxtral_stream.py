# Voxtral streaming transcription with WebRTC VAD
# pip install "transformers>=4.54.0" torch sounddevice webrtcvad numpy soundfile mistral_common[audio]

import queue, sys, time, threading, collections, tempfile
import numpy as np
import sounddevice as sd
import webrtcvad
import soundfile as sf
import torch
from transformers import (
    VoxtralForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)
from ..logger import get_logger
import os, tempfile

logger = get_logger(level="DEBUG")

# ---------------- Config ----------------
SAMPLE_RATE = 16000  # Voxtral handles standard 16 kHz mono well
FRAME_MS = 30  # WebRTC VAD supports 10, 20, or 30 ms frames
FRAME_SAMP = SAMPLE_RATE * FRAME_MS // 1000
VAD_MODE = 3  # 0=least aggressive, 3=most aggressive
MAX_SEG_SEC = 15  # cut very long speech into chunks
PAUSE_TAIL = 0.5  # seconds of trailing audio after VAD says "silence"
TARGET_LANG = "fr"  # None => auto-detect; or set "en", "fr", ...
MIN_SEC = 0.25  # ignore segments shorter than 250 ms

REPO_ID = "mistralai/Voxtral-Mini-3B-2507"

# --------------- Model load ---------------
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
dtype = (
    compute_dtype
    if device == "cuda"
    else (torch.bfloat16 if device == "mps" else torch.float32)
)


processor = AutoProcessor.from_pretrained(REPO_ID)

if device == "cuda":
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,  # bf16 if available, else fp16
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = VoxtralForConditionalGeneration.from_pretrained(
        REPO_ID,
        quantization_config=bnb_config,
        device_map="auto",  # offload leftovers to CPU if needed
        low_cpu_mem_usage=True,
        # Optional: if you have FA2 installed
        # attn_implementation="flash_attention_2",
    )
else:
    model = VoxtralForConditionalGeneration.from_pretrained(
        REPO_ID,
        dtype=dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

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
                    if len(seg) >= int(MIN_SEC * SAMPLE_RATE) * 2:  # 2 bytes per int16
                        yield seg
                    voiced_bytes = bytearray()
                    in_voiced = False
            else:
                ring.append(frame)


# --------------- Voxtral worker ---------------
def transcribe_chunk_pcm16(pcm16_bytes: bytes) -> str:
    # bytes -> int16 -> float32 [-1,1]
    audio_np = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    # Create a temp file path we can reopen (Windows needs the FD closed)
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(path, audio_np, SAMPLE_RATE, subtype="PCM_16")

        inputs = processor.apply_transcription_request(
            language=TARGET_LANG,  # e.g., "fr"
            audio=path,  # <- pass a path, simplest & robust
            model_id=REPO_ID,
        )
        inputs = inputs.to(device, dtype=dtype)

        with torch.inference_mode():
            GEN_KW = dict(
                max_new_tokens=128,
                do_sample=False,  # greedy
                num_beams=1,
                # optional: set EOS/PAD to be tidy
                eos_token_id=processor.tokenizer.eos_token_id,
                pad_token_id=processor.tokenizer.pad_token_id
                or processor.tokenizer.eos_token_id,
            )  # streamer for live tokens
            streamer = TextIteratorStreamer(
                processor.tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = dict(**inputs, **GEN_KW, streamer=streamer)

            # run generation in a thread and print tokens as they arrive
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
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def transcribe_loop():
    print("🎙️  Listening… speak! (Ctrl+C to stop)")
    for chunk in vad_segments():
        try:
            start_time = time.time()
            text = transcribe_chunk_pcm16(chunk)
            logger.debug(f"Transcription time: {time.time() - start_time:.2f}s")
            if text:
                logger.info(f"Transcription: {text}")
            else:
                logger.debug("Empty segment skipped")
        except Exception as e:
            logger.error(f"[Voxtral error] {e}")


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
