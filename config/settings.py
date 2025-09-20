"""Configuration settings for the voice assistant."""

# Audio settings
SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMP = SAMPLE_RATE * FRAME_MS // 1000
VAD_MODE = 3

# Processing settings
MAX_SEG_SEC = 10  # keep chunks shorter for latency/VRAM
PAUSE_TAIL = 0.35  # trailing audio after VAD says silence
MIN_SEC = 0.25  # ignore tiny blips

# Language settings
TARGET_LANG = "fr"

# Model settings
REPO_ID = "mistralai/Voxtral-Mini-3B-2507"

# Generation flags (deterministic, short)
GEN_KW = dict(
    max_new_tokens=128,
    do_sample=False,
    num_beams=1,
)