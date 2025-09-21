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
VOICE_ASSISTANT_MODEL_ID = "mistralai/Voxtral-Mini-3B-2507"
LLM_MODEL_ID = "mistralai/magistral-small-2509"

# OpenAI settings
OPENAI_API_KEY = "my_super_secret_key"  # set to your key to use OpenAI models
OPENAI_API_BASE_URL = "http://localhost:1234/v1"  # Using lm studio for demo purposes

# Generation flags (deterministic, short)
VOXSTRAL_GEN_KW = dict(
    max_new_tokens=128,
    do_sample=False,
    num_beams=1,
)
