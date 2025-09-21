# Project Context for Qwen Code

## Project Overview

This is a Python-based voice assistant project that implements a real-time speech-to-text pipeline with voice activity detection (VAD) and large language model integration. The system captures audio from a microphone, processes it through several stages, and ultimately generates responses.

Key technologies used:
- Python 3.12+
- PyTorch for machine learning
- Transformers library for ASR (Voxtral model)
- sounddevice for audio capture
- webrtcvad for voice activity detection
- Mistral's Voxtral-Mini-3B model for transcription

## Architecture

The system is implemented as a pipeline with the following stages:

1. **AudioCaptureStage**: Captures audio from the microphone (16kHz, mono PCM16)
2. **VADStage**: Detects voice activity to segment continuous audio into speech chunks
3. **VoxtralTranscribeStage**: Transcribes speech chunks to text using the Voxtral ASR model
4. **LLMStage**: (Stub) Processes transcribed text with a language model (currently just echoes)
5. **TTSStage**: (Stub) Converts LLM responses to speech (not implemented)

Each stage runs in its own thread and communicates with adjacent stages through queues.

## Dependencies

Key dependencies are defined in `pyproject.toml`:
- accelerate
- bitsandbytes
- librosa
- mistral-common[audio]
- numpy
- openai-whisper
- sounddevice
- torch, torchvision
- transformers
- webrtcvad

The project uses `uv` as the package manager (inferred from `uv.lock`).

## Building and Running

### Setup
1. Install Python 3.12+
2. Install dependencies using uv:
   ```
   uv sync
   ```

### Running
To run the voice assistant:
```
python main.py
```

Press Ctrl+C to stop the application.

## Development Conventions

### Code Structure
- Modular design with pipeline stages as separate classes
- Type hints used throughout for clarity
- Custom logging with colored output
- Configuration values defined at the top of main.py

### Logging
The project uses a custom logger with color formatting for different log levels:
- DEBUG: Cyan
- INFO: Green
- WARNING: Yellow
- ERROR: Red
- CRITICAL: Bright Magenta

### Testing
The project has a test directory but currently contains no test files. Tests would likely be implemented using Python's unittest or pytest framework.

## Key Files

- `main.py`: Core pipeline implementation with all stages
- `logger.py`: Custom logging implementation with color formatting
- `pyproject.toml`: Project dependencies and metadata
- `uv.lock`: Lock file for uv package manager
- `.vscode/settings.json`: VS Code development environment settings

## Configuration

Key configuration values in `main.py`:
- SAMPLE_RATE = 16000 (audio sample rate)
- FRAME_MS = 30 (VAD frame size)
- TARGET_LANG = "fr" (target language for transcription)
- VOICE_ASSISTANT_MODEL_ID = "mistralai/Voxtral-Mini-3B-2507" (ASR model)
- MAX_SEG_SEC = 10 (maximum segment length)
- PAUSE_TAIL = 0.35 (trailing audio after VAD silence)
- MIN_SEC = 0.25 (minimum segment length to process)

Generation parameters:
- max_new_tokens=128
- do_sample=False
- num_beams=1

## TODO for Development

1. Implement the LLMStage with a real language model
2. Implement the TTSStage with text-to-speech synthesis
3. Add proper test suite
4. Add configuration file support
5. Improve error handling and recovery