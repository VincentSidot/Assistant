# Voice Assistant

A real-time voice assistant with speech-to-text capabilities using Mistral's Voxtral model, featuring interruption handling and text-to-speech output.

## Architecture

The assistant is structured as a pipeline with the following stages:

1. **Audio Capture**: Captures audio from the microphone
2. **Voice Activity Detection (VAD)**: Detects speech in the audio stream
3. **Automatic Speech Recognition (ASR)**: Transcribes speech to text using Voxtral
4. **Language Model (LLM)**: Processes transcribed text using OpenAI-compatible API
5. **Text-to-Speech (TTS)**: Converts responses to speech using Piper TTS
6. **Audio Player**: Plays the synthesized speech through the audio device

## Key Features

- Real-time voice processing with low latency
- Interruption handling: User speech can interrupt ongoing LLM/TTS processing
- Configurable TTS models
- OpenAI-compatible API integration for LLM processing

## Directory Structure

- `config/` - Configuration settings
- `core/` - Core pipeline orchestration and data types
- `stages/` - Individual pipeline stages
- `models/` - Model implementations
- `utils/` - Utility functions
- `tests/` - Unit and integration tests
- `data/` - TTS model data files
- `examples/` - Example scripts and usage demonstrations

## Setup

1. Install Python 3.12+
2. Install dependencies using uv:
   ```
   uv sync
   ```

## Usage

Run the voice assistant:
```
python main.py
```

Press Ctrl+C to stop the application.

### Initial Assistant Message

The assistant will start by saying "Bonjour! Comment puis-je vous aider aujourd'hui?" (Hello! How can I help you today?) in French, which can be customized in `main.py`.

### Interruption Handling

The system supports interruption where user speech can interrupt ongoing LLM generation or TTS playback. This is handled through the `InterruptionCoordinator` in the `core/` directory.

The current implementation is broken and those not work as I intend. The plan is to modify the 
functionality to be able to trigger interruptions callbacks instead of handling them during the
run loop of each stage. This way, the interruption can be handled more gracefully. (To have the
AudioPlayer stop playback, and the LLM stage to stop generation).

## Configuration

Key configuration values can be found in `config/settings.py`:
- Audio settings (sample rate, frame size, etc.)
- VAD parameters (aggressiveness, pause detection)
- ASR model settings (model ID, generation parameters)
- LLM settings (model ID, API endpoint)
- TTS settings (model selection)