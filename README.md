# Voice Assistant

A real-time voice assistant with speech-to-text capabilities using Mistral's Voxtral model.

## Architecture

The assistant is structured as a pipeline with the following stages:

1. **Audio Capture**: Captures audio from the microphone
2. **Voice Activity Detection (VAD)**: Detects speech in the audio stream
3. **Automatic Speech Recognition (ASR)**: Transcribes speech to text using Voxtral
4. **Language Model (LLM)**: Processes transcribed text (stub implementation)
5. **Text-to-Speech (TTS)**: Converts responses to speech (stub implementation)

## Directory Structure

- `config/` - Configuration settings
- `core/` - Core pipeline orchestration and data types
- `stages/` - Individual pipeline stages
- `models/` - Model implementations
- `utils/` - Utility functions
- `tests/` - Unit and integration tests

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