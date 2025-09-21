#!/usr/bin/env python3
"""Voice assistant with real-time speech-to-text pipeline."""

import time

from core.pipeline import create_pipeline, start_pipeline, stop_pipeline
from logger import get_logger

logger = get_logger(name="Main Application", level="DEBUG")

initial_assistant_message = "Bonjour! Comment puis-je vous aider aujourd'hui?"


def main():
    stages, _ = create_pipeline(is_interruptible=False, tts_model_name="siwis")
    start_pipeline(stages, initial_assistant_message)

    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.info("\nStopping...")
    finally:
        stop_pipeline(stages)


if __name__ == "__main__":
    main()
