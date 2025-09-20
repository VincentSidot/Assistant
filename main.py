#!/usr/bin/env python3
"""Voice assistant with real-time speech-to-text pipeline."""

import time

from core.pipeline import create_pipeline, start_pipeline, stop_pipeline
from logger import get_logger

logger = get_logger(level="DEBUG")


def main():
    stages = create_pipeline()
    start_pipeline(stages)

    try:
        while True:
            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.info("\nStopping...")
    finally:
        stop_pipeline(stages)


if __name__ == "__main__":
    main()