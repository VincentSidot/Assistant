import logging
import sys


class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[36m",  # Cyan
        logging.INFO: "\033[32m",  # Green
        logging.WARNING: "\033[33m",  # Yellow
        logging.ERROR: "\033[31m",  # Red
        logging.CRITICAL: "\033[35;1m",  # Bright Magenta
    }
    RESET = "\033[0m"

    def format(self, record):
        color = self.COLORS.get(record.levelno, "")
        reset = self.RESET
        # Save original levelname
        original_levelname = record.levelname
        # Color only the levelname
        record.levelname = f"{color}{record.levelname}{reset}"
        message = super().format(record)
        # Restore original levelname
        record.levelname = original_levelname
        return message


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        # Added %(filename)s:%(lineno)d
        formatter = ColorFormatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s (%(filename)s:%(lineno)d)",
            "%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


# Usage example:
# logger = get_logger()
# logger.info("This is an info message.")
# logger.error("This is an error message.")
