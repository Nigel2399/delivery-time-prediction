"""
One logger setup for the whole project.
Every message goes to the screen AND to logs/pipeline.log.
Usage:
    from delivery_time.logger import get_logger
    logger = get_logger("train")
    logger.info("Training started")
"""
import logging
from pathlib import Path

from delivery_time.config import load_config

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-8s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)

    # If this logger was already set up, reuse it (avoids every line printing twice)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(LOG_FORMAT)

    # Handler 1: print to the terminal
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # Handler 2: append to a permanent log file
    logs_dir = Path(load_config()["paths"]["logs_dir"])
    logs_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(logs_dir / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False   # don't also pass messages to Python's default logger
    return logger