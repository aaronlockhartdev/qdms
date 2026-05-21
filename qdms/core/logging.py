"""Logging utilities for qdms shared core."""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """Get or create a logger with the specified name and qdms formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] qdms %(name)s [%(levelname)s]: %(message)s")
        )
        logger.addHandler(handler)
    return logger
