"""Structured logging configuration for Basira Video Understanding Engine."""

from __future__ import annotations

import logging
import sys


def get_logger(name: str = "basira", level: int = logging.INFO) -> logging.Logger:
    """Returns a configured logger with consistent formatting."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
