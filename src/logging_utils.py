"""Logging utilities.

Design goal (assignment):
- Runs must be reproducible.
- Failures must be *readable* with a log file.

Implementation:
- Console + file handlers
- Avoid duplicate handlers on repeated invocations
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def setup_logger(name: str, log_file: Path, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))

    # Do not propagate to the root logger to avoid double prints.
    logger.propagate = False

    # If the logger already has handlers (e.g., in interactive sessions), clear them.
    if logger.handlers:
        for h in list(logger.handlers):
            logger.removeHandler(h)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(getattr(logging, level.upper()))
    ch.setFormatter(fmt)

    # File handler
    log_file.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(getattr(logging, level.upper()))
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger
