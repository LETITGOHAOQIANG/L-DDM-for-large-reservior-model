"""
Single place that configures logging for every entry-point script.

Every script in this work area starts with `setup_logging(...)`, so the log
format is identical whether the run is on a laptop or on a cluster, and a
`run.log` is always written next to the run's outputs.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s:[%(levelname)s]:%(message)s"


def setup_logging(log_file: Path | str | None = None, level: int = logging.INFO):
    """
    Configure the root logger.

    Parameters
    ----------
    log_file : path, optional
        If given, log lines are also appended to this file. The parent
        directory is created if needed.
    level : int
        Logging level (default logging.INFO).
    """
    handlers = [logging.StreamHandler(sys.stdout)]

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="a"))

    logging.basicConfig(level=level, format=_FORMAT, handlers=handlers, force=True)

    return logging.getLogger()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_section(logger: logging.Logger, title: str, width: int = 78):
    """A visually obvious separator, so long training logs stay readable."""
    logger.info("=" * width)
    logger.info(title)
    logger.info("=" * width)
