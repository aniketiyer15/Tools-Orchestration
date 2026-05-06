"""Consistent logging setup for all tools."""

import logging
import sys


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create a consistently formatted logger for a tool.

    Args:
        name: Logger name (typically the tool name).
        level: Log level string ("DEBUG", "INFO", "WARNING", "ERROR").

    Returns:
        Configured Logger instance.

    Usage:
        from tools._shared.log import setup_logger
        logger = setup_logger("mitosis")
        logger.info("Processing patient %s", patient_id)
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
