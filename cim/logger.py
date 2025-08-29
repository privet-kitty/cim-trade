"""
Logging module for the CIM package.

This module provides a centralized logging configuration for the entire package.
"""

import logging
import sys
from pathlib import Path

_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_FILE = Path("app.log")

_loggers: dict[str, logging.Logger] = {}


def setup_logging(log_file: Path = LOG_FILE) -> None:
    """
    Set up logging for the application.

    Args:
        log_file: Path to the log file. If None, a default 'app.log' file in the current
                 working directory will be used.
    """
    formatter = logging.Formatter(_LOG_FORMAT, _DATE_FORMAT)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Set root logger to capture everything

    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the specified name.

    If this is the first call with this name, the logger will be configured.
    Otherwise, the existing configured logger will be returned.

    Args:
        name: The name of the logger, typically __name__ to use the module name

    Returns:
        A configured logger instance
    """
    if name not in _loggers:
        _loggers[name] = logging.getLogger(name)
    return _loggers[name]


setup_logging()

if __name__ == "__main__":
    # Example usage
    logger = get_logger(__name__)
    logger.debug("Debug message - should appear in file only")
    logger.info("Info message - should appear in console and file")
    logger.warning("Warning message")
    logger.error("Error message")
    logger.critical("Critical message")
