"""
Configuration of the application's logging.

The modules of the agent only emit logs. This module decides where they
go: a plain message on the console, and a detailed rotating file for
investigating a run after the terminal is gone. The entry point calls
setup_logging() once.
"""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from agent.settings import (
    LOGGING_DIRECTORY,
    LOGGING_FILE_BACKUP_COUNT,
    LOGGING_FILE_MAX_BYTES,
    LOGGING_FILE_NAME,
    LOGGING_LEVEL,
    LOGGING_NOISY_LEVEL,
    LOGGING_NOISY_LOGGERS,
)

CONSOLE_HANDLER_NAME = "agent-console"
FILE_HANDLER_NAME = "agent-file"
_CONSOLE_FORMAT = "%(message)s"
_FILE_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_CONSOLE_HIDDEN_PREFIXES = ("  screen:", "  why:", "  read:", "  result: ok")
_CONSOLE_HIDDEN_LOGGERS = ("groq", "openai")

logger = logging.getLogger(__name__)


class ConsoleFormatter(logging.Formatter):
    """Hides the details of each iteration, which stay in the log file."""

    def format(self, record: logging.LogRecord) -> str:
        """
        Formats a record without its detail lines.

        Args:
            record: The record to format.

        Returns:
            The message without the lines meant only for the file.
        """
        lines = super().format(record).split("\n")
        return "\n".join(
            line for line in lines if not line.startswith(_CONSOLE_HIDDEN_PREFIXES)
        )


def _is_for_console(record: logging.LogRecord) -> bool:
    """
    Keeps the routine messages of the API libraries off the console.

    Args:
        record: The record about to be shown.

    Returns:
        False for library messages below WARNING, True otherwise.
    """
    is_library = record.name.startswith(_CONSOLE_HIDDEN_LOGGERS)
    return not is_library or record.levelno >= logging.WARNING


def _remove_own_handlers(root: logging.Logger) -> None:
    """
    Removes the handlers that an earlier setup_logging call added.

    Args:
        root: The root logger.
    """
    for handler in list(root.handlers):
        if handler.get_name() in (CONSOLE_HANDLER_NAME, FILE_HANDLER_NAME):
            root.removeHandler(handler)
            handler.close()


def setup_logging(log_directory: str | Path = LOGGING_DIRECTORY) -> None:
    """
    Sends the logs to the console and to a rotating file.

    Safe to call more than once: the handlers of the previous call are
    replaced, so no line is logged twice. If the log file cannot be
    opened, the agent keeps running with the console only.

    Args:
        log_directory: Folder of the log file, created if needed.
    """
    root = logging.getLogger()
    _remove_own_handlers(root)
    root.setLevel(LOGGING_LEVEL)

    console = logging.StreamHandler()
    console.set_name(CONSOLE_HANDLER_NAME)
    console.setFormatter(ConsoleFormatter(_CONSOLE_FORMAT))
    console.addFilter(_is_for_console)
    root.addHandler(console)

    try:
        directory = Path(log_directory)
        directory.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            directory / LOGGING_FILE_NAME,
            maxBytes=LOGGING_FILE_MAX_BYTES,
            backupCount=LOGGING_FILE_BACKUP_COUNT,
            encoding="utf-8",
        )
    except OSError as error:
        logger.warning("Log file unavailable, logging to the console only: %s", error)
    else:
        file_handler.set_name(FILE_HANDLER_NAME)
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
        root.addHandler(file_handler)

    for name in LOGGING_NOISY_LOGGERS:
        logging.getLogger(name).setLevel(LOGGING_NOISY_LEVEL)
