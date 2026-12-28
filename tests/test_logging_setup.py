"""Tests for the logging setup, using a temporary log folder."""

import logging
from unittest.mock import patch

import pytest

from agent.logging_setup import (
    CONSOLE_HANDLER_NAME,
    FILE_HANDLER_NAME,
    ConsoleFormatter,
    setup_logging,
)
from agent.settings import LOGGING_FILE_NAME, LOGGING_NOISY_LOGGERS

_OWN_NAMES = {CONSOLE_HANDLER_NAME, FILE_HANDLER_NAME}


@pytest.fixture(autouse=True)
def restore_logging():
    """Undoes what setup_logging changes, so tests do not affect each other."""
    root = logging.getLogger()
    level = root.level
    noisy_levels = {
        name: logging.getLogger(name).level for name in LOGGING_NOISY_LOGGERS
    }
    yield
    for handler in list(root.handlers):
        if handler.get_name() in _OWN_NAMES:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)
    for name, noisy_level in noisy_levels.items():
        logging.getLogger(name).setLevel(noisy_level)


def _own_handler_names() -> list[str]:
    """Names of the handlers that setup_logging has installed."""
    return [
        handler.get_name()
        for handler in logging.getLogger().handlers
        if handler.get_name() in _OWN_NAMES
    ]


def test_setup_logging_writes_time_level_and_logger_name_to_the_file(tmp_path):
    """The file must hold what is needed to investigate a run later."""
    setup_logging(tmp_path)

    logging.getLogger("agent.demo").info("hello file")

    content = (tmp_path / LOGGING_FILE_NAME).read_text(encoding="utf-8")
    assert "INFO agent.demo: hello file" in content
    assert content[:4].isdigit()


def test_setup_logging_shows_only_the_message_on_the_console(tmp_path, capsys):
    """The iteration log is already formatted, so extra fields would be noise."""
    setup_logging(tmp_path)

    logging.getLogger("agent.demo").info("hello console")

    assert capsys.readouterr().err == "hello console\n"


def test_setup_logging_twice_does_not_duplicate_lines(tmp_path):
    """Calling it again must replace the handlers, not add more of them."""
    setup_logging(tmp_path)
    setup_logging(tmp_path)

    logging.getLogger("agent.demo").info("only once")

    content = (tmp_path / LOGGING_FILE_NAME).read_text(encoding="utf-8")
    assert content.count("only once") == 1
    assert sorted(_own_handler_names()) == sorted(_OWN_NAMES)


def test_setup_logging_silences_request_logs_but_keeps_library_warnings(tmp_path):
    """Our loop already records failed requests, so the routine ones are noise."""
    setup_logging(tmp_path)

    logging.getLogger("httpx").info("HTTP Request: POST")
    logging.getLogger("httpx").warning("slow response")

    content = (tmp_path / LOGGING_FILE_NAME).read_text(encoding="utf-8")
    assert "HTTP Request" not in content
    assert "slow response" in content


def test_setup_logging_creates_a_missing_log_folder(tmp_path):
    """The first run must work without anyone creating the folder by hand."""
    folder = tmp_path / "nested" / "logs"

    setup_logging(folder)

    assert (folder / LOGGING_FILE_NAME).exists()


@patch("agent.logging_setup.RotatingFileHandler", side_effect=OSError("denied"))
def test_setup_logging_falls_back_to_the_console_without_a_file(
    mock_handler, tmp_path, capsys
):
    """A log file problem must be reported, but must not stop the agent."""
    setup_logging(tmp_path)

    assert _own_handler_names() == [CONSOLE_HANDLER_NAME]
    assert "denied" in capsys.readouterr().err


def test_console_hides_details_but_keeps_failures() -> None:
    """The terminal must stay short without hiding what went wrong."""
    message = "[iter 01] click\n  screen: a page\n  result: FAILED: no effect"
    record = logging.LogRecord("agent", logging.INFO, "", 0, message, None, None)

    shown = ConsoleFormatter("%(message)s").format(record)

    assert shown == "[iter 01] click\n  result: FAILED: no effect"
