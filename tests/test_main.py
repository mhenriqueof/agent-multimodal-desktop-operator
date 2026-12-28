"""Tests for the agent's entry point."""

import logging
from unittest.mock import Mock, patch

import pytest

from agent import __main__ as app
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.screen import ScreenCaptureError
from agent.voice.language import Language


@pytest.fixture(autouse=True)
def silent_voice():
    """No test should reach the speech service or the speakers."""
    with patch("agent.__main__.say") as say:
        yield say


@pytest.mark.parametrize(
    ("task", "expected"),
    [("Exit.", True), ("sair", True), ("quit Spotify", False)],
)
def test_is_exit_command_needs_the_command_alone(task, expected):
    """Closing a program must not close the agent."""
    assert app.is_exit_command(task) is expected


def test_main_runs_tasks_until_exit(monkeypatch):
    """The agent must take one task after another."""
    monkeypatch.setattr(app, "setup_logging", Mock())
    monkeypatch.setattr(app, "get_task", Mock(side_effect=["one", "two", "exit"]))
    run = Mock()
    monkeypatch.setattr(app, "run_task", run)

    assert app.main() == 0
    assert [c.args[0] for c in run.call_args_list] == ["one", "two"]


def test_run_task_survives_an_expected_failure(monkeypatch):
    """One failed task must not close the agent."""
    error = ScreenCaptureError("locked screen")
    monkeypatch.setattr(app, "run_loop", Mock(side_effect=error))

    app.run_task("task")


def test_run_task_logs_the_run_metrics(caplog: pytest.LogCaptureFixture) -> None:
    """The benchmark reads iterations and time from this line."""
    state = LoopState(task="open a game", status=LoopStatus.DONE, iteration=3)

    with (
        caplog.at_level(logging.INFO),
        patch("agent.__main__.run_loop", return_value=state),
        patch("agent.__main__.time.monotonic", side_effect=[10.0, 25.0]),
    ):
        app.run_task("open a game")

    assert "status=done iterations=3 seconds=15" in caplog.text


def test_main_says_goodbye_in_the_language_of_the_exit(silent_voice) -> None:
    """Leaving in Portuguese should get a Portuguese farewell."""
    with (
        patch("agent.__main__.setup_logging"),
        patch("agent.__main__.get_task", return_value="sair"),
    ):
        app.main()

    silent_voice.assert_called_once_with("Se cuida!", Language.PORTUGUESE)
