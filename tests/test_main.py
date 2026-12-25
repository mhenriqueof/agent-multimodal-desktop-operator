"""Tests for the agent's entry point."""

from unittest.mock import Mock

import pytest

from agent import __main__ as app
from agent.screen import ScreenCaptureError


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
