"""Tests for the agent's entry point."""

from unittest.mock import Mock

import pytest

from agent import __main__ as app
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.voice.recording import RecordingError


def test_get_task_uses_what_was_heard(monkeypatch):
    """A spoken task must not also ask the user to type."""
    monkeypatch.setattr(app, "listen", Mock(return_value="open documents"))
    typed = Mock()
    monkeypatch.setattr("builtins.input", typed)

    assert app.get_task() == "open documents"
    typed.assert_not_called()


@pytest.mark.parametrize(
    "listen_mock",
    [Mock(return_value=""), Mock(side_effect=RecordingError("no mic"))],
    ids=["silence", "mic_failure"],
)
def test_get_task_falls_back_to_keyboard(monkeypatch, listen_mock):
    """The agent must stay usable when the voice gives no task."""
    monkeypatch.setattr(app, "listen", listen_mock)
    monkeypatch.setattr("builtins.input", Mock(return_value=" open paint "))

    assert app.get_task() == "open paint"


@pytest.mark.parametrize(
    ("status", "exit_code"), [(LoopStatus.DONE, 0), (LoopStatus.FAILED, 1)]
)
def test_main_exit_code_reflects_the_run(monkeypatch, status, exit_code):
    """A failed run must be visible to whoever launched the agent."""
    monkeypatch.setattr(app, "setup_logging", Mock())
    monkeypatch.setattr(app, "get_task", Mock(return_value="task"))
    state = LoopState(task="task", status=status)
    monkeypatch.setattr(app, "run_loop", Mock(return_value=state))

    assert app.main() == exit_code


def test_main_does_not_run_without_a_task(monkeypatch):
    """An empty task must never reach the loop, which controls the mouse."""
    monkeypatch.setattr(app, "setup_logging", Mock())
    monkeypatch.setattr(app, "get_task", Mock(return_value=""))
    run = Mock()
    monkeypatch.setattr(app, "run_loop", run)

    assert app.main() == 1
    run.assert_not_called()
