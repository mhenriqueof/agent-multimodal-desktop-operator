"""Tests for the agent's entry point."""

from unittest.mock import Mock

import pytest

from agent import __main__ as app
from agent.loop.loop_schemas import LoopState, LoopStatus


def test_get_task_waits_on_keyboard_and_voice(monkeypatch):
    """Both ways of giving a task must be available at once."""
    keyboard, voice = Mock(), Mock()
    monkeypatch.setattr(app, "KeyboardTaskSource", Mock(return_value=keyboard))
    monkeypatch.setattr(app, "VoiceTaskSource", Mock(return_value=voice))
    wait = Mock(return_value="open paint")
    monkeypatch.setattr(app, "wait_for_task", wait)

    assert app.get_task() == "open paint"
    wait.assert_called_once_with([keyboard, voice])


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
