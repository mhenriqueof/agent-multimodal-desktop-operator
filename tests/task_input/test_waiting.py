"""Tests for waiting on several task sources."""

from unittest.mock import Mock

from agent.task_input.waiting import wait_for_task


def test_waits_until_any_source_delivers():
    """Typing and speaking must both work at any moment."""
    keyboard = Mock(poll=Mock(return_value=None))
    voice = Mock(poll=Mock(side_effect=[None, "open a folder"]))
    sleep = Mock()

    assert wait_for_task([keyboard, voice], sleep) == "open a folder"
    sleep.assert_called_once()
