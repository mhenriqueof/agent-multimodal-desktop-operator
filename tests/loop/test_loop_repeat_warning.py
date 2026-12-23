"""Tests for the warning about repeated decisions."""

from agent.loop.loop_graph import _with_repeat_warning
from agent.loop.loop_schemas import LoopState


def test_scrolling_repeatedly_is_not_warned():
    """Long result lists need many scrolls, so the Brain must not be told to stop."""
    state = LoopState(task="task", decision_counts={"press_key:pagedown": 3})

    assert _with_repeat_warning(state) is None
