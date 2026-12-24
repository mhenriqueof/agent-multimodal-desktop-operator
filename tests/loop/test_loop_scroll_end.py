"""Tests for the feedback given when the screen does not react."""

from agent.loop.loop_graph import _no_effect_error
from agent.planning_schemas import ActionStep, StepType


def test_failed_scroll_down_points_to_the_next_page():
    """Without this hint the Brain keeps scrolling until the run fails."""
    step = ActionStep(
        step_type=StepType.PRESS_KEY, description="Scrolling", target="pagedown"
    )

    message = _no_effect_error(step)

    assert "do not press pagedown again" in message
    assert "'Next'" in message
