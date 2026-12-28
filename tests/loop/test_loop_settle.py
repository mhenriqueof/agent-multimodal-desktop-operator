"""Tests of the pause that lets the screen react to an action."""

from unittest.mock import patch

from agent.loop.loop_graph import verify_step
from agent.loop.loop_schemas import LoopState
from agent.planning_schemas import DecisionType, NextAction
from agent.settings import LOOP_SETTLE_SECONDS


def test_click_waits_for_the_screen_without_failing(settle_pause) -> None:
    """Looking too early shows a loading page, but a quiet click is valid."""
    action = NextAction(
        decision=DecisionType.CLICK,
        description="Sorting",
        target="sort option",
        reasoning="Sort first",
    )
    state = LoopState(task="t", screenshot_path="before.png", next_action=action)

    with (
        patch(
            "agent.loop.loop_graph.wait_until_stable",
            return_value=("after.png", True),
        ),
        patch("agent.loop.loop_graph.screen_change_fraction", return_value=0.0),
    ):
        result = verify_step(state)

    settle_pause.assert_called_once_with(LOOP_SETTLE_SECONDS)
    assert result.error is None
