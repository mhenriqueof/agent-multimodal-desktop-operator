"""Tests of how the loop treats repeated wait decisions."""

from unittest.mock import patch

from agent.loop.loop_graph import decide_step
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import DecisionType, NextAction


def test_repeated_waits_do_not_fail_the_run() -> None:
    """A long loading screen needs several waits in a row."""
    action = NextAction(
        decision=DecisionType.WAIT, description="Waiting", reasoning="Loading"
    )
    state = LoopState(
        task="open a game",
        screen_description="A loading screen",
        decision_counts={"wait:": 5},
    )

    with (
        patch("agent.loop.loop_graph.decide_next_action", return_value=action),
        patch("agent.loop.loop_graph.load_facts", return_value=[]),
        patch("agent.loop.loop_graph.stop_requested", return_value=False),
        patch("agent.loop.loop_graph.narrator"),
    ):
        result = decide_step(state)

    assert result.status == LoopStatus.RUNNING
    assert result.error is None
