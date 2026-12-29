"""Tests of the reminder to sort before comparing prices."""

from agent.loop.loop_graph import _sort_guard_error
from agent.loop.loop_schemas import LoopState
from agent.planning_schemas import DecisionType, NextAction


def test_unsorted_results_are_rejected_only_once() -> None:
    """Sorting must be pushed without ever trapping the run."""
    action = NextAction(
        decision=DecisionType.READ_SCREEN, description="Reading", reasoning="r"
    )
    state = LoopState(task="find the cheapest card", screen_description="Sort by: X")

    reminder = _sort_guard_error(action, state)
    reminded = state.model_copy(update={"error": f"decision rejected: {reminder}"})

    assert reminder is not None
    assert _sort_guard_error(action, reminded) is None
