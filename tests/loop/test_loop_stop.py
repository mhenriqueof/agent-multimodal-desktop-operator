"""Tests for stopping a running task."""

from unittest.mock import Mock

from agent.loop import loop_graph
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import DecisionType, NextAction


def test_no_input_is_sent_after_a_stop(monkeypatch, stop_key):
    """Once the user says stop, the keyboard and mouse must stay still."""
    stop_key.return_value = True
    actions = Mock()
    monkeypatch.setattr(loop_graph, "actions_graph", actions)
    action = NextAction(
        decision=DecisionType.PRESS_KEY,
        description="d",
        target="enter",
        reasoning="r",
    )

    result = loop_graph.act_on_step(LoopState(task="t", next_action=action))

    assert result.status == LoopStatus.STOPPED
    actions.build_graph.assert_not_called()
