"""
Tests for the guard against clicking a CAPTCHA.

Solving a CAPTCHA is the user's job, not the agent's. The prompt says
so, but a weak model ignores prompts, so the loop also rejects the
decision in code. The Brain is a mock.
"""

from unittest.mock import patch

import pytest

from agent.loop.loop_graph import decide_step
from agent.loop.loop_schemas import LoopState
from agent.planning_schemas import DecisionType, NextAction


def _decision(decision: DecisionType, target: str = "", field: str = "") -> NextAction:
    """A decision with fixed description and reasoning."""
    return NextAction(
        decision=decision,
        description="Doing it",
        target=target,
        field=field,
        reasoning="because",
    )


@pytest.fixture
def state() -> LoopState:
    """A run that already has a screen description."""
    return LoopState(task="Search something", screen_description="a page")


@pytest.mark.parametrize(
    "action",
    [
        _decision(DecisionType.CLICK, "the 'I'm not a robot' checkbox"),
        _decision(DecisionType.CLICK, "the CAPTCHA image in the middle"),
        _decision(DecisionType.DOUBLE_CLICK, "the captcha puzzle piece"),
        _decision(
            DecisionType.SEARCH_IN_FIELD,
            "cats",
            field="the human verification text box",
        ),
    ],
)
@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_decisions_that_touch_a_captcha_are_rejected(
    mock_decide, mock_facts, action, state, silent_narrator
):
    """The agent must never solve a CAPTCHA, nor announce trying to."""
    mock_decide.return_value = action

    new_state = decide_step(state)

    assert new_state.next_action is None
    assert new_state.error is not None
    assert new_state.error.startswith("decision rejected")
    assert "ask_user" in new_state.error
    silent_narrator.narrate.assert_not_called()


@pytest.mark.parametrize(
    "action",
    [
        _decision(DecisionType.CLICK, "the search box in the middle of the page"),
        _decision(DecisionType.CLICK, "the robot vacuum result near the top"),
    ],
)
@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_ordinary_clicks_are_not_rejected(mock_decide, mock_facts, action, state):
    """A word like 'robot' in a product name must not block a normal click."""
    mock_decide.return_value = action

    new_state = decide_step(state)

    assert new_state.next_action == action
    assert new_state.error is None
