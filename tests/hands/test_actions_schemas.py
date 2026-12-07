"""Tests for the agent's desktop action Pydantic schemas."""

import pytest
from pydantic import ValidationError

from agent.hands.actions_schemas import ActionResult, ActionState
from agent.planning_schemas import ActionStep, StepType


def test_action_result_holds_step_type_and_summary():
    """A result should record what kind of action was sent and a short
    description of it, for logging and debugging."""
    result = ActionResult(
        step_type=StepType.CLICK,
        summary="Clicked at (842, 402).",
    )
    assert result.step_type == StepType.CLICK
    assert result.summary == "Clicked at (842, 402)."


def test_action_result_requires_summary():
    """The summary is mandatory: it's what makes a run traceable
    after the fact."""
    with pytest.raises(ValidationError):
        ActionResult(step_type=StepType.CLICK)  # type: ignore


def test_action_state_coordinates_default_to_none():
    """Steps that need no coordinates (e.g. type_text) must not force
    callers to invent placeholder values like 0."""
    step = ActionStep(
        step_type=StepType.TYPE_TEXT,
        description="Type the search query",
        target="GTX 1060",
    )
    state = ActionState(step=step)
    assert state.x is None
    assert state.y is None


def test_action_state_carries_click_coordinates():
    """A click step should carry the pixel coordinates located by the
    vision step."""
    step = ActionStep(
        step_type=StepType.CLICK,
        description="Click the search bar",
        target="the search bar at the top of the page",
    )
    state = ActionState(step=step, x=842, y=402)
    assert state.x == 842
    assert state.y == 402


def test_action_state_result_defaults_to_none():
    """A fresh ActionState has no result yet, since the action happens
    later, inside the graph's Node."""
    step = ActionStep(step_type=StepType.CLICK, description="Click")
    state = ActionState(step=step)
    assert state.result is None


def test_action_state_requires_step():
    """Without a step there is nothing to execute, so the state must
    not build without one."""
    with pytest.raises(ValidationError):
        ActionState()  # type: ignore
