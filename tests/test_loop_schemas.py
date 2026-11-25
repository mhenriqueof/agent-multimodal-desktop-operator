"""Tests for the agent's perception-action loop Pydantic schemas."""

import pytest
from pydantic import ValidationError

from agent.actions_schemas import ActionResult
from agent.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import StepType


def test_loop_state_requires_task():
    """Without a task there is nothing to do, so the state must not
    build without one."""
    with pytest.raises(ValidationError):
        LoopState()  # type: ignore


def test_loop_state_starts_running_at_first_step():
    """A fresh run should begin at step 0 with the RUNNING status, so
    callers only need to provide the task."""
    state = LoopState(task="Find the cheapest GTX 1060")
    assert state.step_index == 0
    assert state.retries == 0
    assert state.status == LoopStatus.RUNNING


def test_loop_state_optional_fields_default_to_none():
    """Values produced later by the nodes must start empty, not as
    placeholder strings."""
    state = LoopState(task="Find the cheapest GTX 1060")
    assert state.plan is None
    assert state.screenshot_path is None
    assert state.previous_screenshot_path is None
    assert state.answer is None
    assert state.error is None
    assert state.screen_description is None


def test_loop_state_lists_are_not_shared_between_instances():
    """Each state must get its own history and observations lists,
    otherwise one run would leak into the next."""
    first = LoopState(task="First task")
    second = LoopState(task="Second task")
    first.observations.append("Product A, R$ 899")
    first.history.append(ActionResult(step_type=StepType.CLICK, summary="Clicked."))
    assert second.observations == []
    assert second.history == []


def test_loop_state_rejects_unknown_status():
    """The status is a closed set, so a typo must fail loudly instead
    of silently breaking the router."""
    with pytest.raises(ValidationError):
        LoopState(task="Task", status="runing")  # type: ignore


def test_loop_status_values():
    """The enum values are part of the contract with the router and
    the logs, so they should not change by accident."""
    assert LoopStatus.RUNNING.value == "running"
    assert LoopStatus.DONE.value == "done"
    assert LoopStatus.FAILED.value == "failed"


def test_loop_state_starts_without_a_decision_at_iteration_zero():
    """A fresh run has not decided anything yet, so the decision must
    be empty and the iteration counter must start at zero."""
    state = LoopState(task="Find the cheapest GTX 1060")
    assert state.next_action is None
    assert state.iteration == 0
