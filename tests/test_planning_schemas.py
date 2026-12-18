"""Tests for the agent's planning Pydantic schemas."""

import pytest
from pydantic import ValidationError

from agent.planning_schemas import (
    ActionStep,
    DecisionType,
    NextAction,
    StepType,
)


def test_action_step_accepts_valid_step_type():
    """A valid step_type should build without error."""
    step = ActionStep(
        step_type=StepType.CLICK,
        description="Open Amazon",
        target="the search box",
    )
    assert step.step_type == StepType.CLICK
    assert step.target == "the search box"


def test_action_step_rejects_invalid_step_type():
    """An unrecognized step_type string must be rejected, not silently
    accepted, since downstream code branches on this closed vocabulary."""
    with pytest.raises(ValidationError):
        ActionStep(
            step_type="scroll_infinitely",  # not in the StepType enum # type: ignore
            description="Not a real step type",
        )


def test_action_step_target_defaults_to_empty_string():
    """Steps that need no target (e.g. read_screen) should default
    cleanly, not require callers to pass an empty string explicitly."""
    step = ActionStep(step_type=StepType.READ_SCREEN, description="Look")
    assert step.target == ""


@pytest.mark.parametrize("decision", list(DecisionType))
def test_next_action_accepts_every_decision_type(decision):
    """Each decision the Brain may make must build a valid action, so
    the router can rely on every value being usable."""
    action = NextAction(
        decision=decision,
        description="A decision",
        reasoning="Because of what is on screen",
    )

    assert action.decision == decision


def test_next_action_target_defaults_to_empty():
    """Finishing needs no target, so leaving it out must not fail and
    must not leave a placeholder string."""
    action = NextAction(
        decision=DecisionType.FINISH,
        description="The task is complete",
        reasoning="The score was read",
    )

    assert action.target == ""


def test_next_action_rejects_speak():
    """Speaking is done by the loop when the Brain finishes, so the
    Brain must not be able to choose it."""
    with pytest.raises(ValidationError):
        NextAction(
            decision="speak",  # type: ignore
            description="Say the answer",
            reasoning="Done",
        )


def test_next_action_requires_reasoning():
    """The reasoning is what lets us debug a wrong decision, so a reply
    without it must be rejected."""
    with pytest.raises(ValidationError):
        NextAction(
            decision=DecisionType.CLICK,
            description="Click the box",
            target="the search box",
        )  # type: ignore


def test_decision_type_has_no_speak_and_adds_finish_and_ask_user():
    """The decision vocabulary is a contract with the loop: the
    executable step types, minus speak, plus the two decisions that
    have their own node (finish and ask_user)."""
    values = {d.value for d in DecisionType}
    step_values = {s.value for s in StepType}

    assert values == (step_values - {"speak"}) | {"finish", "ask_user"}


def test_every_decision_with_a_step_has_a_matching_step_type():
    """The loop builds a StepType from a decision's value when it acts or
    reads, so a decision without its own node must have a matching step
    type, or the run would crash."""
    own_node = {DecisionType.FINISH, DecisionType.ASK_USER}
    for decision in DecisionType:
        if decision not in own_node:
            assert StepType(decision.value)


def test_next_action_field_is_empty_by_default():
    """Only search_in_field needs a field, so every other decision
    must be valid without one."""
    action = NextAction(
        decision=DecisionType.FINISH, description="Done", reasoning="Done."
    )

    assert action.field == ""
