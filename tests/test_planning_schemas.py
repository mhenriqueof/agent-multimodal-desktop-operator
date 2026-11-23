"""Tests for the agent's planning Pydantic schemas."""

import pytest
from pydantic import ValidationError

from agent.planning_schemas import (
    ActionPlan,
    ActionStep,
    AgentState,
    DecisionType,
    NextAction,
    StepType,
)


def test_action_step_accepts_valid_step_type():
    """A valid step_type should build without error."""
    step = ActionStep(
        step_type=StepType.NAVIGATE,
        description="Open Amazon",
        target="https://www.amazon.com",
    )
    assert step.step_type == StepType.NAVIGATE
    assert step.target == "https://www.amazon.com"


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


def test_agent_state_plan_defaults_to_none():
    """A freshly created AgentState should have no plan yet, since
    planning happens later, inside the graph's Node."""
    state = AgentState(task="find the cheapest GTX 1060 on Amazon")
    assert state.plan is None


def test_action_plan_holds_ordered_steps():
    """ActionPlan should preserve step order, since execution order
    matters for the Hands module later."""
    steps = [
        ActionStep(
            step_type=StepType.NAVIGATE,
            target="https://amazon.com",
            description="Open Amazon",
        ),
        ActionStep(
            step_type=StepType.TYPE_TEXT, target="GTX 1060", description="Search"
        ),
    ]
    plan = ActionPlan(goal="Find GTX 1060", steps=steps)
    assert plan.steps[0].step_type == StepType.NAVIGATE
    assert plan.steps[1].step_type == StepType.TYPE_TEXT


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


def test_decision_type_has_no_speak_and_adds_finish():
    """The decision vocabulary is a contract with the loop: the
    executable step types, minus speak, plus finish."""
    values = {d.value for d in DecisionType}
    step_values = {s.value for s in StepType}

    assert values == (step_values - {"speak"}) | {"finish"}
