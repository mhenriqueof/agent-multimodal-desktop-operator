"""Tests for the action-planning graph."""

from unittest.mock import MagicMock, patch

from agent.planning_graph import create_action_plan
from agent.planning_schemas import ActionPlan, ActionStep, AgentState, StepType


@patch("agent.planning_graph._get_llm")
def test_create_action_plan_preserves_task_and_sets_plan(mock_get_llm):
    """The Node should keep the original task and attach the LLM's plan."""
    # Arrange: build a fake plan the "LLM" will pretend to return.
    fake_plan = ActionPlan(
        goal="Find cheapest GTX 1060",
        steps=[
            ActionStep(
                step_type=StepType.NAVIGATE,
                description="Open Amazon",
                target="https://www.amazon.com",
            )
        ],
    )

    # Wire the mock: whenever code calls _get_llm().invoke(...),
    # return fake_plan instead of hitting Groq.
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = fake_plan
    mock_get_llm.return_value = mock_structured_llm

    input_state = AgentState(task="find the cheapest GTX 1060 on Amazon")

    # Act: run the real function under test.
    result = create_action_plan(input_state)

    # Assert: our function's own logic behaved correctly.
    assert result.task == input_state.task
    assert result.plan == fake_plan
    mock_structured_llm.invoke.assert_called_once()
