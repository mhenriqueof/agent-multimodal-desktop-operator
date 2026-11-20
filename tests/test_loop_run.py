"""Tests for the whole perception-action loop, with the outside world mocked."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.actions_schemas import ActionResult
from agent.loop_graph import run_loop
from agent.loop_schemas import LoopStatus
from agent.planning_schemas import ActionPlan, ActionStep, StepType
from agent.settings import LOOP_MAX_STEP_RETRIES, LOOP_RECURSION_LIMIT
from agent.vision_graph import VisionError
from agent.vision_schemas import VisualTarget

_TARGETS = {
    StepType.NAVIGATE: "https://www.amazon.com",
    StepType.CLICK: "the search bar at the top of the page",
    StepType.TYPE_TEXT: "GTX 1060",
    StepType.READ_SCREEN: "the price of the first card",
    StepType.SPEAK: "",
    StepType.PRESS_KEY: "enter",
}


def _plan(*step_types: StepType) -> ActionPlan:
    steps = [
        ActionStep(step_type=t, description="A step", target=_TARGETS[t])
        for t in step_types
    ]
    return ActionPlan(goal="Find the card", steps=steps)


def _sent(action_state) -> dict:
    result = ActionResult(step_type=action_state.step.step_type, summary="Sent.")
    return {"result": result}


@pytest.fixture
def world():
    """Mocks everything outside the loop: the Brain, the Eyes, the Hands
    and the screen. By default every action reacts on screen."""
    with (
        patch("agent.loop_graph.planning_graph.build_graph") as planning,
        patch("agent.loop_graph.vision_graph.build_graph") as vision,
        patch("agent.loop_graph.actions_graph.build_graph") as actions,
        patch("agent.loop_graph.capture_screenshot", return_value="before.png") as shot,
        patch("agent.loop_graph.wait_until_stable", return_value=("after.png", True)),
        patch("agent.loop_graph.screen_change_fraction", return_value=0.5) as change,
    ):
        vision.return_value.invoke.return_value = {
            "result": VisualTarget(found=True, x=842, y=402, reasoning="Seen it.")
        }
        actions.return_value.invoke.side_effect = _sent
        yield SimpleNamespace(
            planning=planning, vision=vision, actions=actions, shot=shot, change=change
        )


def _sent_step_types(world) -> list[StepType]:
    calls = world.actions.return_value.invoke.call_args_list
    return [c.args[0].step.step_type for c in calls]


def test_run_loop_completes_a_plan_when_every_step_reacts(world):
    """The happy path: each step is observed, performed and verified,
    and the run ends DONE after the last one."""
    world.planning.return_value.invoke.return_value = {
        "plan": _plan(StepType.NAVIGATE, StepType.CLICK)
    }

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.DONE
    assert state.error is None
    assert state.step_index == 2
    assert _sent_step_types(world) == [StepType.NAVIGATE, StepType.CLICK]
    assert len(state.history) == 2


def test_run_loop_retries_a_step_whose_screen_did_not_react(world):
    """When the first attempt changes nothing, the same step runs again.
    This time the typing must replace the old text, not add to it."""
    world.planning.return_value.invoke.return_value = {
        "plan": _plan(StepType.TYPE_TEXT)
    }
    world.change.side_effect = [0.0, 0.5]

    state = run_loop("Find the cheapest GTX 1060")

    attempts = [c.args[0] for c in world.actions.return_value.invoke.call_args_list]
    assert [a.replace_existing for a in attempts] == [False, True]
    assert state.status == LoopStatus.DONE
    assert state.error is None


def test_run_loop_fails_when_a_step_never_reacts(world):
    """A step that never changes the screen must end the run after the
    allowed attempts, instead of looping forever."""
    world.planning.return_value.invoke.return_value = {"plan": _plan(StepType.CLICK)}
    world.change.return_value = 0.0

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.FAILED
    assert len(world.actions.return_value.invoke.call_args_list) == (
        LOOP_MAX_STEP_RETRIES
    )
    assert state.error is not None
    assert f"failed after {LOOP_MAX_STEP_RETRIES} attempts" in state.error


def test_run_loop_stops_before_acting_when_the_plan_is_empty(world):
    """An empty plan ends the run at once: the screen must not even be
    captured, and no input may be sent."""
    world.planning.return_value.invoke.return_value = {"plan": _plan()}

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.FAILED
    world.shot.assert_not_called()
    world.actions.assert_not_called()


@patch("agent.loop_graph.build_graph")
def test_run_loop_sets_the_recursion_limit(mock_build):
    """The loop runs several nodes per step, so the safety limit must
    be set explicitly instead of relying on a version-dependent default."""
    mock_build.return_value.invoke.return_value = {"task": "Find the card"}

    state = run_loop("Find the card")

    config = mock_build.return_value.invoke.call_args.args[1]
    assert config == {"recursion_limit": LOOP_RECURSION_LIMIT}
    assert state.task == "Find the card"


def test_run_loop_reads_the_screen_and_speaks_the_answer(world):
    """The full demo shape: input steps are acted on and verified, then
    the read and speak steps skip both, and the answer is said."""
    world.planning.return_value.invoke.return_value = {
        "plan": _plan(StepType.CLICK, StepType.READ_SCREEN, StepType.SPEAK)
    }
    with (
        patch("agent.loop_graph.reading_graph.build_graph") as reading,
        patch(
            "agent.loop_graph.compose_answer_text",
            return_value="It costs $79.97.",
        ) as compose,
        patch("agent.loop_graph.say") as say,
    ):
        reading.return_value.invoke.return_value = {"answer": "MSI card, $79.97"}

        state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.DONE
    assert state.observations == ["MSI card, $79.97"]
    assert state.answer == "It costs $79.97."
    compose.assert_called_once_with("Find the cheapest GTX 1060", ["MSI card, $79.97"])
    say.assert_called_once_with("It costs $79.97.")
    assert _sent_step_types(world) == [StepType.CLICK]
    assert world.change.call_count == 1


def test_run_loop_retries_a_failed_read(world):
    """A failed read is retried like any other step, and the answer
    that finally comes back is kept once."""
    world.planning.return_value.invoke.return_value = {
        "plan": _plan(StepType.READ_SCREEN)
    }
    with patch("agent.loop_graph.reading_graph.build_graph") as reading:
        reading.return_value.invoke.side_effect = [
            VisionError("timeout"),
            {"answer": "MSI card, $79.97"},
        ]

        state = run_loop("Find the cheapest GTX 1060")

    assert reading.return_value.invoke.call_count == 2
    assert state.status == LoopStatus.DONE
    assert state.observations == ["MSI card, $79.97"]
    assert state.error is None


def test_run_loop_sends_press_key_through_act_and_verify(world):
    """A key press goes through the same path as the other input
    steps: it is sent by the Hands and checked on screen afterwards."""
    world.planning.return_value.invoke.return_value = {
        "plan": _plan(StepType.TYPE_TEXT, StepType.PRESS_KEY)
    }

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.DONE
    assert _sent_step_types(world) == [StepType.TYPE_TEXT, StepType.PRESS_KEY]
    assert world.change.call_count == 2
