"""Tests for the whole perception-action loop, with the outside world mocked."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.brain.deciding import DecisionError
from agent.eyes.vision_graph import VisionError
from agent.eyes.vision_schemas import VisualTarget
from agent.hands.actions_schemas import ActionResult
from agent.loop.loop_graph import run_loop
from agent.loop.loop_schemas import LoopStatus
from agent.planning_schemas import DecisionType, NextAction, StepType
from agent.settings import (
    LOOP_MAX_ITERATIONS,
    LOOP_MAX_STEP_RETRIES,
    LOOP_RECURSION_LIMIT,
    LOOP_REPEAT_FAIL_COUNT,
)
from agent.voice.language import Language

_TARGETS = {
    DecisionType.CLICK: "the search box in the middle of the page",
    DecisionType.TYPE_TEXT: "GTX 1060",
    DecisionType.PRESS_KEY: "enter",
    DecisionType.READ_SCREEN: "the price of the first card",
    DecisionType.FINISH: "",
}


def _decision(decision: DecisionType) -> NextAction:
    return NextAction(
        decision=decision,
        description="A decision",
        target=_TARGETS[decision],
        reasoning="Because.",
    )


def _sent(action_state) -> dict:
    result = ActionResult(step_type=action_state.step.step_type, summary="Sent.")
    return {"result": result}


@pytest.fixture
def world():
    """Mocks everything outside the loop: the Brain, the Eyes, the Hands,
    the screen and the speech. By default every action reacts on screen."""
    with (
        patch("agent.loop.loop_graph.clear_screenshots"),
        patch("agent.loop.loop_graph.decide_next_action") as decide,
        patch(
            "agent.loop.loop_graph._describe_screen", return_value="A desktop."
        ) as describe,
        patch("agent.loop.loop_graph.vision_graph.build_graph") as vision,
        patch("agent.loop.loop_graph.actions_graph.build_graph") as actions,
        patch("agent.loop.loop_graph.reading_graph.build_graph") as reading,
        patch("agent.loop.loop_graph.capture_screenshot", return_value="before.png"),
        patch(
            "agent.loop.loop_graph.wait_until_stable", return_value=("after.png", True)
        ),
        patch(
            "agent.loop.loop_graph.screen_change_fraction", return_value=0.5
        ) as change,
        patch(
            "agent.loop.loop_graph.compose_answer_text", return_value="It costs $79.97."
        ) as compose,
        patch("agent.loop.loop_graph.say") as say,
    ):
        vision.return_value.invoke.return_value = {
            "result": VisualTarget(found=True, x=842, y=402, reasoning="Seen it.")
        }
        actions.return_value.invoke.side_effect = _sent
        reading.return_value.invoke.return_value = {"answer": "MSI card, $79.97"}
        yield SimpleNamespace(
            decide=decide,
            describe=describe,
            actions=actions,
            reading=reading,
            change=change,
            compose=compose,
            say=say,
        )


@pytest.fixture(autouse=True)
def _no_memory_update():
    """Keeps every run test away from the real memory file and Groq."""
    with patch("agent.loop.loop_graph.remember_run"):
        yield


def _sent_step_types(world) -> list[StepType]:
    calls = world.actions.return_value.invoke.call_args_list
    return [c.args[0].step.step_type for c in calls]


def test_run_loop_acts_until_the_brain_finishes(world):
    """The happy path: each decision is acted on and verified, and the
    run ends DONE with the answer said once the Brain finishes."""
    world.decide.side_effect = [
        _decision(DecisionType.TYPE_TEXT),
        _decision(DecisionType.CLICK),
        _decision(DecisionType.FINISH),
    ]

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.DONE
    assert state.error is None
    assert state.iteration == 3
    assert state.answer == "It costs $79.97."
    assert _sent_step_types(world) == [StepType.TYPE_TEXT, StepType.CLICK]
    world.say.assert_called_once_with("It costs $79.97.", Language.ENGLISH)


def test_run_loop_reads_the_screen_and_answers_from_the_readings(world):
    """Reading sends no input, so it is not verified, and what was read
    and done is what the final answer is written from."""
    world.decide.side_effect = [
        _decision(DecisionType.READ_SCREEN),
        _decision(DecisionType.FINISH),
    ]

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.DONE
    assert state.observations == ["MSI card, $79.97"]
    world.compose.assert_called_once()
    task, observations, actions = world.compose.call_args.args
    assert task == "Find the cheapest GTX 1060"
    assert observations == ["MSI card, $79.97"]
    assert len(actions) == 1
    assert actions[0].startswith("Read the screen:")
    assert world.change.call_count == 0


def test_run_loop_shows_the_brain_the_failure_and_replaces_text_on_retry(world):
    """When the screen did not react, the Brain must see that and choose
    again. If it types again, the text replaces the old one."""
    world.decide.side_effect = [
        _decision(DecisionType.TYPE_TEXT),
        _decision(DecisionType.TYPE_TEXT),
        _decision(DecisionType.FINISH),
    ]
    world.change.side_effect = [0.0, 0.5]

    state = run_loop("Find the cheapest GTX 1060")

    attempts = [c.args[0] for c in world.actions.return_value.invoke.call_args_list]
    assert [a.replace_existing for a in attempts] == [False, True]
    second_call = world.decide.call_args_list[1]
    assert "no visible effect" in second_call.kwargs["last_error"]
    assert state.status == LoopStatus.DONE


def test_run_loop_fails_when_the_screen_never_reacts(world):
    """Failures in a row must end the run, instead of looping forever."""
    world.decide.return_value = _decision(DecisionType.TYPE_TEXT)
    world.change.return_value = 0.0

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.FAILED
    assert len(world.actions.return_value.invoke.call_args_list) == (
        LOOP_MAX_STEP_RETRIES
    )
    assert state.error is not None
    assert f"{LOOP_MAX_STEP_RETRIES} failures in a row" in state.error


def test_run_loop_fails_when_the_brain_never_finishes(world):
    """A Brain that keeps working without finishing, even with a
    different decision each time, must be stopped by the iteration
    limit, without one more request."""
    world.decide.side_effect = [
        NextAction(
            decision=DecisionType.READ_SCREEN,
            description="A decision",
            target=f"question {number}",
            reasoning="Because.",
        )
        for number in range(LOOP_MAX_ITERATIONS + 5)
    ]

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.FAILED
    assert world.decide.call_count == LOOP_MAX_ITERATIONS
    assert state.error is not None
    assert str(LOOP_MAX_ITERATIONS) in state.error


def test_run_loop_retries_a_failed_read(world):
    """A failed read goes back to the Brain, which reads again, and the
    answer that finally comes back is kept once."""
    world.decide.side_effect = [
        _decision(DecisionType.READ_SCREEN),
        _decision(DecisionType.READ_SCREEN),
        _decision(DecisionType.FINISH),
    ]
    world.reading.return_value.invoke.side_effect = [
        VisionError("timeout"),
        {"answer": "MSI card, $79.97"},
    ]

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.DONE
    assert state.observations == ["MSI card, $79.97"]


def test_run_loop_recovers_from_a_failed_description(world):
    """If the screen cannot be described, the Brain is not asked. The
    next iteration describes again and the run goes on."""
    world.describe.side_effect = [VisionError("timeout"), "A desktop."]
    world.decide.side_effect = [_decision(DecisionType.FINISH)]

    state = run_loop("Find the cheapest GTX 1060")

    assert world.decide.call_count == 1
    assert state.status == LoopStatus.DONE


def test_run_loop_recovers_from_a_failed_decision(world):
    """An unusable Brain reply counts as a failure, and the loop asks
    again on the next iteration."""
    world.decide.side_effect = [
        DecisionError("empty"),
        _decision(DecisionType.FINISH),
    ]

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.DONE
    assert state.iteration == 1


@patch("agent.loop.loop_graph.clear_screenshots")
@patch("agent.loop.loop_graph.build_graph")
def test_run_loop_sets_the_recursion_limit(mock_build, _mock_clear):
    """The loop runs several nodes per iteration, so the safety limit
    must be set explicitly instead of relying on a version-dependent
    default."""
    mock_build.return_value.invoke.return_value = {"task": "Find the card"}

    state = run_loop("Find the card")

    config = mock_build.return_value.invoke.call_args.args[1]
    assert config == {"recursion_limit": LOOP_RECURSION_LIMIT}
    assert state.task == "Find the card"


def test_run_loop_clears_old_screenshots_before_starting(world):
    """Old screenshots must be gone before the run begins, or files
    from a past run could be mistaken for the current one."""
    world.decide.side_effect = [_decision(DecisionType.FINISH)]

    with patch("agent.loop.loop_graph.clear_screenshots") as clear:
        run_loop("Find the cheapest GTX 1060")

    clear.assert_called_once_with()


def test_run_loop_fails_when_the_brain_repeats_the_same_decision(world):
    """The same decision again and again means the Brain is stuck, so
    the run must end early instead of spending every iteration."""
    world.decide.return_value = _decision(DecisionType.READ_SCREEN)

    state = run_loop("Find the cheapest GTX 1060")

    assert state.status == LoopStatus.FAILED
    assert world.decide.call_count == LOOP_REPEAT_FAIL_COUNT
    assert state.error is not None
    assert "same decision" in state.error
