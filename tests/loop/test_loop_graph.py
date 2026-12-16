"""Tests for the perception-action loop nodes."""

from unittest.mock import patch

import pyautogui
import pytest

from agent.brain.answering import AnswerError
from agent.brain.deciding import DecisionError
from agent.eyes.vision_graph import VisionError
from agent.eyes.vision_schemas import VisualTarget
from agent.hands.actions_graph import ActionError
from agent.hands.actions_schemas import ActionResult
from agent.loop.loop_graph import (
    LoopError,
    _build_action_state,
    _current_step,
    _describe_screen,
    _with_repeat_warning,
    act_on_step,
    decide_step,
    describe_screen_step,
    finish_step,
    read_screen_step,
    record_progress,
    route_after_progress,
    route_decision,
    verify_step,
)
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import ActionStep, DecisionType, NextAction, StepType
from agent.settings import (
    EYES_SCREEN_DESCRIPTION_QUESTION,
    LOOP_MAX_ITERATIONS,
    LOOP_MAX_STEP_RETRIES,
    LOOP_MIN_SCREEN_CHANGE,
    LOOP_REPEAT_FAIL_COUNT,
    LOOP_REPEAT_WARNING_COUNT,
)


@pytest.fixture(autouse=True)
def _no_real_memory():
    """Keeps the loop tests independent of the real memory file."""
    with patch("agent.loop.loop_graph.load_facts", return_value=[]):
        yield


def _loop_state(
    step_type: StepType = StepType.CLICK,
    target: str = "the search bar at the top of the page",
    screenshot_path: str | None = "before.png",
    retries: int = 0,
) -> LoopState:
    decision = (
        DecisionType.FINISH
        if step_type == StepType.SPEAK
        else DecisionType(step_type.value)
    )
    action = NextAction(
        decision=decision,
        description="A step",
        target=target,
        reasoning="Because.",
    )
    return LoopState(
        task="Find the cheapest GTX 1060",
        next_action=action,
        screenshot_path=screenshot_path,
        retries=retries,
    )


def _found(x: int = 842, y: int = 402) -> dict:
    return {"result": VisualTarget(found=True, x=x, y=y, reasoning="Seen it.")}


def _sent(step_type: StepType, summary: str) -> dict:
    return {"result": ActionResult(step_type=step_type, summary=summary)}


def test_act_on_step_requires_a_plan():
    """Without a plan there is nothing to execute. This is a bug in
    the loop, not a failed attempt, so it must raise."""
    with pytest.raises(LoopError):
        act_on_step(LoopState(task="Find the cheapest GTX 1060"))


@patch("agent.loop.loop_graph.actions_graph.build_graph")
@patch("agent.loop.loop_graph.vision_graph.build_graph")
def test_act_on_step_locates_then_clicks_and_records_it(mock_vision, mock_actions):
    """A click asks the Eyes where the target is, then sends exactly
    those coordinates to the Hands, and records the action."""
    mock_vision.return_value.invoke.return_value = _found(842, 402)
    mock_actions.return_value.invoke.return_value = _sent(
        StepType.CLICK, "Clicked at (842, 402)."
    )

    new_state = act_on_step(_loop_state())

    vision_input = mock_vision.return_value.invoke.call_args.args[0]
    assert vision_input.image_path == "before.png"
    assert vision_input.target_description == "the search bar at the top of the page"
    action_input = mock_actions.return_value.invoke.call_args.args[0]
    assert (action_input.x, action_input.y) == (842, 402)
    assert [r.summary for r in new_state.history] == ["Clicked at (842, 402)."]
    assert new_state.error is None


@patch("agent.loop.loop_graph.actions_graph.build_graph")
@patch("agent.loop.loop_graph.vision_graph.build_graph")
def test_act_on_step_records_an_error_when_the_element_is_not_found(
    mock_vision, mock_actions
):
    """A missing element is an expected failure the router can retry,
    so it is recorded and nothing must be clicked blindly."""
    mock_vision.return_value.invoke.return_value = {
        "result": VisualTarget(found=False, reasoning="I see a login page instead")
    }

    new_state = act_on_step(_loop_state())

    assert new_state.error is not None
    assert "login page" in new_state.error
    assert new_state.history == []
    mock_actions.assert_not_called()


@patch("agent.loop.loop_graph.vision_graph.build_graph")
def test_act_on_step_records_an_error_when_the_vision_request_fails(mock_vision):
    """A failed model request is also an expected failure, and the
    message must say which step it happened on."""
    mock_vision.return_value.invoke.side_effect = VisionError("timeout")

    new_state = act_on_step(_loop_state())

    assert new_state.error == "click failed: timeout"
    assert new_state.history == []


@patch("agent.loop.loop_graph.vision_graph.build_graph")
def test_act_on_step_requires_a_screenshot_to_click(mock_vision):
    """The Eyes cannot look at nothing. A missing screenshot means the
    observe node was skipped, which is a bug, so it must raise."""
    with pytest.raises(LoopError):
        act_on_step(_loop_state(screenshot_path=None))

    mock_vision.assert_not_called()


@pytest.mark.parametrize("retries, expected", [(0, False), (2, True)])
@patch("agent.loop.loop_graph.actions_graph.build_graph")
@patch("agent.loop.loop_graph.vision_graph.build_graph")
def test_act_on_step_replaces_text_only_on_retries(
    mock_vision, mock_actions, retries, expected
):
    """The first typing attempt only adds text. A retry replaces it,
    otherwise the text would be duplicated in the field."""
    mock_actions.return_value.invoke.return_value = _sent(
        StepType.TYPE_TEXT, "Typed 8 characters."
    )

    act_on_step(_loop_state(StepType.TYPE_TEXT, target="GTX 1060", retries=retries))

    action_input = mock_actions.return_value.invoke.call_args.args[0]
    assert action_input.replace_existing is expected
    mock_vision.assert_not_called()


@patch("agent.loop.loop_graph.actions_graph.build_graph")
def test_act_on_step_records_an_error_when_the_hands_refuse(mock_actions):
    """Invalid input is recorded as a failed attempt instead of
    ending the run."""
    mock_actions.return_value.invoke.side_effect = ActionError("no text")

    new_state = act_on_step(_loop_state(StepType.TYPE_TEXT, target=""))

    assert new_state.error == "type_text failed: no text"
    assert new_state.history == []


@patch("agent.loop.loop_graph.actions_graph.build_graph")
def test_act_on_step_lets_the_failsafe_pass_through(mock_actions):
    """The emergency brake must stop the whole run, not be recorded
    as an error that the router might retry."""
    mock_actions.return_value.invoke.side_effect = pyautogui.FailSafeException()

    with pytest.raises(pyautogui.FailSafeException):
        act_on_step(_loop_state(StepType.TYPE_TEXT, target="GTX 1060"))


@patch("agent.loop.loop_graph.wait_until_stable")
def test_verify_step_skips_when_the_action_already_failed(mock_stable):
    """If the action failed there is nothing to verify, and the real
    cause must not be replaced by a vaguer message."""
    state = _loop_state().model_copy(update={"error": "click failed: timeout"})

    new_state = verify_step(state)

    assert new_state == state
    mock_stable.assert_not_called()


@pytest.mark.parametrize("step_type", [StepType.READ_SCREEN])
@patch("agent.loop.loop_graph.wait_until_stable")
def test_verify_step_skips_steps_that_send_no_input(mock_stable, step_type):
    """Steps that touch neither mouse nor keyboard must not be asked
    to change the screen, or they would fail forever."""
    state = _loop_state(step_type, target="")

    new_state = verify_step(state)

    assert new_state == state
    mock_stable.assert_not_called()


@patch("agent.loop.loop_graph.wait_until_stable")
def test_verify_step_requires_a_before_screenshot(mock_stable):
    """Without the "before" image there is nothing to compare, which
    means the observe node was skipped. That is a bug, so it raises."""
    with pytest.raises(LoopError):
        verify_step(_loop_state(step_type=StepType.PRESS_KEY, screenshot_path=None))

    mock_stable.assert_not_called()


@patch("agent.loop.loop_graph.screen_change_fraction", return_value=0.5)
@patch("agent.loop.loop_graph.wait_until_stable", return_value=("after.png", True))
def test_verify_step_accepts_a_screen_that_reacted(_stable, _fraction):
    """A visible change means the input landed. The screenshots are
    rotated so the next step starts from the newest one."""
    new_state = verify_step(_loop_state(step_type=StepType.PRESS_KEY))

    assert new_state.error is None
    assert new_state.screenshot_path == "after.png"
    assert new_state.previous_screenshot_path == "before.png"


@patch("agent.loop.loop_graph.screen_change_fraction", return_value=0.0)
@patch("agent.loop.loop_graph.wait_until_stable", return_value=("after.png", True))
def test_verify_step_records_an_error_when_nothing_changed(_stable, _fraction):
    """A dead screen is what a lost input looks like, so the error
    must say which step it was for the router and the logs."""
    new_state = verify_step(_loop_state(StepType.TYPE_TEXT, target="gtx 1060"))

    assert new_state.error == "type_text had no visible effect on the screen."
    assert new_state.screenshot_path == "after.png"


@patch(
    "agent.loop.loop_graph.screen_change_fraction",
    return_value=LOOP_MIN_SCREEN_CHANGE,
)
@patch("agent.loop.loop_graph.wait_until_stable", return_value=("after.png", True))
def test_verify_step_treats_the_threshold_as_no_reaction(_stable, _fraction):
    """A change exactly at the threshold is still too small, which
    matches how "stable" is defined elsewhere."""
    new_state = verify_step(_loop_state(step_type=StepType.PRESS_KEY))

    assert new_state.error is not None


@patch("agent.loop.loop_graph.wait_until_stable")
def test_verify_step_skips_plain_clicks(mock_stable):
    """Clicking an already-focused element changes no pixels, so a plain
    click must not be flagged as having no visible effect."""
    new_state = verify_step(_loop_state(step_type=StepType.CLICK))

    assert new_state.error is None
    mock_stable.assert_not_called()


@pytest.mark.parametrize(
    "status, expected",
    [
        (LoopStatus.RUNNING, "observe"),
        (LoopStatus.DONE, "end"),
        (LoopStatus.FAILED, "end"),
    ],
)
def test_route_after_progress_loops_only_while_running(status, expected):
    """Only a RUNNING run goes back for another iteration. A finished
    or failed run must stop."""
    state = LoopState(task="Find the cheapest GTX 1060", status=status)

    assert route_after_progress(state) == expected


@patch("agent.loop.loop_graph.screen_change_fraction", return_value=0.0)
@patch("agent.loop.loop_graph.wait_until_stable", return_value=("after.png", True))
def test_verify_step_checks_that_the_start_menu_opened(_stable, _fraction):
    """The Start menu changes the screen when it opens, so a dead screen
    means the Windows key was lost and the step must be flagged."""
    new_state = verify_step(_loop_state(StepType.OPEN_START_MENU))

    assert new_state.error == "open_start_menu had no visible effect on the screen."


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_read_screen_step_stores_the_answer_as_an_observation(mock_reading):
    """The step's target is the question, the answer becomes an
    observation, and the action is recorded in the history."""
    mock_reading.return_value.invoke.return_value = {"answer": "$79.97"}
    state = _loop_state(
        StepType.READ_SCREEN, target="the price of the first card"
    ).model_copy(update={"error": "an old error"})

    new_state = read_screen_step(state)

    reading_input = mock_reading.return_value.invoke.call_args.args[0]
    assert reading_input.image_path == "before.png"
    assert reading_input.question == "the price of the first card"
    assert new_state.observations == ["$79.97"]
    assert [r.summary for r in new_state.history] == [
        "Read the screen: the price of the first card"
    ]
    assert new_state.error is None


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_read_screen_step_keeps_earlier_observations(mock_reading):
    """Several reads in one run must add up, in order, so the answer
    can use all of them."""
    mock_reading.return_value.invoke.return_value = {"answer": "second"}
    state = _loop_state(StepType.READ_SCREEN, target="q").model_copy(
        update={"observations": ["first"]}
    )

    new_state = read_screen_step(state)

    assert new_state.observations == ["first", "second"]


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_read_screen_step_falls_back_to_the_description(mock_reading):
    """If the Brain left the target empty, the step's description is
    still a usable question."""
    mock_reading.return_value.invoke.return_value = {"answer": "text"}

    read_screen_step(_loop_state(StepType.READ_SCREEN, target=""))

    reading_input = mock_reading.return_value.invoke.call_args.args[0]
    assert reading_input.question == "A step"


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_read_screen_step_records_an_error_when_reading_fails(mock_reading):
    """A failed read is an expected failure the router can retry, and
    nothing must be added to the observations."""
    mock_reading.return_value.invoke.side_effect = VisionError("timeout")

    new_state = read_screen_step(_loop_state(StepType.READ_SCREEN, target="q"))

    assert new_state.error == "read_screen failed: timeout"
    assert new_state.observations == []
    assert new_state.history == []


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_read_screen_step_rejects_other_step_types(mock_reading):
    """Reaching this node with a click step means the routing is
    broken, which is a bug, so it must raise."""
    with pytest.raises(LoopError):
        read_screen_step(_loop_state(StepType.CLICK))

    mock_reading.assert_not_called()


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_read_screen_step_requires_a_screenshot(mock_reading):
    """The Eyes cannot read nothing. A missing screenshot means the
    observe node was skipped, so it must raise."""
    with pytest.raises(LoopError):
        read_screen_step(
            _loop_state(StepType.READ_SCREEN, target="q", screenshot_path=None)
        )

    mock_reading.assert_not_called()


@patch("agent.loop.loop_graph.screen_change_fraction", return_value=0.0)
@patch("agent.loop.loop_graph.wait_until_stable", return_value=("after.png", True))
def test_verify_step_checks_press_key_steps(_stable, _fraction):
    """A key press sends input, so a dead screen afterwards must be
    reported like for any other input step."""
    new_state = verify_step(_loop_state(StepType.PRESS_KEY, target="enter"))

    assert new_state.error == "press_key had no visible effect on the screen."


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_describe_screen_asks_the_eyes_the_description_question(mock_reading):
    """The description must come from the Eyes looking at the given
    screenshot with the shared question, so every iteration describes
    the screen in the same way."""
    mock_reading.return_value.invoke.return_value = {"answer": "A desktop."}

    description = _describe_screen("shot.png")

    reading_input = mock_reading.return_value.invoke.call_args.args[0]
    assert reading_input.image_path == "shot.png"
    assert reading_input.question == EYES_SCREEN_DESCRIPTION_QUESTION
    assert description == "A desktop."


@patch("agent.loop.loop_graph.reading_graph.build_graph")
def test_describe_screen_lets_vision_errors_propagate(mock_reading):
    """The helper does not decide what a failure means. The node that
    uses it records the error, so it must reach that node unchanged."""
    mock_reading.return_value.invoke.side_effect = VisionError("timeout")

    with pytest.raises(VisionError, match="timeout"):
        _describe_screen("shot.png")


@patch("agent.loop.loop_graph._describe_screen", return_value="A desktop.")
def test_describe_screen_step_stores_the_description(mock_describe):
    """The description of the latest screenshot is kept in the state,
    so the decision node can read it without asking the Eyes again."""
    new_state = describe_screen_step(_loop_state())

    mock_describe.assert_called_once_with("before.png")
    assert new_state.screen_description == "A desktop."
    assert new_state.error is None


@patch("agent.loop.loop_graph._describe_screen", return_value="A desktop.")
def test_describe_screen_step_keeps_the_previous_error(_describe):
    """The last failure must still be there when the Brain decides, so
    it can try something different instead of repeating itself."""
    state = _loop_state().model_copy(update={"error": "click failed: x"})

    new_state = describe_screen_step(state)

    assert new_state.error == "click failed: x"


@patch("agent.loop.loop_graph._describe_screen", side_effect=VisionError("timeout"))
def test_describe_screen_step_records_an_error_when_the_eyes_fail(_describe):
    """A failed description is an expected failure the router can
    retry, and no stale description may be presented as current."""
    new_state = describe_screen_step(_loop_state())

    assert new_state.error == "describe failed: timeout"
    assert new_state.screen_description is None


@patch("agent.loop.loop_graph._describe_screen")
def test_describe_screen_step_requires_a_screenshot(mock_describe):
    """The Eyes cannot describe nothing. A missing screenshot means the
    observe node was skipped, which is a bug, so it must raise."""
    with pytest.raises(LoopError):
        describe_screen_step(_loop_state(screenshot_path=None))

    mock_describe.assert_not_called()


def _decided_state(**update) -> LoopState:
    return _loop_state().model_copy(
        update={"screen_description": "A desktop.", **update}
    )


def _next_action() -> NextAction:
    return NextAction(
        decision=DecisionType.CLICK,
        description="Click the box",
        target="the search box",
        reasoning="It is visible.",
    )


@patch("agent.loop.loop_graph.load_facts", return_value=["Steam is in the Start menu"])
@patch("agent.loop.loop_graph.decide_next_action", return_value=_next_action())
def test_decide_step_stores_the_decision_and_counts_the_iteration(
    mock_decide, mock_load_facts
):
    """The Brain's choice is kept for the nodes that act on it, and the
    counter that stops a run without progress goes up."""
    state = _decided_state(
        observations=["The score is 91."],
        history=[
            ActionResult(step_type=StepType.CLICK, summary="Clicked at (842, 402).")
        ],
    )

    new_state = decide_step(state)

    mock_decide.assert_called_once_with(
        task="Find the cheapest GTX 1060",
        screen_description="A desktop.",
        history=["Clicked at (842, 402)."],
        observations=["The score is 91."],
        last_error=None,
        facts=["Steam is in the Start menu"],
    )
    assert new_state.next_action == _next_action()
    assert new_state.iteration == 1


@patch("agent.loop.loop_graph.decide_next_action", return_value=_next_action())
def test_decide_step_shows_the_last_error_then_clears_it(mock_decide):
    """The Brain must see what just failed to avoid repeating it, and
    the error must not linger once it has been used."""
    new_state = decide_step(_decided_state(error="click failed: not found"))

    assert mock_decide.call_args.kwargs["last_error"] == "click failed: not found"
    assert new_state.error is None


@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_skips_the_decision_when_the_description_failed(mock_decide):
    """Deciding from an outdated screen would be a guess, so the failed
    description is left for the progress node to count."""
    state = _decided_state(error="describe failed: timeout")

    new_state = decide_step(state)

    assert new_state.next_action is None
    assert new_state.error == "describe failed: timeout"
    mock_decide.assert_not_called()


@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_fails_the_run_when_iterations_run_out(mock_decide):
    """A Brain that never finishes must not loop forever, and it must
    not be asked again once the limit is reached."""
    new_state = decide_step(_decided_state(iteration=LOOP_MAX_ITERATIONS))

    assert new_state.status == LoopStatus.FAILED
    assert new_state.error is not None
    assert str(LOOP_MAX_ITERATIONS) in new_state.error
    mock_decide.assert_not_called()


@patch(
    "agent.loop.loop_graph.decide_next_action",
    side_effect=DecisionError("empty"),
)
def test_decide_step_records_an_error_when_the_decision_fails(_decide):
    """An unusable reply is an expected failure the router can retry,
    and the iteration must not be counted."""
    new_state = decide_step(_decided_state())

    assert new_state.error == "decide failed: empty"
    assert new_state.next_action is None
    assert new_state.iteration == 0


@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_requires_a_screen_description(mock_decide):
    """The Brain cannot decide about a screen it was not told about.
    A missing description means a node was skipped, so it must raise."""
    with pytest.raises(LoopError):
        decide_step(_loop_state())

    mock_decide.assert_not_called()


def test_current_step_prefers_the_decided_action_over_the_plan():
    """The Brain's decision for this iteration is what must be
    performed, even if an old plan is still in the state."""
    action = NextAction(
        decision=DecisionType.READ_SCREEN,
        description="Read the score",
        target="the score",
        reasoning="It is visible.",
    )
    state = _loop_state().model_copy(update={"next_action": action})

    step = _current_step(state)

    assert step.step_type == StepType.READ_SCREEN
    assert step.target == "the score"
    assert step.description == "Read the score"


def test_current_step_rejects_a_finish_decision():
    """Finishing has nothing to send or read, so reaching an input node
    with it means the routing is broken, which is a bug."""
    action = NextAction(
        decision=DecisionType.FINISH,
        description="Done",
        reasoning="The answer was read.",
    )
    state = _loop_state().model_copy(update={"next_action": action})

    with pytest.raises(LoopError):
        _current_step(state)


def test_current_step_requires_a_decision():
    """With neither a decision nor a plan there is nothing to perform,
    which is a bug in the loop, so it must raise."""
    with pytest.raises(LoopError):
        _current_step(LoopState(task="Find the cheapest GTX 1060"))


def _finish_state(**update) -> LoopState:
    action = NextAction(
        decision=DecisionType.FINISH,
        description="Done",
        reasoning="The answer was read.",
    )
    return _loop_state().model_copy(update={"next_action": action, **update})


@patch("agent.loop.loop_graph.say")
@patch("agent.loop.loop_graph.compose_answer_text", return_value="It costs $79.97.")
def test_finish_step_says_the_answer_and_ends_the_run(mock_compose, mock_say):
    """Finishing writes the answer from the task and the readings, says
    it, keeps it, and marks the run DONE so the loop stops."""
    state = _finish_state(observations=["MSI card, $79.97"], error="an old error")

    new_state = finish_step(state)

    mock_compose.assert_called_once_with(
        "Find the cheapest GTX 1060", ["MSI card, $79.97"], []
    )
    mock_say.assert_called_once_with("It costs $79.97.")
    assert new_state.answer == "It costs $79.97."
    assert new_state.status == LoopStatus.DONE
    assert [r.summary for r in new_state.history] == ["Said: It costs $79.97."]
    assert new_state.error is None


@patch("agent.loop.loop_graph.say")
@patch("agent.loop.loop_graph.compose_answer_text", side_effect=AnswerError("empty"))
def test_finish_step_records_an_error_when_composing_fails(_compose, mock_say):
    """A failed composition is an expected failure the router can retry.
    Nothing is said and the run must not be marked DONE."""
    new_state = finish_step(_finish_state())

    assert new_state.error == "finish failed: empty"
    assert new_state.answer is None
    assert new_state.status == LoopStatus.RUNNING
    assert new_state.history == []
    mock_say.assert_not_called()


@patch("agent.loop.loop_graph.say")
@patch("agent.loop.loop_graph.compose_answer_text")
def test_finish_step_rejects_other_decisions(mock_compose, mock_say):
    """Reaching this node with a click decision means the routing is
    broken, which is a bug, so it must raise."""
    action = NextAction(
        decision=DecisionType.CLICK,
        description="Click",
        target="the box",
        reasoning="Because.",
    )
    state = _loop_state().model_copy(update={"next_action": action})

    with pytest.raises(LoopError):
        finish_step(state)

    mock_compose.assert_not_called()
    mock_say.assert_not_called()


@patch("agent.loop.loop_graph.compose_answer_text")
def test_finish_step_requires_a_decision(mock_compose):
    """Without a decision there is nothing to finish, which is a bug in
    the loop, so it must raise."""
    with pytest.raises(LoopError):
        finish_step(_loop_state())

    mock_compose.assert_not_called()


def _with_decision(decision: DecisionType) -> LoopState:
    action = NextAction(
        decision=decision,
        description="A decision",
        target="x",
        reasoning="Because.",
    )
    return _loop_state().model_copy(update={"next_action": action})


@pytest.mark.parametrize("status", [LoopStatus.DONE, LoopStatus.FAILED])
def test_record_progress_leaves_an_ended_run_untouched(status):
    """The finish node and the iteration limit end the run. The progress
    node must never turn that back into a retry."""
    state = _loop_state().model_copy(update={"status": status, "error": "x"})

    assert record_progress(state) == state


def test_record_progress_resets_retries_after_a_good_iteration():
    """Only failures in a row count, so one good iteration gives the
    Brain all of its attempts again."""
    new_state = record_progress(_loop_state(retries=2))

    assert new_state.retries == 0
    assert new_state.status == LoopStatus.RUNNING


def test_record_progress_counts_a_failure_and_keeps_running():
    """A failed iteration keeps the run going while attempts remain, and
    keeps the error so the Brain can see it."""
    state = _loop_state().model_copy(update={"error": "click failed"})

    new_state = record_progress(state)

    assert new_state.retries == 1
    assert new_state.status == LoopStatus.RUNNING
    assert new_state.error == "click failed"


def test_record_progress_fails_the_run_when_failures_run_out():
    """A Brain that keeps failing must end the run, so it cannot loop
    forever on a broken screen."""
    state = _loop_state(retries=LOOP_MAX_STEP_RETRIES - 1).model_copy(
        update={"error": "click failed"}
    )

    new_state = record_progress(state)

    assert new_state.status == LoopStatus.FAILED
    assert new_state.retries == LOOP_MAX_STEP_RETRIES
    assert new_state.error == (
        f"The run failed after {LOOP_MAX_STEP_RETRIES} failures in a row. "
        "Last error: click failed"
    )


@pytest.mark.parametrize(
    "decision, expected",
    [
        (DecisionType.FINISH, "finish"),
        (DecisionType.READ_SCREEN, "read"),
        (DecisionType.CLICK, "act"),
        (DecisionType.TYPE_TEXT, "act"),
        (DecisionType.TYPE_AND_SUBMIT, "act"),
        (DecisionType.PRESS_KEY, "act"),
    ],
)
def test_route_decision_picks_the_node_for_the_decision(decision, expected):
    """Input decisions are acted on and verified, reading has its own
    node, and finishing goes to the node that says the answer."""
    assert route_decision(_with_decision(decision)) == expected


def test_route_decision_goes_to_progress_without_a_decision():
    """No fresh decision means the iteration already failed, so the
    progress node must count it instead of acting on nothing."""
    state = _loop_state().model_copy(update={"next_action": None})

    assert route_decision(state) == "progress"


def test_route_decision_does_not_act_on_a_failed_run():
    """A decision that already ended the run must not be carried out."""
    state = LoopState(
        task="t",
        status=LoopStatus.FAILED,
        next_action=NextAction(
            decision=DecisionType.CLICK,
            description="d",
            target="the box",
            reasoning="r",
        ),
    )

    assert route_decision(state) == "progress"


@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_drops_the_old_decision_when_the_description_failed(mock_decide):
    """A decision from the previous iteration is about an older screen,
    so it must not be acted on again."""
    state = _decided_state(error="describe failed: timeout", next_action=_next_action())

    new_state = decide_step(state)

    assert new_state.next_action is None
    mock_decide.assert_not_called()


@patch(
    "agent.loop.loop_graph.decide_next_action",
    side_effect=DecisionError("empty"),
)
def test_decide_step_drops_the_old_decision_when_the_brain_fails(_decide):
    """Same reason: a failed decision must leave no stale action behind
    for the router to pick up."""
    new_state = decide_step(_decided_state(next_action=_next_action()))

    assert new_state.next_action is None


@patch("agent.loop.loop_graph._describe_screen", return_value="A desktop.")
def test_describe_screen_step_clears_an_old_description_error(_describe):
    """Once the screen is described again, the old description failure
    is over. Keeping it would make the decision node skip forever."""
    state = _loop_state().model_copy(update={"error": "describe failed: timeout"})

    new_state = describe_screen_step(state)

    assert new_state.error is None


def _repeat_action(decision: DecisionType, target: str) -> NextAction:
    return NextAction(decision=decision, description="d", target=target, reasoning="r")


def test_warning_is_added_after_a_decision_repeats():
    """The Brain must be told when it repeats itself, or it never learns."""
    state = LoopState(
        task="t",
        decision_counts={"click:the box": LOOP_REPEAT_WARNING_COUNT},
    )

    warning = _with_repeat_warning(state)

    assert warning is not None
    assert "click:the box" in warning


def test_no_warning_before_a_decision_repeats():
    """A decision made once is normal, so no warning should appear."""
    state = LoopState(task="t", decision_counts={"click:the box": 1})

    assert _with_repeat_warning(state) is None


def test_warning_keeps_the_previous_error():
    """The real error must not be lost when a warning is added."""
    state = LoopState(
        task="t",
        error="click failed: x",
        decision_counts={"click:the box": LOOP_REPEAT_WARNING_COUNT},
    )

    warning = _with_repeat_warning(state)

    assert warning is not None
    assert warning.startswith("click failed: x")


@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_fails_the_run_at_the_repeat_limit(mock_decide):
    """The same decision too many times means the Brain is stuck."""
    action = _repeat_action(DecisionType.CLICK, "the box")
    mock_decide.return_value = action
    state = LoopState(
        task="t",
        screen_description="A page.",
        decision_counts={"click:the box": LOOP_REPEAT_FAIL_COUNT - 1},
    )

    new_state = decide_step(state)

    assert new_state.status == LoopStatus.FAILED
    assert new_state.error is not None
    assert "same decision" in new_state.error


@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_exempts_scrolling_keys_from_the_limit(mock_decide):
    """Scrolling with pagedown is a legitimate repeat and must not fail the run."""
    mock_decide.return_value = _repeat_action(DecisionType.PRESS_KEY, "pagedown")
    state = LoopState(
        task="t",
        screen_description="A page.",
        decision_counts={"press_key:pagedown": LOOP_REPEAT_FAIL_COUNT - 1},
    )

    new_state = decide_step(state)

    assert new_state.status == LoopStatus.RUNNING


def test_type_and_submit_replaces_existing_text_on_retry():
    """A retried search must replace the field's text, not add to it."""
    step = ActionStep(
        step_type=StepType.TYPE_AND_SUBMIT, description="d", target="gtx 1060"
    )

    action_state = _build_action_state(LoopState(task="t", retries=1), step)

    assert action_state.replace_existing is True


@patch("agent.loop.loop_graph._locate", return_value=(300, 400))
def test_double_click_gets_its_coordinates_from_the_eyes(mock_locate):
    """A double click needs the same lookup as a click, so the Hands
    receive the coordinates of the described element."""
    step = ActionStep(
        step_type=StepType.DOUBLE_CLICK, description="d", target="the Reports folder"
    )

    action_state = _build_action_state(LoopState(task="t"), step)

    mock_locate.assert_called_once()
    assert (action_state.x, action_state.y) == (300, 400)


@patch("agent.loop.loop_graph.screen_change_fraction", return_value=0.0)
@patch("agent.loop.loop_graph.wait_until_stable", return_value=("after.png", True))
def test_verify_step_checks_that_file_explorer_opened(_stable, _fraction):
    """A File Explorer window changes the screen when it opens, so a
    dead screen means the shortcut was lost and must be flagged."""
    new_state = verify_step(_loop_state(StepType.OPEN_FILE_EXPLORER))

    assert new_state.error == "open_file_explorer had no visible effect on the screen."


@patch("agent.loop.loop_graph._locate", return_value=(300, 40))
def test_search_in_field_locates_the_field_not_the_text(mock_locate):
    """The box to click is described by field, while target holds the
    text to search, so the Eyes must be asked about the field."""
    step = ActionStep(
        step_type=StepType.SEARCH_IN_FIELD,
        description="d",
        target="gtx 1060",
        field="the address bar",
    )

    action_state = _build_action_state(LoopState(task="t"), step)

    assert mock_locate.call_args.args[1] == "the address bar"
    assert (action_state.x, action_state.y) == (300, 40)
    assert action_state.replace_existing is False


def test_search_in_field_without_a_field_is_a_failed_attempt():
    """Without a described box there is nothing to click, so the step
    must fail with an ActionError that the loop turns into a retry."""
    step = ActionStep(
        step_type=StepType.SEARCH_IN_FIELD, description="d", target="gtx 1060"
    )

    with pytest.raises(ActionError):
        _build_action_state(LoopState(task="t"), step)


@patch("agent.loop.loop_graph._locate", return_value=(300, 40))
def test_search_in_field_replaces_existing_text_on_retry(_locate):
    """A retried search must replace the box's text, not add to it."""
    step = ActionStep(
        step_type=StepType.SEARCH_IN_FIELD,
        description="d",
        target="gtx 1060",
        field="the address bar",
    )

    action_state = _build_action_state(LoopState(task="t", retries=1), step)

    assert action_state.replace_existing is True


@pytest.mark.parametrize(
    ("decision", "target", "field"),
    [
        (
            DecisionType.SEARCH_IN_FIELD,
            "curriculo",
            "the search box of the File Explorer window",
        ),
        (
            DecisionType.CLICK,
            "the address bar at the top of the File Explorer window",
            "",
        ),
    ],
)
@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_rejects_explorer_address_and_search_boxes(
    mock_decide, decision, target, field
):
    """A weak Brain ignores the prompt rule, so the code must enforce it
    and hand the reason back for the next attempt."""
    mock_decide.return_value = NextAction(
        decision=decision,
        description="A step",
        target=target,
        field=field,
        reasoning="Because.",
    )

    new_state = decide_step(_decided_state())

    assert new_state.next_action is None
    assert "sidebar" in (new_state.error or "")
    assert new_state.iteration == 0


@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_allows_the_browser_address_bar(mock_decide):
    """The guard is only for File Explorer. Web searches must still work."""
    mock_decide.return_value = NextAction(
        decision=DecisionType.SEARCH_IN_FIELD,
        description="A step",
        target="gta 6 metacritic",
        field="the address bar at the top of the browser window",
        reasoning="Because.",
    )

    new_state = decide_step(_decided_state())

    assert new_state.next_action is not None
    assert new_state.error is None
