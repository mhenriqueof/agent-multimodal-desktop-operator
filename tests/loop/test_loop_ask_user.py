"""Tests for asking the user for help inside the loop."""

from unittest.mock import patch

import pytest

from agent.loop.loop_graph import LoopError, ask_user_step, decide_step, route_decision
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import DecisionType, NextAction
from agent.settings import (
    LISTENING_CONFIRM_SPOKEN,
    LOOP_REPEAT_FAIL_COUNT,
    USER_WAIT_TIMEOUT_SECONDS,
)
from agent.voice.language import Language


def _ask() -> NextAction:
    """An ask_user decision with a recognizable message."""
    return NextAction(
        decision=DecisionType.ASK_USER,
        description="Resolva a verificação, por favor",
        reasoning="a CAPTCHA is shown",
    )


@pytest.fixture
def state() -> LoopState:
    """A Portuguese run in which the Brain decided to ask the user."""
    return LoopState(
        task="Pesquise algo",
        language=Language.PORTUGUESE,
        screen_description="a CAPTCHA page",
        next_action=_ask(),
    )


@patch("agent.loop.loop_graph.wait_for_confirmation", return_value=True)
@patch("agent.loop.loop_graph.say")
def test_ask_user_speaks_then_waits_for_the_user(
    mock_say, mock_wait, state, silent_narrator
):
    """The user must hear the request before the agent starts waiting."""
    order: list[str] = []
    silent_narrator.wait_until_quiet.side_effect = lambda: order.append("quiet")
    mock_say.side_effect = lambda *args: order.append("say")
    mock_wait.side_effect = lambda *args: order.append("wait") or True

    ask_user_step(state)

    assert order == ["quiet", "say", "wait"]
    mock_say.assert_called_once_with(
        f"Resolva a verificação, por favor. {LISTENING_CONFIRM_SPOKEN['pt']}",
        Language.PORTUGUESE,
    )


@patch("agent.loop.loop_graph.wait_for_confirmation", return_value=True)
@patch("agent.loop.loop_graph.say")
def test_ask_user_adds_the_instruction_in_the_task_language(mock_say, mock_wait, state):
    """The user must hear how to confirm, once, in the language of the task."""
    action = NextAction(
        decision=DecisionType.ASK_USER,
        description="Please solve the verification.",
        reasoning="a CAPTCHA is shown",
    )
    english = state.model_copy(
        update={"language": Language.ENGLISH, "next_action": action}
    )

    ask_user_step(english)

    mock_say.assert_called_once_with(
        f"Please solve the verification. {LISTENING_CONFIRM_SPOKEN['en']}",
        Language.ENGLISH,
    )


@patch("agent.loop.loop_graph.wait_for_confirmation", return_value=True)
@patch("agent.loop.loop_graph.say")
def test_ask_user_records_the_help_and_keeps_running(mock_say, mock_wait, state):
    """After the user is done, the loop must look at the screen again."""
    new_state = ask_user_step(state.model_copy(update={"error": "old"}))

    assert new_state.status == LoopStatus.RUNNING
    assert new_state.error is None
    assert [r.summary for r in new_state.history] == [
        "Asked the user for help and waited."
    ]


@patch("agent.loop.loop_graph.wait_for_confirmation", return_value=True)
@patch("agent.loop.loop_graph.say")
def test_ask_user_waits_with_the_configured_timeout(mock_say, mock_wait, state):
    """The wait must be limited, so a forgotten CAPTCHA cannot hang the run."""
    ask_user_step(state)

    mock_wait.assert_called_once_with(USER_WAIT_TIMEOUT_SECONDS)


@patch("agent.loop.loop_graph.wait_for_confirmation", return_value=False)
@patch("agent.loop.loop_graph.say")
def test_ask_user_fails_the_run_when_the_user_never_answers(mock_say, mock_wait, state):
    """Retrying would repeat a five-minute wait, so the run ends."""
    new_state = ask_user_step(state)

    assert new_state.status == LoopStatus.FAILED
    assert new_state.error == "The user did not answer in time."


def test_ask_user_rejects_another_decision(state):
    """The node must only run for an ask_user decision."""
    wrong = state.model_copy(
        update={
            "next_action": NextAction(
                decision=DecisionType.FINISH, description="x", reasoning="y"
            )
        }
    )

    with pytest.raises(LoopError):
        ask_user_step(wrong)


def test_route_decision_sends_ask_user_to_its_node(state):
    """Without this route, the decision would be sent to the Hands."""
    assert route_decision(state) == "ask"


@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action", return_value=_ask())
def test_decide_step_does_not_narrate_ask_user(
    mock_decide, mock_facts, state, silent_narrator
):
    """The node speaks the request itself, a narration would repeat it."""
    decide_step(state.model_copy(update={"next_action": None}))

    silent_narrator.narrate.assert_not_called()


@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action", return_value=_ask())
def test_asking_the_user_is_not_counted_as_a_loop(mock_decide, mock_facts, state):
    """A run can meet more than one CAPTCHA, and that is not a stuck Brain."""
    counts = {"ask_user:": LOOP_REPEAT_FAIL_COUNT - 1}

    new_state = decide_step(
        state.model_copy(update={"next_action": None, "decision_counts": counts})
    )

    assert new_state.status == LoopStatus.RUNNING
