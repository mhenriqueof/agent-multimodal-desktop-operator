"""Tests for the Brain's next-action decision."""

from unittest.mock import MagicMock, patch

import httpx
import pytest
from groq import AuthenticationError, BadRequestError

from agent.brain.deciding import DecisionError, _build_context, decide_next_action
from agent.planning_schemas import DecisionType, NextAction


def _action() -> NextAction:
    return NextAction(
        decision=DecisionType.CLICK,
        description="Click the search box",
        target="the search box in the middle of the page",
        reasoning="The page is open and the box is visible.",
    )


def _human_message(mock_llm) -> str:
    messages = mock_llm.return_value.invoke.call_args.args[0]
    return messages[1][1]


@patch("agent.brain.deciding._get_llm")
def test_decide_next_action_returns_the_brains_decision(mock_llm):
    """The caller gets the validated action exactly as the Brain
    chose it, with nothing added or changed on the way."""
    mock_llm.return_value.invoke.return_value = _action()

    action = decide_next_action("Find a movie", "A browser.", [], [])

    assert action == _action()


@patch("agent.brain.deciding._get_llm")
def test_decide_next_action_sends_everything_the_brain_needs(mock_llm):
    """The Brain decides only from what it is told, so the task, the
    screen, the history, the readings and the last error must all
    reach it."""
    mock_llm.return_value.invoke.return_value = _action()

    decide_next_action(
        "Find a movie",
        "A browser with the Google page.",
        ["Clicked at (842, 402)."],
        ["The score is 91."],
        "click failed: not found",
    )

    message = _human_message(mock_llm)
    assert "Find a movie" in message
    assert "A browser with the Google page." in message
    assert "1. Clicked at (842, 402)." in message
    assert "1. The score is 91." in message
    assert "click failed: not found" in message


@patch("agent.brain.deciding._get_llm")
def test_decide_next_action_marks_empty_history_and_no_error(mock_llm):
    """At the start there is no history and no error. The Brain must
    be told so, instead of seeing empty sections or a made-up error."""
    mock_llm.return_value.invoke.return_value = _action()

    decide_next_action("Find a movie", "A desktop.", [], [])

    message = _human_message(mock_llm)
    assert "(none yet)" in message
    assert "(nothing yet)" in message
    assert "failed" not in message


@patch("agent.brain.deciding._get_llm")
def test_decide_next_action_rejects_an_unusable_reply(mock_llm):
    """Structured output can come back empty. That must be a clear
    error, not a None that breaks the loop later."""
    mock_llm.return_value.invoke.return_value = None

    with pytest.raises(DecisionError):
        decide_next_action("Find a movie", "A desktop.", [], [])


def test_decide_next_action_requires_the_api_key(monkeypatch):
    """Without the key no request can work, so the error must name the
    missing setting."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        decide_next_action("Find a movie", "A desktop.", [], [])


def _groq_error(error_class: type, status_code: int):
    request = httpx.Request("POST", "https://api.groq.com")
    response = httpx.Response(status_code, request=request)
    return error_class("boom", response=response, body=None)


def test_decide_turns_a_rejected_reply_into_a_decision_error() -> None:
    """A Brain that answers in plain text must be recorded as a failed
    attempt and retried, not crash the whole run."""
    with patch("agent.brain.deciding._get_llm") as get_llm:
        get_llm.return_value.invoke.side_effect = _groq_error(BadRequestError, 400)

        with pytest.raises(DecisionError, match="rejected"):
            decide_next_action("task", "A desktop.", [], [])


def test_decide_does_not_hide_other_provider_errors() -> None:
    """A wrong API key is a setup problem. Retrying it would waste
    requests, so it must still surface as it is."""
    with patch("agent.brain.deciding._get_llm") as get_llm:
        get_llm.return_value.invoke.side_effect = _groq_error(AuthenticationError, 401)

        with pytest.raises(AuthenticationError):
            decide_next_action("task", "A desktop.", [], [])


def test_context_nudges_to_finish_when_something_was_read() -> None:
    """With readings in hand, the Brain must be reminded it can finish."""
    message = _build_context("task", "A page.", [], ["Christopher Nolan"], None, [])

    assert "You have read 1 thing(s)" in message
    assert "decide finish" in message


def test_context_has_no_finish_nudge_before_any_reading() -> None:
    """Nothing read yet means nothing to finish from, so no nudge."""
    message = _build_context("task", "A page.", [], [], None, [])

    assert "decide finish" not in message


def test_build_context_includes_remembered_facts():
    """The Brain can only use facts it is shown, and they must be marked as hints."""
    context = _build_context(
        "open folder", "desktop", [], [], None, ["Steam is in the Start menu"]
    )

    assert "Steam is in the Start menu" in context
    assert "hints" in context


def test_build_context_omits_facts_section_when_empty():
    """An empty memory must not add noise to the prompt."""
    context = _build_context("open folder", "desktop", [], [], None, [])

    assert "Remembered facts" not in context


def _bad_request() -> BadRequestError:
    response = MagicMock(status_code=400, headers={})
    return BadRequestError("tool call rejected", response=response, body=None)


@patch("agent.brain.deciding._get_llm")
def test_decide_next_action_retries_once_with_a_tool_name_hint(mock_llm):
    """The provider sometimes rejects a good decision because the model
    used the action name as the tool name. One more try, with a hint,
    recovers it without costing the loop a failed attempt."""
    invoke = mock_llm.return_value.invoke
    invoke.side_effect = [_bad_request(), _action()]

    action = decide_next_action("Find a movie", "A browser.", [], [])

    assert action == _action()
    assert invoke.call_count == 2
    first = invoke.call_args_list[0].args[0][1][1]
    second = invoke.call_args_list[1].args[0][1][1]
    assert "NextAction" not in first
    assert "NextAction" in second


@patch("agent.brain.deciding._get_llm")
def test_decide_next_action_gives_up_after_the_last_attempt(mock_llm):
    """If every attempt is rejected, the failure must surface as a
    DecisionError, so the loop records it and does not crash."""
    invoke = mock_llm.return_value.invoke
    invoke.side_effect = [_bad_request(), _bad_request()]

    with pytest.raises(DecisionError):
        decide_next_action("Find a movie", "A browser.", [], [])

    assert invoke.call_count == 2
