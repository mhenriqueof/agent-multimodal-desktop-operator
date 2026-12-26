"""Tests for the final answer composition."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from agent.brain.answering import AnswerError, _get_llm, compose_answer_text
from agent.settings import BRAIN_MODEL


def _llm_reply(content) -> SimpleNamespace:
    """Builds a minimal LLM response holding the given content."""
    return SimpleNamespace(content=content)


@patch("agent.brain.answering._get_llm")
def test_compose_answer_text_returns_the_stripped_reply(mock_llm):
    """The model's text is returned without surrounding whitespace,
    ready to be spoken."""
    mock_llm.return_value.invoke.return_value = _llm_reply("  The price is $79.97.\n")

    answer = compose_answer_text("Find the card", ["MSI card, $79.97"], [])

    assert answer == "The price is $79.97."


@patch("agent.brain.answering._get_llm")
def test_compose_answer_text_sends_the_task_and_numbered_readings(mock_llm):
    """The model must receive the task and every reading in order,
    since it can only use what it is given."""
    mock_llm.return_value.invoke.return_value = _llm_reply("ok")

    compose_answer_text("Find the card", ["first reading", "second reading"], [])

    messages = mock_llm.return_value.invoke.call_args.args[0]
    human_text = messages[1][1]
    assert "Task: Find the card" in human_text
    assert "1. first reading" in human_text
    assert "2. second reading" in human_text


@patch("agent.brain.answering._get_llm")
def test_compose_answer_text_says_so_when_nothing_was_read(mock_llm):
    """With no readings, the model must be told that explicitly, so it
    says it found nothing instead of inventing an answer."""
    mock_llm.return_value.invoke.return_value = _llm_reply("I found nothing.")

    compose_answer_text("Find the card", [], [])

    messages = mock_llm.return_value.invoke.call_args.args[0]
    assert "(nothing was read from the screen)" in messages[1][1]


@pytest.mark.parametrize("content", ["", "   ", ["not", "text"]])
@patch("agent.brain.answering._get_llm")
def test_compose_answer_text_rejects_unusable_replies(mock_llm, content):
    """An empty or non-text reply is useless to speak, so it must
    fail loudly and let the loop treat it as a failed attempt."""
    mock_llm.return_value.invoke.return_value = _llm_reply(content)

    with pytest.raises(AnswerError):
        compose_answer_text("Find the card", ["MSI card, $79.97"], [])


@patch("agent.brain.answering._get_llm")
def test_compose_answer_text_sends_the_numbered_actions(mock_llm):
    """An action-only task has nothing to read, so the model needs the
    actions to confirm what was done."""
    mock_llm.return_value.invoke.return_value = _llm_reply("ok")

    compose_answer_text(
        "Open the Downloads folder",
        [],
        ["Opened File Explorer.", 'Clicked "the Downloads folder" at (80, 300).'],
    )

    messages = mock_llm.return_value.invoke.call_args.args[0]
    human_text = messages[1][1]
    assert "1. Opened File Explorer." in human_text
    assert '2. Clicked "the Downloads folder" at (80, 300).' in human_text


@patch("agent.brain.answering._get_llm")
def test_compose_answer_text_says_so_when_no_actions_were_done(mock_llm):
    """With no actions, the model must be told explicitly, so it never
    claims the agent did something it did not."""
    mock_llm.return_value.invoke.return_value = _llm_reply("ok")

    compose_answer_text("Find the card", ["MSI card, $79.97"], [])

    messages = mock_llm.return_value.invoke.call_args.args[0]
    assert "(no actions were done)" in messages[1][1]


def test_get_llm_requires_the_api_key(monkeypatch):
    """A missing key must fail with a clear message instead of a
    confusing error from the API client."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        _get_llm()


@patch("agent.brain.answering.ChatGroq")
def test_get_llm_uses_the_brain_model_without_randomness(mock_chat, monkeypatch):
    """The answer must come from the Brain's model with temperature 0,
    so the same readings give the same answer."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    _get_llm()

    kwargs = mock_chat.call_args.kwargs
    assert kwargs["model"] == BRAIN_MODEL
    assert kwargs["temperature"] == 0
    assert isinstance(kwargs["api_key"], SecretStr)
    assert kwargs["api_key"].get_secret_value() == "test-key"


def test_final_screen_reaches_the_model() -> None:
    """Without it, a successful action can be reported as unconfirmed."""
    with patch("agent.brain.answering._get_llm") as get_llm:
        get_llm.return_value.invoke.return_value.content = "Done."
        compose_answer_text("open a game", [], [], final_screen="Inside a tent")

    messages = get_llm.return_value.invoke.call_args.args[0]
    assert "Inside a tent" in messages[1][1]
