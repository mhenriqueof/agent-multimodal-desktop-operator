"""Tests for the long-term fact extraction."""

from unittest.mock import MagicMock, patch

import pytest
from groq import BadRequestError

from agent.brain.remembering import (
    FactList,
    RememberingError,
    reject_secrets,
    update_facts,
)


def _mock_llm(result):
    """Builds a fake structured-output LLM that returns the given result."""
    llm = MagicMock()
    llm.invoke.return_value = result
    return llm


def test_reject_secrets_drops_sensitive_facts_and_keeps_the_rest():
    """The memory must not rely only on the model obeying its prompt."""
    facts = [
        "The resume folder is in Documents",
        "The wifi password is hunter2",
        "The key is sk-abc123",
    ]

    assert reject_secrets(facts) == ["The resume folder is in Documents"]


@patch("agent.brain.remembering._get_llm")
def test_update_facts_returns_the_models_list(mock_get_llm):
    """The caller gets the full updated list, so outdated facts can be dropped."""
    mock_get_llm.return_value = _mock_llm(
        FactList(facts=["Steam is in the Start menu"])
    )

    result = update_facts("open steam", ["Opened the Start menu."], [])

    assert result == ["Steam is in the Start menu"]


@patch("agent.brain.remembering._get_llm")
def test_update_facts_filters_secrets_from_the_models_list(mock_get_llm):
    """A fact with a secret must be dropped even if the model returns it."""
    mock_get_llm.return_value = _mock_llm(
        FactList(facts=["The login password is 1234", "Steam is in the Start menu"])
    )

    result = update_facts("open steam", [], [])

    assert result == ["Steam is in the Start menu"]


@patch("agent.brain.remembering._get_llm")
def test_update_facts_sends_existing_facts_and_actions_to_the_model(mock_get_llm):
    """The model can only keep or replace facts it was actually shown."""
    llm = _mock_llm(FactList(facts=[]))
    mock_get_llm.return_value = llm

    update_facts("open folder", ["Opened File Explorer."], ["Old fact"])

    human_message = llm.invoke.call_args.args[0][1][1]
    assert "Old fact" in human_message
    assert "Opened File Explorer." in human_message


@patch("agent.brain.remembering._get_llm")
def test_update_facts_raises_on_unusable_reply(mock_get_llm):
    """A reply that is not a FactList must not be saved as memory."""
    mock_get_llm.return_value = _mock_llm(None)

    with pytest.raises(RememberingError):
        update_facts("task", [], [])


@patch("agent.brain.remembering._get_llm")
def test_update_facts_wraps_provider_rejection(mock_get_llm):
    """A provider 400 must surface as our error, so the loop can log it."""
    llm = MagicMock()
    llm.invoke.side_effect = BadRequestError(
        "bad", response=MagicMock(status_code=400), body=None
    )
    mock_get_llm.return_value = llm

    with pytest.raises(RememberingError):
        update_facts("task", [], [])
