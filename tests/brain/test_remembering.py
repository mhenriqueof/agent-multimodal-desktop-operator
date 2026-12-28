"""Tests for the long-term fact extraction."""

from unittest.mock import MagicMock, patch

import pytest
from groq import BadRequestError

from agent.brain.remembering import (
    _SYSTEM_PROMPT,
    FactList,
    RememberingError,
    reject_secrets,
    reject_tool_facts,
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
        FactList(facts=["The resume folder is in Documents"])
    )

    result = update_facts("open resume", ["Opened File Explorer."], [])

    assert result == ["The resume folder is in Documents"]


@patch("agent.brain.remembering._get_llm")
def test_update_facts_filters_secrets_from_the_models_list(mock_get_llm):
    """A fact with a secret must be dropped even if the model returns it."""
    mock_get_llm.return_value = _mock_llm(
        FactList(
            facts=["The login password is 1234", "The resume folder is in Documents"]
        )
    )

    result = update_facts("open resume", [], [])

    assert result == ["The resume folder is in Documents"]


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


def test_reject_tool_facts_drops_new_facts_about_the_agents_tools():
    """How the agent opens things is not knowledge about the user's computer,
    and it competes with the agent's own actions."""
    facts = [
        "The resume folder is in Documents",
        "File Explorer can be opened from the Start menu.",
    ]

    assert reject_tool_facts(facts, []) == ["The resume folder is in Documents"]


def test_reject_tool_facts_keeps_facts_that_were_already_stored():
    """A fact the user edited or kept must never be removed by this filter."""
    existing = ["File Explorer opens from the Start menu icon."]

    assert reject_tool_facts(existing, existing) == existing


@patch("agent.brain.remembering._get_llm")
def test_update_facts_drops_new_facts_about_the_agents_tools(mock_get_llm):
    """The filter must be wired into update_facts, not just exist."""
    mock_get_llm.return_value = _mock_llm(
        FactList(
            facts=[
                "File Explorer opens from the Start menu.",
                "The resume folder is in Documents",
            ]
        )
    )

    result = update_facts("open resume", [], [])

    assert result == ["The resume folder is in Documents"]


def test_prompt_keeps_websites_and_one_off_requests_out() -> None:
    """Such facts once leaked into memory and could steer later tasks."""
    assert "Never remember how a website works" in _SYSTEM_PROMPT
    assert "What one task asked for" in _SYSTEM_PROMPT
