"""Tests for the opening announcement."""

from unittest.mock import Mock, patch

import pytest
from groq import APIError

from agent.brain import announcing
from agent.voice.language import Language


def _fake_llm(monkeypatch, **invoke) -> None:
    """Replaces the Groq model with a mock whose invoke is configured."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    llm = Mock()
    llm.invoke.configure_mock(**invoke)
    monkeypatch.setattr(announcing, "ChatGroq", Mock(return_value=llm))


def test_compose_announcement_returns_clean_text(monkeypatch):
    """The sentence is spoken as is, so it must come without stray whitespace."""
    _fake_llm(monkeypatch, return_value=Mock(content="  I'll open it.\n"))

    assert announcing.compose_announcement("open it") == "I'll open it."


@pytest.mark.parametrize(
    "invoke",
    [
        {"return_value": Mock(content="   ")},
        {"side_effect": APIError("boom", Mock(), body=None)},
    ],
    ids=["empty_reply", "request_failure"],
)
def test_compose_announcement_reports_failures(monkeypatch, invoke):
    """The loop relies on one error type to carry on without an announcement."""
    _fake_llm(monkeypatch, **invoke)

    with pytest.raises(announcing.AnnouncementError):
        announcing.compose_announcement("open it")


def test_prompt_names_the_detected_language() -> None:
    """A foreign name in the task must not change the spoken language."""
    with (
        patch.dict("os.environ", {"GROQ_API_KEY": "test-key"}),
        patch("agent.brain.announcing.ChatGroq") as chat,
    ):
        chat.return_value.invoke.return_value.content = "Opening it."
        announcing.compose_announcement("Load the save Henrique", Language.ENGLISH)

    messages = chat.return_value.invoke.call_args.args[0]
    assert "Write in English." in messages[0][1]
