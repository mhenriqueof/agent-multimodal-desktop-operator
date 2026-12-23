"""Tests for the opening announcement."""

from unittest.mock import Mock

import pytest
from groq import APIError

from agent.brain import announcing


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
