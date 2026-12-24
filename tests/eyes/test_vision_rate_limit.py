"""Tests for waiting out the vision provider's rate limit."""

from unittest.mock import Mock

import pytest
from openai import InternalServerError, RateLimitError

from agent.eyes import vision_graph


def _rate_limit(message: str) -> RateLimitError:
    """Builds the error the client raises on HTTP 429."""
    return RateLimitError(message, response=Mock(), body=None)


def test_create_completion_waits_and_retries(monkeypatch):
    """A short per-minute limit must not fail the run."""
    sleep = Mock()
    monkeypatch.setattr(vision_graph.time, "sleep", sleep)
    client = Mock()
    client.chat.completions.create.side_effect = [
        _rate_limit("Please retry in 58.5s."),
        "response",
    ]

    assert vision_graph._create_completion(client, model="m") == "response"
    sleep.assert_called_once_with(59.5)


@pytest.mark.parametrize(
    "message",
    ["Please retry in 3600s.", "Quota exceeded."],
    ids=["wait_too_long", "no_delay_given"],
)
def test_create_completion_gives_up(monkeypatch, message):
    """The agent must never hang for hours or retry blindly."""
    sleep = Mock()
    monkeypatch.setattr(vision_graph.time, "sleep", sleep)
    client = Mock()
    client.chat.completions.create.side_effect = _rate_limit(message)

    with pytest.raises(RateLimitError):
        vision_graph._create_completion(client, model="m")
    sleep.assert_not_called()


def test_create_completion_backs_off_on_server_errors(monkeypatch):
    """A short demand spike must not fail the run."""
    sleep = Mock()
    monkeypatch.setattr(vision_graph.time, "sleep", sleep)
    busy = InternalServerError("busy", response=Mock(), body=None)
    client = Mock()
    client.chat.completions.create.side_effect = [busy, busy, "response"]

    assert vision_graph._create_completion(client, model="m") == "response"
    assert [call.args[0] for call in sleep.call_args_list] == [4.0, 8.0]
