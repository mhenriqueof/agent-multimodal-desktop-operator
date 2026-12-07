"""Tests for the screen reading graph."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from openai import OpenAIError

from agent.eyes.reading_graph import _request_answer, build_graph, read_screen_text
from agent.eyes.reading_schemas import ReadingState
from agent.eyes.vision_graph import VisionError


def _reply(content: str | None, finish_reason: str = "stop") -> SimpleNamespace:
    """Builds a minimal chat completion response with one choice."""
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


def test_request_answer_returns_the_stripped_reply_and_sends_the_question():
    """The model's text is returned without surrounding whitespace, and
    the request must carry both the question and the screenshot."""
    client = MagicMock()
    client.chat.completions.create.return_value = _reply("  $24.59  \n")

    answer = _request_answer(client, "data:image/png;base64,abc", "the price")

    assert answer == "$24.59"
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    user_content = messages[1]["content"]
    assert user_content[0] == {"type": "text", "text": "the price"}
    assert user_content[1]["image_url"]["url"] == "data:image/png;base64,abc"


def test_request_answer_wraps_request_failures():
    """API failures must surface as VisionError, like in the locating
    step, so the loop can treat them as a failed attempt."""
    client = MagicMock()
    client.chat.completions.create.side_effect = OpenAIError("boom")

    with pytest.raises(VisionError, match="boom"):
        _request_answer(client, "data:uri", "the price")


def test_request_answer_rejects_a_response_without_choices():
    """Some providers answer HTTP 200 with an error body and no
    choices, which must not crash with an IndexError."""
    client = MagicMock()
    client.chat.completions.create.return_value = SimpleNamespace(choices=[])

    with pytest.raises(VisionError, match="no choices"):
        _request_answer(client, "data:uri", "the price")


@pytest.mark.parametrize("content", [None, "", "   "])
def test_request_answer_rejects_empty_replies(content):
    """An empty reply is useless to the loop, and the finish reason
    helps to find out why it was empty (e.g. the token limit)."""
    client = MagicMock()
    client.chat.completions.create.return_value = _reply(content, "length")

    with pytest.raises(VisionError, match="finish_reason=length"):
        _request_answer(client, "data:uri", "the price")


@patch("agent.eyes.reading_graph._request_answer", return_value="$24.59")
@patch("agent.eyes.reading_graph._get_client")
@patch("agent.eyes.reading_graph._image_to_data_uri", return_value="data:uri")
def test_read_screen_text_populates_answer_and_preserves_input(
    _uri, mock_client, mock_request
):
    """The Node should return the original image and question
    untouched, adding only the answer."""
    state = ReadingState(image_path="shot.png", question="the price")

    result = read_screen_text(state)

    mock_request.assert_called_once_with(
        mock_client.return_value, "data:uri", "the price"
    )
    assert result.answer == "$24.59"
    assert result.image_path == "shot.png"
    assert result.question == "the price"


@patch("agent.eyes.reading_graph._request_answer", return_value="$24.59")
@patch("agent.eyes.reading_graph._get_client")
@patch("agent.eyes.reading_graph._image_to_data_uri", return_value="data:uri")
def test_build_graph_runs_end_to_end(_uri, _client, _request):
    """The compiled graph should accept a state and return the
    answer."""
    output = build_graph().invoke(
        ReadingState(image_path="shot.png", question="the price")
    )

    assert output["answer"] == "$24.59"
