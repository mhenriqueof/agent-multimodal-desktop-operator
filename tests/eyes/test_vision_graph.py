"""Tests for the vision element-locating graph."""

import json
from unittest.mock import MagicMock, patch

import pytest
from openai import OpenAIError

from agent.eyes.vision_graph import (
    VisionError,
    _get_client,
    _image_to_data_uri,
    _normalized_to_pixels,
    _parse_target,
    _request_reply,
    build_graph,
    locate_element,
)
from agent.eyes.vision_schemas import VisionState
from agent.settings import EYES_BASE_URL

SCREENSHOT = "tests/fixtures/sample_screenshot_amazon_homepage.png"


def test_get_client_raises_without_api_key(monkeypatch):
    """A missing key must fail loudly, not send an unauthenticated request."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        _get_client()


def test_get_client_targets_eyes_provider_without_retries(monkeypatch):
    """The client must point at the Eyes provider and must not retry on its own."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    client = _get_client()
    assert client.api_key == "test-key"
    assert str(client.base_url) == EYES_BASE_URL
    assert client.max_retries == 0


def test_normalized_to_pixels_maps_corners_and_center():
    """The 0-1000 scale must map onto the real pixel dimensions."""
    assert _normalized_to_pixels(0, 0, 1920, 1080) == (0, 0)
    assert _normalized_to_pixels(1000, 1000, 1920, 1080) == (1920, 1080)
    assert _normalized_to_pixels(500, 500, 1920, 1080) == (960, 540)


def test_normalized_to_pixels_handles_different_axes_independently():
    """X scales by width and Y by height, so a mix-up between them
    would show up here."""
    # 250/1000 of 1920 = 480; 750/1000 of 1080 = 810
    assert _normalized_to_pixels(250, 750, 1920, 1080) == (480, 810)


def test_image_to_data_uri_detects_format_from_content():
    """The MIME type should come from the real image, not a guess."""
    data_uri = _image_to_data_uri(SCREENSHOT)
    assert data_uri.startswith("data:image/png;base64,")


@patch("agent.eyes.vision_graph._request_reply")
@patch("agent.eyes.vision_graph._get_client")
def test_locate_element_converts_found_coordinates_to_pixels(_client, mock_reply):
    """When found, the Node must convert the model's normalized
    coordinates into pixels before returning them."""
    mock_reply.return_value = json.dumps(
        {"found": True, "x": 500, "y": 500, "reasoning": "Found the search bar."}
    )

    state = VisionState(image_path=SCREENSHOT, target_description="the search bar")

    result_state = locate_element(state)

    assert result_state.result is not None
    assert result_state.result.found is True
    assert result_state.result.x == 960
    assert result_state.result.y == 540


@patch("agent.eyes.vision_graph._request_reply")
@patch("agent.eyes.vision_graph._get_client")
def test_locate_element_skips_conversion_when_not_found(_client, mock_reply):
    """A not-found result has no coordinates, so conversion must be
    skipped instead of crashing on None."""
    mock_reply.return_value = json.dumps(
        {"found": False, "x": None, "y": None, "reasoning": "No such button."}
    )

    state = VisionState(image_path=SCREENSHOT, target_description="a missing button")

    result_state = locate_element(state)

    assert result_state.result is not None
    assert result_state.result.found is False
    assert result_state.result.x is None
    assert result_state.result.y is None


@patch("agent.eyes.vision_graph._request_reply")
@patch("agent.eyes.vision_graph._get_client")
def test_locate_element_preserves_input_fields(_client, mock_reply):
    """The Node should return the original image path and description
    untouched, adding only the result."""
    mock_reply.return_value = json.dumps(
        {"found": False, "x": None, "y": None, "reasoning": "Nothing found."}
    )

    state = VisionState(image_path=SCREENSHOT, target_description="the cart icon")

    result_state = locate_element(state)

    assert result_state.image_path == SCREENSHOT
    assert result_state.target_description == "the cart icon"


@patch("agent.eyes.vision_graph._request_reply")
@patch("agent.eyes.vision_graph._get_client")
def test_build_graph_runs_end_to_end(_client, mock_reply):
    """The compiled graph should accept a plain dict and return the
    located result."""
    mock_reply.return_value = json.dumps(
        {"found": True, "x": 100, "y": 100, "reasoning": "Found the logo."}
    )

    graph = build_graph()
    output = graph.invoke(
        VisionState(image_path=SCREENSHOT, target_description="the logo")
    )

    assert output["result"].found is True


def _fake_client(*, choices=None, side_effect=None) -> MagicMock:
    client = MagicMock()
    create = client.chat.completions.create
    if side_effect is not None:
        create.side_effect = side_effect
    else:
        create.return_value.choices = choices
    return client


def _choice(content, finish_reason="stop") -> MagicMock:
    choice = MagicMock()
    choice.message.content = content
    choice.finish_reason = finish_reason
    return choice


def test_request_reply_returns_model_text():
    client = _fake_client(choices=[_choice('{"found": false}')])
    assert _request_reply(client, "data:image/png;base64,x", "button") == (
        '{"found": false}'
    )


def test_request_reply_wraps_sdk_errors():
    client = _fake_client(side_effect=OpenAIError("boom"))
    with pytest.raises(VisionError):
        _request_reply(client, "data:image/png;base64,x", "button")


def test_request_reply_rejects_response_without_choices():
    """Covers the HTTP 200 with an error body seen from Nvidia."""
    client = _fake_client(choices=[])
    with pytest.raises(VisionError):
        _request_reply(client, "data:image/png;base64,x", "button")


def test_request_reply_rejects_empty_content():
    """Covers the empty reply seen when reasoning ate the token budget."""
    client = _fake_client(choices=[_choice("", finish_reason="length")])
    with pytest.raises(VisionError, match="length"):
        _request_reply(client, "data:image/png;base64,x", "button")


def test_parse_target_reads_found_element():
    target = _parse_target('{"found": true, "x": 476, "y": 130, "reasoning": "bar"}')
    assert (target.found, target.x, target.y) == (True, 476, 130)


def test_parse_target_accepts_null_coordinates_when_not_found():
    target = _parse_target('{"found": false, "x": null, "y": null, "reasoning": "no"}')
    assert target.found is False
    assert target.x is None


def test_parse_target_ignores_text_around_the_json():
    target = _parse_target('Sure!\n{"found": false, "reasoning": "no"}\nDone.')
    assert target.found is False


def test_parse_target_rejects_reply_without_json():
    with pytest.raises(VisionError):
        _parse_target("I could not find it.")


def test_parse_target_rejects_wrong_schema():
    with pytest.raises(VisionError):
        _parse_target('{"found": "maybe"}')


def test_parse_target_error_shows_the_raw_reply() -> None:
    """A broken reply must appear in the error, or its shape stays a guess."""
    with pytest.raises(VisionError, match="y=776"):
        _parse_target('{"found": true, "x": 108, y=776')


def test_parse_target_recovers_unquoted_key() -> None:
    """The known breakage (y=776) must still give a usable target."""
    target = _parse_target('{"found": true, "x": 108, y=776}')

    assert (target.found, target.x, target.y) == (True, 108, 776)


def test_parse_target_does_not_guess_a_missing_coordinate() -> None:
    """A missing coordinate must never become a click at a guessed place."""
    with pytest.raises(VisionError):
        _parse_target('{"found": true, "x": 108, reasoning=oops}')


def test_parse_target_rejects_out_of_range_coordinates() -> None:
    """Coordinates beyond the 0-1000 scale would land off-screen."""
    with pytest.raises(VisionError):
        _parse_target('{"found": true, "x": 5000, y=776}')


def test_parse_target_does_not_rescue_a_not_found_reply() -> None:
    """A reply that says not found must not be turned into a click."""
    with pytest.raises(VisionError):
        _parse_target('{"found": false, "x": 10, y=20}')
