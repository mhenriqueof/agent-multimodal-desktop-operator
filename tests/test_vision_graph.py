"""Tests for the vision element-locating graph."""

from unittest.mock import MagicMock, patch

import pytest

from agent.vision_graph import (
    _get_client,
    _image_to_data_uri,
    _normalized_to_pixels,
    build_graph,
    locate_element,
)
from agent.vision_schemas import VisionState, VisualTarget

SCREENSHOT = "tests/fixtures/sample_screenshot_home.png"


def test_get_client_raises_without_api_key(monkeypatch):
    """A missing key must fail loudly, not send an unauthenticated request."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError):
        _get_client()


def test_get_client_targets_openrouter_without_retries(monkeypatch):
    """The client must point at OpenRouter and must not retry on its own."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    client = _get_client()
    assert "openrouter.ai" in str(client.base_url)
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


@patch("agent.vision_graph._get_llm")
def test_locate_element_converts_found_coordinates_to_pixels(mock_get_llm):
    """When found, the Node must convert Gemini's normalized coordinates
    into pixels before returning them."""
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = VisualTarget(
        found=True, x=500, y=500, reasoning="Found the search bar."
    )
    mock_get_llm.return_value = mock_structured_llm

    state = VisionState(image_path=SCREENSHOT, target_description="the search bar")

    result_state = locate_element(state)

    assert result_state.result is not None
    assert result_state.result.found is True
    assert result_state.result.x == 960
    assert result_state.result.y == 540


@patch("agent.vision_graph._get_llm")
def test_locate_element_skips_conversion_when_not_found(mock_get_llm):
    """A not-found result has no coordinates, so conversion must be
    skipped instead of crashing on None."""
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = VisualTarget(
        found=False, reasoning="No such button visible."
    )
    mock_get_llm.return_value = mock_structured_llm

    state = VisionState(image_path=SCREENSHOT, target_description="a missing button")

    result_state = locate_element(state)

    assert result_state.result is not None
    assert result_state.result.found is False
    assert result_state.result.x is None
    assert result_state.result.y is None


@patch("agent.vision_graph._get_llm")
def test_locate_element_preserves_input_fields(mock_get_llm):
    """The Node should return the original image path and description
    untouched, adding only the result."""
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = VisualTarget(
        found=False, reasoning="Nothing found."
    )
    mock_get_llm.return_value = mock_structured_llm

    state = VisionState(image_path=SCREENSHOT, target_description="the cart icon")

    result_state = locate_element(state)

    assert result_state.image_path == SCREENSHOT
    assert result_state.target_description == "the cart icon"


@patch("agent.vision_graph._get_llm")
def test_build_graph_runs_end_to_end(mock_get_llm):
    """The compiled graph should accept a plain dict and return the
    located result."""
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = VisualTarget(
        found=True, x=100, y=100, reasoning="Found the logo."
    )
    mock_get_llm.return_value = mock_structured_llm

    graph = build_graph()
    output = graph.invoke(
        VisionState(image_path=SCREENSHOT, target_description="the logo")
    )

    assert output["result"].found is True


def test_get_llm_raises_without_api_key(monkeypatch):
    """A missing GOOGLE_API_KEY should fail fast with a clear message,
    not surface later as an obscure SDK error."""
    from agent.vision_graph import _get_llm

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        _get_llm()
