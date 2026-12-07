"""Tests for the agent's vision Pydantic schemas."""

import pytest
from pydantic import ValidationError

from agent.eyes.vision_schemas import VisionState, VisualTarget


def test_visual_target_found_with_coordinates():
    """A found target should carry its pixel coordinates."""
    target = VisualTarget(found=True, x=100, y=200, reasoning="Located the search bar.")
    assert target.found is True
    assert target.x == 100
    assert target.y == 200


def test_visual_target_not_found_defaults_coordinates_to_none():
    """When nothing matches, coordinates must default to None rather than
    forcing callers to invent placeholder values like 0."""
    target = VisualTarget(found=False, reasoning="No matching element visible.")
    assert target.x is None
    assert target.y is None


def test_visual_target_requires_reasoning():
    """Reasoning is mandatory: it's what makes failures debuggable."""
    with pytest.raises(ValidationError):
        VisualTarget(found=True, x=1, y=1)  # type: ignore


def test_vision_state_result_defaults_to_none():
    """A fresh VisionState has no result yet, since locating happens
    later, inside the graph's Node."""
    state = VisionState(
        image_path="tests/fixtures/sample_screenshot.png",
        target_description="the search bar",
    )
    assert state.result is None
