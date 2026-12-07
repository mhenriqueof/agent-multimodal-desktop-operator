"""Tests for the agent's screen reading Pydantic schemas."""

import pytest
from pydantic import ValidationError

from agent.eyes.reading_schemas import ReadingState


def test_reading_state_holds_image_and_question():
    """A reading request needs the screenshot and what to look for."""
    state = ReadingState(
        image_path="shot.png",
        question="the prices of the first five results",
    )
    assert state.image_path == "shot.png"
    assert state.question == "the prices of the first five results"


def test_reading_state_answer_defaults_to_none():
    """A fresh state has no answer yet, since the reading happens
    later, inside the graph's Node."""
    state = ReadingState(image_path="shot.png", question="What is shown?")
    assert state.answer is None


def test_reading_state_requires_a_question():
    """Without a question there is nothing to read, so the state must
    not build without one."""
    with pytest.raises(ValidationError):
        ReadingState(image_path="shot.png")  # type: ignore
