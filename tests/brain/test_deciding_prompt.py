"""Tests for what the Brain's prompt and the screen description promise."""

from agent.brain.deciding import _SYSTEM_PROMPT
from agent.settings import EYES_SCREEN_DESCRIPTION_QUESTION


def test_the_brain_prompt_offers_ask_user():
    """A Brain that does not know ask_user would keep trying to click."""
    assert "ask_user" in _SYSTEM_PROMPT


def test_the_screen_description_asks_about_verifications():
    """The Brain only knows about a CAPTCHA if the Eyes mention it."""
    assert "CAPTCHA" in EYES_SCREEN_DESCRIPTION_QUESTION


def test_prompt_does_not_tell_the_brain_how_the_user_confirms():
    """How to confirm belongs to the code, so a new key never needs a new prompt."""
    assert "press Enter" not in _SYSTEM_PROMPT


def test_prompt_says_old_readings_may_be_outdated() -> None:
    """An old 'loading' reading once made the agent wait on a loaded page."""
    assert "Readings describe EARLIER screens" in _SYSTEM_PROMPT
