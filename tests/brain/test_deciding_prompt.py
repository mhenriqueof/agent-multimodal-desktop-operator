"""
Tests for what the Brain's prompt and the screen description promise.

The CAPTCHA flow only works if the Eyes report a verification and the
Brain knows it may ask the user for help, so the two texts are checked.
"""

from agent.brain.deciding import _SYSTEM_PROMPT
from agent.settings import EYES_SCREEN_DESCRIPTION_QUESTION


def test_the_brain_prompt_offers_ask_user():
    """A Brain that does not know ask_user would keep trying to click."""
    assert "ask_user" in _SYSTEM_PROMPT


def test_the_screen_description_asks_about_verifications():
    """The Brain only knows about a CAPTCHA if the Eyes mention it."""
    assert "CAPTCHA" in EYES_SCREEN_DESCRIPTION_QUESTION
