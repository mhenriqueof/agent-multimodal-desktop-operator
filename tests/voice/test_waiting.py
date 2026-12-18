"""
Tests for waiting until the user presses Enter.

The keyboard is replaced by a fake, so no real key is needed. What
matters is that only Enter ends the wait, that old keystrokes are
ignored, and that the wait cannot last forever.
"""

from unittest.mock import patch

import pytest

from agent.voice.waiting import wait_for_user


class FakeKeyboard:
    """A stand-in for msvcrt, fed with the keys the user would type."""

    def __init__(self, keys: list[str]) -> None:
        self.keys = list(keys)

    def kbhit(self) -> bool:
        return bool(self.keys)

    def getwch(self) -> str:
        return self.keys.pop(0)


@pytest.fixture
def keyboard():
    """Gives each test a fake keyboard, installed in place of msvcrt."""
    fake = FakeKeyboard([])
    with patch("agent.voice.waiting.msvcrt", fake):
        yield fake


def test_enter_ends_the_wait(keyboard):
    """Enter is the user's signal that they are done."""
    keyboard.keys = ["\r"]

    with patch("agent.voice.waiting._discard_pending_keys"):
        assert wait_for_user("go") is True


def test_other_keys_do_not_end_the_wait(keyboard):
    """A stray key press must not make the agent continue too early."""
    keyboard.keys = ["a", "b", "\r"]

    with patch("agent.voice.waiting._discard_pending_keys"):
        assert wait_for_user("go") is True

    assert keyboard.keys == []


def test_the_wait_gives_up_after_the_timeout(keyboard):
    """A user who walked away must not freeze the run forever."""
    keyboard.keys = ["x"]

    with patch("agent.voice.waiting._discard_pending_keys"):
        assert wait_for_user("go", timeout_seconds=0.05) is False


def test_keys_typed_before_the_wait_are_ignored(keyboard):
    """An old Enter must not skip the CAPTCHA the user has not solved."""
    keyboard.keys = ["\r"]

    assert wait_for_user("go", timeout_seconds=0.05) is False


def test_the_prompt_is_printed(keyboard, capsys):
    """The user needs to know what the agent is waiting for."""
    keyboard.keys = ["\r"]

    with patch("agent.voice.waiting._discard_pending_keys"):
        wait_for_user("Press Enter when you are done...")

    assert "Press Enter when you are done..." in capsys.readouterr().out
