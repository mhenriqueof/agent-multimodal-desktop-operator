"""Tests for the global hotkey listener, with the Windows API mocked."""

import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from agent.voice.hotkey import HotkeyError, HotkeyListener

_WM_HOTKEY = 0x0312


@pytest.fixture(autouse=True)
def user32():
    """Replaces the Windows API, so no test registers a real hotkey."""
    fake = MagicMock()
    fake.RegisterHotKey.return_value = 1
    fake.PeekMessageW.return_value = 0
    with patch("agent.voice.hotkey.ctypes.WinDLL", return_value=fake):
        yield fake


@pytest.fixture
def listener():
    """A listener that is always stopped at the end of the test."""
    created = HotkeyListener(virtual_key=0x4D)
    yield created
    created.stop()


def _hotkey_trigger(user32: MagicMock) -> threading.Event:
    """Makes PeekMessageW report one WM_HOTKEY each time the event is set."""
    trigger = threading.Event()

    def fake_peek(pointer, *_arguments):
        if not trigger.is_set():
            return 0
        trigger.clear()
        pointer._obj.message = _WM_HOTKEY
        return 1

    user32.PeekMessageW.side_effect = fake_peek
    return trigger


def test_start_registers_ctrl_alt_with_no_repeat(user32, listener):
    """Holding the keys must not fire the hotkey again and again."""
    listener.start()

    user32.RegisterHotKey.assert_called_once_with(None, 1, 0x4003, 0x4D)


def test_start_raises_when_windows_refuses_the_hotkey(user32, listener):
    """Another program owning the combination must be an explicit error."""
    user32.RegisterHotKey.return_value = 0

    with pytest.raises(HotkeyError, match="Could not register"):
        listener.start()


def test_start_twice_registers_only_once(user32, listener):
    """A second start must not register the same hotkey again."""
    listener.start()
    listener.start()

    user32.RegisterHotKey.assert_called_once()


def test_wait_for_press_returns_true_after_a_press(user32, listener):
    """A press that happens while waiting must end the wait."""
    trigger = _hotkey_trigger(user32)
    listener.start()
    threading.Timer(0.1, trigger.set).start()

    assert listener.wait_for_press(timeout_seconds=2.0) is True


def test_wait_for_press_returns_false_on_timeout(listener):
    """With no press, the wait must give up instead of hanging."""
    listener.start()

    assert listener.wait_for_press(timeout_seconds=0.1) is False


def test_wait_for_press_ignores_a_press_made_before_it(user32, listener):
    """An old press must not count as the answer to a new question."""
    trigger = _hotkey_trigger(user32)
    listener.start()
    trigger.set()
    time.sleep(0.2)

    assert listener.wait_for_press(timeout_seconds=0.1) is False


def test_stop_unregisters_the_hotkey(user32, listener):
    """The hotkey must be released, or it stays taken until the program ends."""
    listener.start()
    listener.stop()

    user32.UnregisterHotKey.assert_called_once_with(None, 1)
    