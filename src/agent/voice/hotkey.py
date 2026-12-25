"""
Global hotkey that works from any window.

Uses the Windows RegisterHotKey function through ctypes, so no extra
library is needed. Windows ties a hotkey to the thread that registers
it, so a background thread registers it and reads its messages, and
the rest of the program only waits on an event.
"""

import ctypes
import threading
from ctypes import wintypes

from agent.settings import (
    LISTENING_HOTKEY_POLL_SECONDS,
    LISTENING_HOTKEY_START_TIMEOUT_SECONDS,
    LISTENING_HOTKEY_VIRTUAL_KEY,
)

_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_PM_REMOVE = 0x0001
_HOTKEY_ID = 1


class HotkeyError(Exception):
    """Raised when the global hotkey cannot be registered."""


class HotkeyListener:
    """
    Listens for Ctrl+Alt+<key> in the background, from any window.

    Call start() once, then wait_for_press() as many times as needed,
    and stop() at the end.
    """

    def __init__(self, virtual_key: int = LISTENING_HOTKEY_VIRTUAL_KEY) -> None:
        """
        Creates a listener. Nothing is registered until start().

        Args:
            virtual_key: The Windows virtual-key code of the key pressed
                together with Ctrl and Alt (0x4D is the M key).
        """
        self._virtual_key = virtual_key
        self._pressed = threading.Event()
        self._stop_requested = threading.Event()
        self._ready = threading.Event()
        self._error: str | None = None
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        """
        Registers the hotkey and starts listening. Does nothing if
        already started.

        Raises:
            HotkeyError: If Windows refuses the hotkey (for example,
                another program already uses it), or the background
                thread does not become ready in time.
        """
        if self._worker is not None:
            return

        self._stop_requested.clear()
        self._ready.clear()
        self._error = None
        worker = threading.Thread(target=self._run, name="hotkey", daemon=True)
        worker.start()

        if not self._ready.wait(LISTENING_HOTKEY_START_TIMEOUT_SECONDS):
            self._stop_requested.set()
            raise HotkeyError("The hotkey listener did not start in time.")
        if self._error is not None:
            raise HotkeyError(self._error)
        self._worker = worker

    def wait_for_press(self, timeout_seconds: float | None = None) -> bool:
        """
        Waits for the next press of the hotkey.

        Presses made before this call are discarded, so an old press
        never counts as a new one.

        Args:
            timeout_seconds: How long to wait. None waits forever.

        Returns:
            True if the hotkey was pressed, False if the time ran out.
        """
        self._pressed.clear()
        pressed = self._pressed.wait(timeout_seconds)
        self._pressed.clear()
        return pressed

    def consume_press(self) -> bool:
        """
        Checks, without waiting, whether the hotkey was pressed.

        Returns:
            True once for each press not used yet, False otherwise.
        """
        if not self._pressed.is_set():
            return False
        self._pressed.clear()
        return True

    def stop(self) -> None:
        """Unregisters the hotkey and ends the background thread."""
        self._stop_requested.set()
        if self._worker is not None:
            self._worker.join()
            self._worker = None

    def _run(self) -> None:
        """
        Worker loop: registers the hotkey and reports each press.

        Runs on its own thread, because Windows delivers the hotkey
        message to the thread that registered it.
        """
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        modifiers = _MOD_CONTROL | _MOD_ALT | _MOD_NOREPEAT
        if not user32.RegisterHotKey(None, _HOTKEY_ID, modifiers, self._virtual_key):
            self._error = (
                f"Could not register the hotkey (Windows error "
                f"{ctypes.get_last_error()}). Another program may be using it."
            )
            self._ready.set()
            return

        self._ready.set()
        message = wintypes.MSG()
        try:
            while not self._stop_requested.is_set():
                if user32.PeekMessageW(ctypes.byref(message), None, 0, 0, _PM_REMOVE):
                    if message.message == _WM_HOTKEY:
                        self._pressed.set()
                else:
                    self._stop_requested.wait(LISTENING_HOTKEY_POLL_SECONDS)
        finally:
            user32.UnregisterHotKey(None, _HOTKEY_ID)
