"""
Waiting for the user to finish something the agent cannot do.

For now the user confirms by pressing Enter in the terminal. This is
the single place to replace with a spoken reply later, without touching
the loop. It uses msvcrt, so it only works on Windows.
"""

import msvcrt
import time

from agent.settings import USER_WAIT_POLL_SECONDS, USER_WAIT_TIMEOUT_SECONDS


def _discard_pending_keys() -> None:
    """
    Throws away the keys typed before the wait started.

    Without this, an Enter pressed earlier would end the wait at once.
    """
    while msvcrt.kbhit():
        msvcrt.getwch()


def wait_for_user(
    prompt: str, timeout_seconds: float = USER_WAIT_TIMEOUT_SECONDS
) -> bool:
    """
    Shows a prompt and waits until the user presses Enter.

    Args:
        prompt: The text that tells the user what to do.
        timeout_seconds: How long to wait before giving up, so a run
            cannot hang forever.

    Returns:
        True if the user pressed Enter, False if the time ran out.
    """
    _discard_pending_keys()
    print(prompt, flush=True)

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not msvcrt.kbhit():
            time.sleep(USER_WAIT_POLL_SECONDS)
        elif msvcrt.getwch() in ("\r", "\n"):
            return True
    return False
