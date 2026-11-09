"""
Screen capture helper for the agent's perception-action loop.

Takes screenshots of the desktop and saves them as PNG files, so the
Eyes and the verification step can work from a file path.
"""

from pathlib import Path

import pyautogui

from agent.settings import LOOP_SCREENSHOT_DIR


class ScreenCaptureError(Exception):
    """Raised when the screen cannot be captured or saved."""


def capture_screenshot(label: str) -> str:
    """
    Captures the screen and saves it as a PNG file.

    The file is written to the screenshots directory (created if needed) and named
    after the label. Using the same label again overwrites the previous file.

    Args:
        label: Name for the file, without extension (e.g. "step_00_before").

    Returns:
        The path of the saved screenshot.

    Raises:
        ScreenCaptureError: If the screenshot cannot be taken or saved.
    """
    directory = Path(LOOP_SCREENSHOT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{label}.png"

    try:
        pyautogui.screenshot(str(path))
    except OSError as error:
        raise ScreenCaptureError(f"Screenshot failed: {error}") from error

    return str(path)
