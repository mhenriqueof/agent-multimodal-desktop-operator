"""
Screen capture helper for the agent's perception-action loop.

Takes screenshots of the desktop and saves them as PNG files, so the
Eyes and the verification step can work from a file path.
"""

from pathlib import Path

import pyautogui
from PIL import Image, ImageChops

from agent.settings import (
    LOOP_SCREENSHOT_DIR,
    SCREEN_COMPARE_PIXEL_TOLERANCE,
    SCREEN_COMPARE_SIZE,
)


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


def _load_comparable(image_path: str) -> Image.Image:
    """
    Loads an image as a small grayscale copy, ready for comparison.

    Shrinking averages neighboring pixels, which smooths out noise
    such as text anti-aliasing, and makes the comparison fast.

    Args:
        image_path: Path to the image file.

    Returns:
        The grayscale image resized to SCREEN_COMPARE_SIZE.
    """
    with Image.open(image_path) as img:
        return img.convert("L").resize(SCREEN_COMPARE_SIZE, Image.Resampling.BOX)


def screen_change_fraction(before_path: str, after_path: str) -> float:
    """
    Measures how much of the screen changed between two screenshots.

    Both images are shrunk and converted to grayscale. A pixel counts
    as changed only if its brightness differs by more than
    SCREEN_COMPARE_PIXEL_TOLERANCE, so tiny noise is ignored.

    Args:
        before_path: Path to the screenshot taken before the action.
        after_path: Path to the screenshot taken after the action.

    Returns:
        The fraction of pixels that changed, from 0.0 (identical) to
        1.0 (everything changed).
    """
    before = _load_comparable(before_path)
    after = _load_comparable(after_path)

    histogram = ImageChops.difference(before, after).histogram()
    changed = sum(histogram[SCREEN_COMPARE_PIXEL_TOLERANCE + 1 :])
    total = SCREEN_COMPARE_SIZE[0] * SCREEN_COMPARE_SIZE[1]
    return changed / total
