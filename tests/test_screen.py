"""Tests for the screen capture helper."""

from pathlib import Path
from unittest.mock import patch

import pytest

from agent.screen import ScreenCaptureError, capture_screenshot, clear_screenshots


def test_capture_screenshot_saves_png_named_after_label(tmp_path, monkeypatch):
    """The screenshot should be saved as <label>.png inside the
    screenshots directory, and that path returned for the next step."""
    monkeypatch.setattr("agent.screen.LOOP_SCREENSHOT_DIR", str(tmp_path))

    with patch("agent.screen.pyautogui.screenshot") as mock_screenshot:
        path = capture_screenshot("step_00_before")

    expected = str(tmp_path / "step_00_before.png")
    assert path == expected
    mock_screenshot.assert_called_once_with(expected)


def test_capture_screenshot_creates_missing_directory(tmp_path, monkeypatch):
    """The first run has no screenshots folder yet, so the helper must
    create it instead of failing."""
    target = tmp_path / "nested" / "screenshots"
    monkeypatch.setattr("agent.screen.LOOP_SCREENSHOT_DIR", str(target))

    with patch("agent.screen.pyautogui.screenshot"):
        capture_screenshot("first")

    assert target.is_dir()


def test_capture_screenshot_wraps_os_errors(tmp_path, monkeypatch):
    """A system failure while capturing must surface as our own error,
    so the loop can handle it without knowing PyAutoGUI internals."""
    monkeypatch.setattr("agent.screen.LOOP_SCREENSHOT_DIR", str(tmp_path))

    with (
        patch("agent.screen.pyautogui.screenshot", side_effect=OSError("no display")),
        pytest.raises(ScreenCaptureError, match="no display"),
    ):
        capture_screenshot("broken")


def test_clear_screenshots_deletes_only_pngs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Old screenshots must go, but unrelated files in the folder must stay."""
    monkeypatch.setattr("agent.screen.LOOP_SCREENSHOT_DIR", str(tmp_path))
    (tmp_path / "iter_01_before.png").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("keep me")

    clear_screenshots()

    assert not (tmp_path / "iter_01_before.png").exists()
    assert (tmp_path / "notes.txt").exists()


def test_clear_screenshots_ignores_missing_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first run, before the folder exists, must not crash."""
    monkeypatch.setattr("agent.screen.LOOP_SCREENSHOT_DIR", str(tmp_path / "nope"))

    clear_screenshots()
    