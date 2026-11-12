"""Tests for waiting until the screen is stable."""

from unittest.mock import patch

from agent.screen import wait_until_stable


def test_returns_stable_when_screen_does_not_change():
    """If the second screenshot matches the first, the screen is
    already stable and the helper should return right away."""
    with (
        patch("agent.screen.capture_screenshot", side_effect=["a.png", "b.png"]),
        patch("agent.screen.screen_change_fraction", return_value=0.0),
        patch("agent.screen.time"),
    ):
        path, stable = wait_until_stable("step")

    assert path == "b.png"
    assert stable is True


def test_keeps_capturing_until_screen_settles():
    """While the page is still loading, the helper must keep taking
    screenshots and only report stable once the change drops."""
    with (
        patch("agent.screen.capture_screenshot") as mock_capture,
        patch("agent.screen.screen_change_fraction", side_effect=[0.5, 0.3, 0.0]),
        patch("agent.screen.time") as mock_time,
    ):
        mock_time.monotonic.return_value = 0.0
        mock_capture.side_effect = ["a.png", "b.png", "c.png", "d.png"]
        path, stable = wait_until_stable("step")

    assert path == "d.png"
    assert stable is True
    assert mock_capture.call_count == 4


def test_gives_up_after_timeout_without_raising():
    """A page that never settles (constant animation) is not a failed
    action, so the helper returns stable=False instead of raising."""
    with (
        patch("agent.screen.capture_screenshot", side_effect=["a.png", "b.png"]),
        patch("agent.screen.screen_change_fraction", return_value=0.5),
        patch("agent.screen.time") as mock_time,
    ):
        mock_time.monotonic.side_effect = [0.0, 100.0]
        path, stable = wait_until_stable("step")

    assert path == "b.png"
    assert stable is False


def test_screenshot_labels_are_numbered_from_the_base_label():
    """Each capture needs its own file name, built from the base label,
    so we can inspect the sequence when debugging."""
    with (
        patch("agent.screen.capture_screenshot") as mock_capture,
        patch("agent.screen.screen_change_fraction", side_effect=[0.5, 0.0]),
        patch("agent.screen.time") as mock_time,
    ):
        mock_time.monotonic.return_value = 0.0
        mock_capture.side_effect = ["a.png", "b.png", "c.png"]
        wait_until_stable("step_01_after")

    labels = [call.args[0] for call in mock_capture.call_args_list]
    assert labels == ["step_01_after_0", "step_01_after_1", "step_01_after_2"]
