"""Tests for the screen change measurement."""

import pytest
from PIL import Image

from agent.screen import screen_change_fraction


def _save_solid(path, size, brightness):
    """Saves a single-color grayscale image and returns its path."""
    Image.new("L", size, brightness).save(path)
    return str(path)


def test_identical_images_have_no_change(tmp_path):
    """Two identical screenshots must read as zero change, which is
    what a screen that ignored our input looks like."""
    before = _save_solid(tmp_path / "a.png", (960, 540), 120)
    after = _save_solid(tmp_path / "b.png", (960, 540), 120)
    assert screen_change_fraction(before, after) == 0.0


def test_completely_different_images_change_fully(tmp_path):
    """Black versus white is the maximum possible change."""
    before = _save_solid(tmp_path / "a.png", (960, 540), 0)
    after = _save_solid(tmp_path / "b.png", (960, 540), 255)
    assert screen_change_fraction(before, after) == 1.0


def test_partial_change_is_proportional(tmp_path):
    """When half of the screen changes, the fraction should be half."""
    before = _save_solid(tmp_path / "a.png", (960, 540), 0)
    half = Image.new("L", (960, 540), 0)
    half.paste(255, (0, 0, 480, 540))
    half.save(tmp_path / "b.png")
    fraction = screen_change_fraction(before, str(tmp_path / "b.png"))
    assert fraction == pytest.approx(0.5)


def test_small_brightness_difference_is_ignored(tmp_path):
    """Tiny per-pixel differences, like rendering noise, must stay
    below the tolerance and not count as change."""
    before = _save_solid(tmp_path / "a.png", (960, 540), 100)
    after = _save_solid(tmp_path / "b.png", (960, 540), 110)
    assert screen_change_fraction(before, after) == 0.0


def test_different_resolutions_can_be_compared(tmp_path):
    """Both images are resized before comparing, so a resolution
    difference alone must not be read as change."""
    before = _save_solid(tmp_path / "a.png", (1920, 1080), 120)
    after = _save_solid(tmp_path / "b.png", (1280, 720), 120)
    assert screen_change_fraction(before, after) == 0.0
