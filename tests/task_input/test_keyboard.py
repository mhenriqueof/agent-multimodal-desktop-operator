"""Tests for the typed task source."""

import threading
import time

from agent.task_input.keyboard import KeyboardTaskSource


def test_poll_does_not_block_while_nothing_is_typed():
    """A blocking poll would stop the hotkey from being noticed."""
    release = threading.Event()

    def read_line() -> str:
        release.wait()
        raise EOFError

    assert KeyboardTaskSource(read_line).poll() is None
    release.set()


def test_poll_skips_blank_lines_and_strips_the_task():
    """An accidental Enter must not start a run with an empty task."""
    lines = iter(["   ", "  open a folder  "])

    def read_line() -> str:
        try:
            return next(lines)
        except StopIteration:
            raise EOFError from None

    source = KeyboardTaskSource(read_line)
    deadline = time.monotonic() + 2
    task = None
    while task is None and time.monotonic() < deadline:
        task = source.poll()

    assert task == "open a folder"
