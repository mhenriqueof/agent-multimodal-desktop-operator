"""Tests for listening, with the hotkey, microphone and Whisper mocked."""

from unittest.mock import patch

import pytest

from agent.voice.listening import record_task, start_requested, wait_for_confirmation


@pytest.fixture(autouse=True)
def hotkey():
    """Replaces the hotkey, so no test registers a real one."""
    with patch("agent.voice.listening._hotkey") as fake:
        fake.wait_for_press.return_value = True
        yield fake


@pytest.fixture(autouse=True)
def record():
    """Replaces the recording, so no test opens the microphone."""
    with patch("agent.voice.listening.record_until", return_value=b"\x01\x00") as fake:
        yield fake


@pytest.fixture(autouse=True)
def transcribe():
    """Replaces Whisper, so no test makes a real request."""
    with patch(
        "agent.voice.listening.transcribe_wav", return_value="open the resume folder"
    ) as fake:
        yield fake


def test_start_requested_starts_the_listener_and_uses_the_press(hotkey):
    """Without starting it, the hotkey would never be registered."""
    hotkey.consume_press.return_value = True

    assert start_requested() is True
    hotkey.start.assert_called_once_with()


def test_record_task_records_until_the_next_press(hotkey, record, transcribe):
    """The same hotkey stops the recording, and Whisper needs a WAV file."""
    assert record_task() == "open the resume folder"
    record.assert_called_once_with(hotkey.wait_for_press)
    assert transcribe.call_args.args[0].startswith(b"RIFF")


def test_record_task_makes_no_request_for_an_empty_recording(record, transcribe):
    """An empty WAV still has a header, so only the raw audio can tell."""
    record.return_value = b""

    assert record_task() == ""
    transcribe.assert_not_called()


def test_wait_for_confirmation_returns_true_on_a_press(hotkey):
    """One press of the hotkey is the user's "done"."""
    assert wait_for_confirmation() is True


def test_wait_for_confirmation_returns_false_on_timeout(hotkey):
    """A user who never answers must not block the run forever."""
    hotkey.wait_for_press.return_value = False

    assert wait_for_confirmation(timeout_seconds=5.0) is False
    hotkey.wait_for_press.assert_called_once_with(5.0)


def test_wait_for_confirmation_starts_the_hotkey_listener(hotkey):
    """Without starting it, the press would never be heard."""
    wait_for_confirmation()

    hotkey.start.assert_called_once_with()


def test_wait_for_confirmation_does_not_open_the_microphone(record, transcribe):
    """A "done" is a key press: no recording and no request."""
    wait_for_confirmation()

    record.assert_not_called()
    transcribe.assert_not_called()
