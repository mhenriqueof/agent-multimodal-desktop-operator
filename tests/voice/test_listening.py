"""Tests for listening, with the hotkey, microphone and Whisper mocked."""

from unittest.mock import call, patch

import pytest

from agent.voice.listening import listen, wait_for_confirmation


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


def test_listen_returns_the_transcribed_text():
    """The caller must get back what the user said, as text."""
    assert listen() == "open the resume folder"


def test_listen_starts_the_hotkey_listener(hotkey):
    """Without starting it, the hotkey would never be registered."""
    listen()

    hotkey.start.assert_called_once_with()


def test_listen_records_until_the_second_press(hotkey, record):
    """The same hotkey that starts the recording must be what stops it."""
    listen()

    record.assert_called_once_with(hotkey.wait_for_press)


def test_listen_waits_forever_for_the_first_press_by_default(hotkey):
    """A task can be started at any time, so there is no limit to the wait."""
    listen()

    assert hotkey.wait_for_press.call_args_list[0] == call(None)


def test_listen_passes_the_timeout_to_the_first_press(hotkey):
    """A request for help must not wait for the user forever."""
    listen(timeout_seconds=5.0)

    assert hotkey.wait_for_press.call_args_list[0] == call(5.0)


def test_listen_gives_up_without_recording_when_the_first_press_times_out(
    hotkey, record, transcribe
):
    """No press means no microphone and no request."""
    hotkey.wait_for_press.return_value = False

    assert listen(timeout_seconds=5.0) == ""
    record.assert_not_called()
    transcribe.assert_not_called()


def test_listen_sends_the_recording_to_whisper_as_wav(transcribe):
    """Whisper needs a WAV file, not raw audio."""
    listen()

    sent = transcribe.call_args.args[0]
    assert sent.startswith(b"RIFF")


def test_listen_makes_no_request_for_an_empty_recording(record, transcribe):
    """An empty WAV still has a header, so only the raw audio can tell."""
    record.return_value = b""

    assert listen() == ""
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
