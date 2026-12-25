"""Tests for the spoken task source."""

from unittest.mock import Mock

from agent.task_input.voice import VoiceTaskSource
from agent.voice.transcription import TranscriptionError


def test_poll_does_not_record_without_a_request():
    """The microphone must stay closed until the user asks."""
    record = Mock()

    assert VoiceTaskSource(lambda: False, record).poll() is None
    record.assert_not_called()


def test_poll_survives_a_failed_transcription():
    """A network error must not stop the agent from taking tasks."""
    record = Mock(side_effect=TranscriptionError("offline"))

    assert VoiceTaskSource(lambda: True, record).poll() is None


def test_clear_discards_a_pending_request():
    """A press made during a run must not start a recording later."""
    record = Mock()
    source = VoiceTaskSource(Mock(side_effect=[True, False]), record)

    source.clear()

    assert source.poll() is None
    record.assert_not_called()
