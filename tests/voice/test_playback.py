"""
Tests for the audio playback through Windows MCI.

MCI itself is replaced by a mock, so no sound is played. What matters
is the order of the commands and that the audio device is always closed.
"""

from unittest.mock import patch

import pytest

from agent.voice.playback import PlaybackError, play_audio


@pytest.fixture
def audio_file(tmp_path):
    """A fake audio file, because play_audio checks that the file exists."""
    path = tmp_path / "audio.mp3"
    path.write_bytes(b"fake")
    return path


def _commands(mock_send) -> list[str]:
    """The MCI commands sent, in order."""
    return [call.args[0] for call in mock_send.call_args_list]


@patch("agent.voice.playback._send")
def test_play_audio_opens_plays_and_closes(mock_send, audio_file):
    """The audio must be opened, played to the end, then closed."""
    play_audio(audio_file)

    commands = _commands(mock_send)
    alias = commands[0].split()[-1]
    assert str(audio_file) in commands[0]
    assert commands[1:] == [f"play {alias} wait", f"close {alias}"]


@patch("agent.voice.playback._send")
def test_play_audio_closes_the_device_when_playing_fails(mock_send, audio_file):
    """An open device left behind would lock the file and leak a handle."""

    def fail_on_play(command: str) -> None:
        if command.startswith("play "):
            raise PlaybackError("boom")

    mock_send.side_effect = fail_on_play

    with pytest.raises(PlaybackError):
        play_audio(audio_file)

    assert _commands(mock_send)[-1].startswith("close ")


@patch("agent.voice.playback._send")
def test_play_audio_rejects_a_missing_file(mock_send, tmp_path):
    """A missing file must fail clearly, before MCI is touched."""
    with pytest.raises(PlaybackError):
        play_audio(tmp_path / "missing.mp3")

    mock_send.assert_not_called()


@patch("agent.voice.playback._send")
def test_each_playback_uses_its_own_alias(mock_send, audio_file):
    """Narration in the background can overlap, so aliases cannot repeat."""
    play_audio(audio_file)
    play_audio(audio_file)

    opens = [c for c in _commands(mock_send) if c.startswith("open ")]
    assert opens[0].split()[-1] != opens[1].split()[-1]
