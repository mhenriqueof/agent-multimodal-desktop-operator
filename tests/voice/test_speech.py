"""
Tests for say(), the agent's spoken output.

Synthesis and playback are replaced by mocks. What matters is that the
right voice is used, the temporary audio is cleaned up, and a failure
never loses the answer: it is printed instead.
"""

from unittest.mock import patch

import pytest

from agent.settings import SPEECH_VOICES
from agent.voice.language import Language
from agent.voice.playback import PlaybackError
from agent.voice.speech import say, speak
from agent.voice.synthesis import SynthesisError


@patch("agent.voice.speech.play_audio")
@patch("agent.voice.speech.synthesize_to_file")
def test_say_uses_the_voice_of_the_language(mock_synthesize, mock_play):
    """A Portuguese answer read by the English voice would sound wrong."""
    say("Olá", Language.PORTUGUESE)

    text, voice, _path = mock_synthesize.call_args.args
    assert (text, voice) == ("Olá", SPEECH_VOICES["pt"])


@patch("agent.voice.speech.play_audio")
@patch("agent.voice.speech.synthesize_to_file")
def test_say_plays_the_synthesized_file_and_removes_it(mock_synthesize, mock_play):
    """The audio that was generated is the one played, and nothing is left."""
    say("Hello")

    path = mock_synthesize.call_args.args[2]
    mock_play.assert_called_once_with(path)
    assert not path.exists()


@patch("agent.voice.speech.play_audio")
@patch("agent.voice.speech.synthesize_to_file")
def test_say_ignores_blank_text(mock_synthesize, mock_play):
    """There is nothing to speak, so no request should be made."""
    say("   ")

    mock_synthesize.assert_not_called()
    mock_play.assert_not_called()


@patch("agent.voice.speech.play_audio")
@patch("agent.voice.speech.synthesize_to_file", side_effect=SynthesisError("offline"))
def test_say_prints_the_text_when_synthesis_fails(mock_synthesize, mock_play, capsys):
    """Without internet, the user must still get the answer."""
    say("Hello")

    assert capsys.readouterr().out.strip() == "Hello"
    mock_play.assert_not_called()


@patch("agent.voice.speech.play_audio", side_effect=PlaybackError("no device"))
@patch("agent.voice.speech.synthesize_to_file")
def test_say_prints_the_text_when_playback_fails(mock_synthesize, mock_play, capsys):
    """Without an audio device, the user must still get the answer."""
    say("Hello")

    assert capsys.readouterr().out.strip() == "Hello"


@patch("agent.voice.speech.play_audio")
@patch("agent.voice.speech.synthesize_to_file", side_effect=SynthesisError("offline"))
def test_speak_reports_the_failure_instead_of_printing(
    mock_synthesize, mock_play, capsys
):
    """The narrator needs the error, and must never print the description."""
    with pytest.raises(SynthesisError):
        speak("Hello")

    assert capsys.readouterr().out == ""
