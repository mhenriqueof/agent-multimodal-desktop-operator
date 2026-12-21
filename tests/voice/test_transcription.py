"""Tests for speech transcription, with the Groq client mocked."""

from unittest.mock import MagicMock, patch

import httpx
import pytest
from groq import APIConnectionError

from agent.settings import LISTENING_TRANSCRIPTION_MODEL
from agent.voice.transcription import TranscriptionError, transcribe_wav


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    """Gives every test an API key, so none depends on the real .env."""
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


@pytest.fixture
def client_class():
    """Replaces the Groq client, so no test makes a real request."""
    with patch("agent.voice.transcription.Groq") as fake:
        fake.return_value.audio.transcriptions.create.return_value.text = (
            " Open the resume folder."
        )
        yield fake


def _create(client_class: MagicMock) -> MagicMock:
    """Returns the mocked transcription call, to inspect how it was used."""
    return client_class.return_value.audio.transcriptions.create


def test_transcribe_wav_returns_the_text_without_extra_spaces(client_class):
    """Whisper starts its text with a space, which must not reach the Brain."""
    assert transcribe_wav(b"wav") == "Open the resume folder."


def test_transcribe_wav_sends_the_audio_and_the_model(client_class):
    """The recording must reach the Whisper model we chose, deterministically."""
    transcribe_wav(b"wav")

    _create(client_class).assert_called_once_with(
        file=("speech.wav", b"wav"),
        model=LISTENING_TRANSCRIPTION_MODEL,
        temperature=0,
    )


def test_transcribe_wav_makes_no_request_for_empty_audio(client_class):
    """Empty audio would only waste the daily request limit."""
    assert transcribe_wav(b"") == ""

    client_class.assert_not_called()


def test_transcribe_wav_returns_empty_text_when_nothing_was_recognized(client_class):
    """Silence must give an empty text, which the caller can handle."""
    _create(client_class).return_value.text = "  "

    assert transcribe_wav(b"wav") == ""


def test_transcribe_wav_turns_a_failed_request_into_transcription_error(
    client_class,
):
    """Provider failures must become our own explicit error."""
    request = httpx.Request("POST", "https://api.groq.com")
    _create(client_class).side_effect = APIConnectionError(request=request)

    with pytest.raises(TranscriptionError, match="request failed"):
        transcribe_wav(b"wav")


def test_transcribe_wav_raises_without_an_api_key(client_class, monkeypatch):
    """A missing key must be explained, not shown as a provider error."""
    monkeypatch.delenv("GROQ_API_KEY")

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        transcribe_wav(b"wav")
