"""
Conversion of recorded speech into text.

Sends a WAV recording to a Groq-hosted Whisper model. Whisper detects
the language by itself, so Portuguese and English need no special care.
"""

import os

from dotenv import load_dotenv
from groq import APIError, Groq

from agent.settings import (
    LISTENING_TRANSCRIPTION_MODEL,
    LISTENING_TRANSCRIPTION_TIMEOUT_SECONDS,
)

load_dotenv()

_AUDIO_FILE_NAME = "speech.wav"


class TranscriptionError(Exception):
    """Raised when the speech cannot be converted into text."""


def _get_client() -> Groq:
    """
    Creates the Groq client used for transcription.

    Automatic retries are disabled so that failures surface at once;
    retry policy belongs to the caller, not the client.

    Returns:
        A Groq client.

    Raises:
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

    return Groq(
        api_key=api_key,
        timeout=LISTENING_TRANSCRIPTION_TIMEOUT_SECONDS,
        max_retries=0,
    )


def transcribe_wav(wav: bytes) -> str:
    """
    Converts a WAV recording into text.

    Args:
        wav: The bytes of a WAV file. Empty audio makes no request.

    Returns:
        The recognized text, without surrounding whitespace. Empty if
        the audio was empty or nothing was recognized.

    Raises:
        TranscriptionError: If the request fails.
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    if not wav:
        return ""

    try:
        result = _get_client().audio.transcriptions.create(
            file=(_AUDIO_FILE_NAME, wav),
            model=LISTENING_TRANSCRIPTION_MODEL,
            temperature=0,
        )
    except APIError as error:
        raise TranscriptionError(f"Transcription request failed: {error}") from error

    return result.text.strip()
