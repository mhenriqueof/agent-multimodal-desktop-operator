"""
Recording of the user's voice from the microphone.

Captures raw 16-bit mono audio until a stop signal arrives or a maximum
time passes, and wraps it as WAV so a speech-to-text service can read it.
"""

import io
import logging
import wave
from collections.abc import Callable

import sounddevice

from agent.settings import LISTENING_MAX_RECORDING_SECONDS, LISTENING_SAMPLE_RATE

_CHANNELS = 1
_SAMPLE_WIDTH_BYTES = 2

logger = logging.getLogger(__name__)


class RecordingError(Exception):
    """Raised when the microphone cannot be recorded."""


def record_until(wait_for_stop: Callable[[float], bool]) -> bytes:
    """
    Records from the default microphone until told to stop.

    Args:
        wait_for_stop: Blocks until the recording should end. It gets
            the maximum number of seconds to wait, and returns when
            that time ends or earlier, if the user asked to stop.

    Returns:
        The raw audio: 16-bit mono PCM at LISTENING_SAMPLE_RATE. Empty
        if nothing was captured.

    Raises:
        RecordingError: If the microphone cannot be opened or read.
    """
    chunks: list[bytes] = []

    def collect(indata, _frames, _time_info, status) -> None:
        """Stores each block of audio the microphone delivers."""
        if status:
            logger.warning("Microphone status: %s", status)
        chunks.append(bytes(indata))

    try:
        with sounddevice.RawInputStream(
            samplerate=LISTENING_SAMPLE_RATE,
            channels=_CHANNELS,
            dtype="int16",
            callback=collect,
        ):
            wait_for_stop(LISTENING_MAX_RECORDING_SECONDS)
    except sounddevice.PortAudioError as error:
        raise RecordingError(f"Microphone recording failed: {error}") from error

    return b"".join(chunks)


def pcm_to_wav(pcm: bytes) -> bytes:
    """
    Wraps raw audio in a WAV container.

    Args:
        pcm: Raw 16-bit mono audio at LISTENING_SAMPLE_RATE.

    Returns:
        The same audio as the bytes of a WAV file.
    """
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(_CHANNELS)
        wav.setsampwidth(_SAMPLE_WIDTH_BYTES)
        wav.setframerate(LISTENING_SAMPLE_RATE)
        wav.writeframes(pcm)
    return buffer.getvalue()
