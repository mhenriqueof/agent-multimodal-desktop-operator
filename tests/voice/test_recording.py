"""Tests for microphone recording, with sounddevice mocked."""

import io
import logging
import wave
from unittest.mock import MagicMock, patch

import pytest
import sounddevice

from agent.settings import LISTENING_MAX_RECORDING_SECONDS, LISTENING_SAMPLE_RATE
from agent.voice.recording import RecordingError, pcm_to_wav, record_until


@pytest.fixture(autouse=True)
def stream_class():
    """Replaces the microphone stream, so no test opens a real device."""
    with patch("agent.voice.recording.sounddevice.RawInputStream") as fake:
        yield fake


def _waiter(stream_class: MagicMock, *blocks: bytes, status: str = ""):
    """
    Builds a wait_for_stop that makes the fake microphone deliver blocks.

    The callback is read from the stream call at wait time, because
    record_until creates the stream before it waits.
    """

    def wait(_seconds: float) -> bool:
        callback = stream_class.call_args.kwargs["callback"]
        for block in blocks:
            callback(block, len(block) // 2, None, status)
        return True

    return wait


def test_record_until_joins_the_blocks_in_order(stream_class):
    """The recording must be every block the microphone sent, in order."""
    wait = _waiter(stream_class, b"\x01\x00", b"\x02\x00")

    assert record_until(wait) == b"\x01\x00\x02\x00"


def test_record_until_returns_empty_bytes_when_nothing_was_captured(stream_class):
    """An immediate stop must give an empty result, not an error."""
    assert record_until(_waiter(stream_class)) == b""


def test_record_until_gives_the_wait_function_the_maximum_time(stream_class):
    """Without a limit, a forgotten second press would record forever."""
    wait = MagicMock(return_value=True)

    record_until(wait)

    wait.assert_called_once_with(LISTENING_MAX_RECORDING_SECONDS)


def test_record_until_opens_16khz_mono_16bit_audio(stream_class):
    """Whisper reads 16 kHz audio, and the WAV header must match it."""
    record_until(_waiter(stream_class))

    kwargs = stream_class.call_args.kwargs
    assert kwargs["samplerate"] == LISTENING_SAMPLE_RATE
    assert kwargs["channels"] == 1
    assert kwargs["dtype"] == "int16"


def test_record_until_keeps_the_audio_and_logs_a_microphone_warning(
    stream_class, caplog
):
    """A microphone glitch must be visible in the log without losing audio."""
    wait = _waiter(stream_class, b"\x01\x00", status="input overflow")

    with caplog.at_level(logging.WARNING, logger="agent.voice.recording"):
        audio = record_until(wait)

    assert audio == b"\x01\x00"
    assert "input overflow" in caplog.text


def test_record_until_raises_when_the_microphone_cannot_be_opened(stream_class):
    """A missing or busy microphone must become our own explicit error."""
    stream_class.side_effect = sounddevice.PortAudioError("no microphone")

    with pytest.raises(RecordingError, match="no microphone"):
        record_until(MagicMock())


def test_pcm_to_wav_writes_the_format_whisper_expects():
    """The WAV header must describe the audio exactly as it was recorded."""
    with wave.open(io.BytesIO(pcm_to_wav(b"\x01\x00\x02\x00")), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == LISTENING_SAMPLE_RATE


def test_pcm_to_wav_keeps_the_audio_unchanged():
    """Wrapping the audio in WAV must not alter a single sample."""
    pcm = b"\x01\x00\x02\x00\x03\x00"

    with wave.open(io.BytesIO(pcm_to_wav(pcm)), "rb") as wav:
        assert wav.readframes(wav.getnframes()) == pcm


def test_pcm_to_wav_accepts_empty_audio():
    """An empty recording must still produce a valid file."""
    with wave.open(io.BytesIO(pcm_to_wav(b"")), "rb") as wav:
        assert wav.getnframes() == 0
