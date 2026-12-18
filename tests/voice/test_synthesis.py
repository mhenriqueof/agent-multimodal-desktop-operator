"""
Tests for the text-to-speech synthesis.

The edge-tts service is replaced by a mock, so no network is used. What
matters is that every failure becomes a SynthesisError the caller can
handle, and that a slow service cannot freeze the agent.
"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from edge_tts.exceptions import EdgeTTSException

from agent.voice.synthesis import SynthesisError, synthesize_to_file


@patch("agent.voice.synthesis.edge_tts.Communicate")
def test_synthesize_saves_the_speech_with_the_given_voice(mock_communicate):
    """The text and the voice must reach the service, and the file path too."""
    mock_communicate.return_value.save = AsyncMock()

    synthesize_to_file("Hello", "en-US-AriaNeural", Path("out.mp3"))

    mock_communicate.assert_called_once_with("Hello", "en-US-AriaNeural")
    mock_communicate.return_value.save.assert_awaited_once_with("out.mp3")


@patch("agent.voice.synthesis.edge_tts.Communicate")
def test_service_errors_become_synthesis_errors(mock_communicate):
    """The caller only handles SynthesisError, not the library's own types."""
    mock_communicate.return_value.save = AsyncMock(side_effect=EdgeTTSException("x"))

    with pytest.raises(SynthesisError):
        synthesize_to_file("Hello", "en-US-AriaNeural", Path("out.mp3"))


@patch("agent.voice.synthesis.SPEECH_SYNTHESIS_TIMEOUT_SECONDS", 0.01)
@patch("agent.voice.synthesis.edge_tts.Communicate")
def test_a_slow_service_times_out(mock_communicate):
    """A hanging connection must not freeze the agent while it talks."""

    async def slow_save(path: str) -> None:
        await asyncio.sleep(1)

    mock_communicate.return_value.save = slow_save

    with pytest.raises(SynthesisError):
        synthesize_to_file("Hello", "en-US-AriaNeural", Path("out.mp3"))
