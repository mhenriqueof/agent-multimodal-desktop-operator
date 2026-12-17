"""
Conversion of text into a speech audio file.

Uses Microsoft Edge's online text-to-speech service through edge-tts,
so it needs an internet connection.
"""

import asyncio
from pathlib import Path

import aiohttp
import edge_tts
from edge_tts.exceptions import EdgeTTSException

from agent.settings import SPEECH_SYNTHESIS_TIMEOUT_SECONDS


class SynthesisError(Exception):
    """Raised when the speech audio cannot be generated."""


async def _save(text: str, voice: str, path: Path) -> None:
    """
    Generates the speech and saves it, giving up after the timeout.

    Args:
        text: The text to speak.
        voice: The short name of the voice (e.g. "en-US-AriaNeural").
        path: Where to save the audio file.
    """
    communicate = edge_tts.Communicate(text, voice)
    await asyncio.wait_for(
        communicate.save(str(path)), timeout=SPEECH_SYNTHESIS_TIMEOUT_SECONDS
    )


def synthesize_to_file(text: str, voice: str, path: Path) -> None:
    """
    Converts text into speech and saves it as an audio file.

    Args:
        text: The text to speak.
        voice: The short name of the voice (e.g. "en-US-AriaNeural").
        path: Where to save the audio file.

    Raises:
        SynthesisError: If the service is unreachable, rejects the
            request, takes too long, or the file cannot be written.
    """
    try:
        asyncio.run(_save(text, voice, path))
    except (EdgeTTSException, aiohttp.ClientError, TimeoutError, OSError) as error:
        raise SynthesisError(f"Speech synthesis failed: {error}") from error
