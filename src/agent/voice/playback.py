"""
Playback of audio files on Windows.

Uses the MCI interface that ships with Windows (winmm.dll) through
ctypes, so no audio library is needed. Playback blocks until the audio
ends. Running it in the background is the caller's choice.
"""

import ctypes
import itertools
from pathlib import Path

_alias_numbers = itertools.count(1)


class PlaybackError(Exception):
    """Raised when an audio file cannot be played."""


def _send(command: str) -> None:
    """
    Sends one command to MCI.

    Args:
        command: The MCI command string.

    Raises:
        PlaybackError: If MCI reports an error for the command.
    """
    winmm = ctypes.windll.winmm  # type: ignore
    code = winmm.mciSendStringW(command, None, 0, None)
    if code:
        buffer = ctypes.create_unicode_buffer(256)
        winmm.mciGetErrorStringW(code, buffer, len(buffer))
        raise PlaybackError(f"MCI error {code}: {buffer.value}")


def play_audio(path: str | Path) -> None:
    """
    Plays an audio file and returns when it ends.

    Each call uses its own MCI alias, so audios played from different
    threads do not collide.

    Args:
        path: Location of the audio file (MP3 works).

    Raises:
        PlaybackError: If the file does not exist or MCI cannot play it.
    """
    absolute = Path(path).resolve()
    if not absolute.is_file():
        raise PlaybackError(f"Audio file not found: {absolute}")

    alias = f"audio{next(_alias_numbers)}"
    _send(f'open "{absolute}" type mpegvideo alias {alias}')
    try:
        _send(f"play {alias} wait")
    finally:
        _send(f"close {alias}")
