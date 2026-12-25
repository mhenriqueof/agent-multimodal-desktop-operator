"""
Input of the user's spoken words.

Waits for the global hotkey, records the voice until the hotkey is
pressed again, and converts it into text. listen() is the single place
to swap in another way of starting to listen, such as a wake word.
"""

from agent.settings import (
    LISTENING_CONFIRM_PROMPT,
    LISTENING_RECORDING_PROMPT,
    LISTENING_START_PROMPT,
)
from agent.voice.hotkey import HotkeyListener
from agent.voice.recording import pcm_to_wav, record_until
from agent.voice.transcription import transcribe_wav

_hotkey = HotkeyListener()


def listen(timeout_seconds: float | None = None) -> str:
    """
    Waits for the user to speak, and returns what they said as text.

    The user presses the hotkey to start, speaks, and presses it again
    to stop. The microphone is only open between the two presses.

    Args:
        timeout_seconds: How long to wait for the first press. None
            waits forever.

    Returns:
        The recognized text. Empty if the first press did not come in
        time, or nothing was recorded or recognized.

    Raises:
        HotkeyError: If the hotkey cannot be registered.
        RecordingError: If the microphone cannot be recorded.
        TranscriptionError: If the speech cannot be converted into text.
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    _hotkey.start()
    print(LISTENING_START_PROMPT, flush=True)
    if not _hotkey.wait_for_press(timeout_seconds):
        return ""
    return record_task()


def start_requested() -> bool:
    """
    Checks, without waiting, whether the user asked to speak.

    Returns:
        True if the hotkey was pressed since the last check.

    Raises:
        HotkeyError: If the hotkey cannot be registered.
    """
    _hotkey.start()
    return _hotkey.consume_press()


def record_task() -> str:
    """
    Records until the hotkey is pressed again, and transcribes it.

    Returns:
        The recognized text, or empty if nothing was captured.

    Raises:
        RecordingError: If the microphone cannot be recorded.
        TranscriptionError: If the speech cannot be converted into text.
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    print(LISTENING_RECORDING_PROMPT, flush=True)
    pcm = record_until(_hotkey.wait_for_press)
    if not pcm:
        return ""
    return transcribe_wav(pcm_to_wav(pcm))


def wait_for_confirmation(timeout_seconds: float | None = None) -> bool:
    """
    Waits for the user to press the hotkey once, as a "done" signal.

    Used when the agent needs help it cannot give itself, such as
    solving a CAPTCHA. No microphone is opened and no request is made.
    A press made before this call (for example, while the agent was
    still speaking) is ignored.

    Args:
        timeout_seconds: How long to wait. None waits forever.

    Returns:
        True if the user pressed the hotkey, False if the time ran out.

    Raises:
        HotkeyError: If the hotkey cannot be registered.
    """
    _hotkey.start()
    print(LISTENING_CONFIRM_PROMPT, flush=True)
    return _hotkey.wait_for_press(timeout_seconds)
