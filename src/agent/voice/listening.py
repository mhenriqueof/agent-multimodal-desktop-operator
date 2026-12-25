"""
Input of the user's spoken words and key presses.

Records the voice between two presses of the global hotkey and converts
it into text. The same hotkey also works as a "done" signal.
"""

from agent.settings import (
    LISTENING_CONFIRM_PROMPT,
    LISTENING_RECORDING_PROMPT,
)
from agent.voice.hotkey import HotkeyError, HotkeyListener
from agent.voice.recording import pcm_to_wav, record_until
from agent.voice.transcription import transcribe_wav

_hotkey = HotkeyListener()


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


def stop_requested() -> bool:
    """
    Checks, without waiting, whether the user asked to stop the task.

    Returns:
        True if the hotkey was pressed since the last check. False if it
        was not, or if the hotkey is unavailable.
    """
    try:
        return start_requested()
    except HotkeyError:
        return False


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


def wait_for_confirmation(
    timeout_seconds: float | None = None, prompt: str = LISTENING_CONFIRM_PROMPT
) -> bool:
    """
    Waits for the user to press the hotkey once, as a "done" signal.

    Used when the agent needs help it cannot give itself, such as
    solving a CAPTCHA. No microphone is opened and no request is made.
    A press made before this call (for example, while the agent was
    still speaking) is ignored.

    Args:
        timeout_seconds: How long to wait. None waits forever.
        prompt: What to print while waiting.

    Returns:
        True if the user pressed the hotkey, False if the time ran out.

    Raises:
        HotkeyError: If the hotkey cannot be registered.
    """
    _hotkey.start()
    print(prompt, flush=True)
    return _hotkey.wait_for_press(timeout_seconds)
