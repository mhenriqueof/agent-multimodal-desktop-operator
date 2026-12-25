"""Tasks spoken by the user after pressing the hotkey."""

import logging
from collections.abc import Callable

from agent.voice.hotkey import HotkeyError
from agent.voice.listening import record_task, start_requested
from agent.voice.recording import RecordingError
from agent.voice.transcription import TranscriptionError

logger = logging.getLogger(__name__)


class VoiceTaskSource:
    """Receives tasks spoken into the microphone."""

    def __init__(
        self,
        was_requested: Callable[[], bool] = start_requested,
        record: Callable[[], str] = record_task,
    ) -> None:
        """
        Creates the source.

        Args:
            was_requested: Says, without blocking, whether the user
                asked to speak.
            record: Records the user and returns the recognized text.
        """
        self._was_requested = was_requested
        self._record = record
        self._available = True

    def poll(self) -> str | None:
        """
        Records a task if the user asked to speak.

        It returns right away unless the hotkey was pressed.

        Returns:
            The spoken task, or None if there is none or it failed.
        """
        if not self._consume_request():
            return None
        try:
            task = self._record().strip()
        except (RecordingError, TranscriptionError) as error:
            logger.warning("Voice input failed: %s", error)
            return None
        return task or None

    def clear(self) -> None:
        """Discards a hotkey press that was not used yet."""
        self._consume_request()

    def _consume_request(self) -> bool:
        """
        Checks for a request to speak, and uses it up.

        Voice input is turned off if the hotkey cannot be registered.

        Returns:
            True if the user asked to speak.
        """
        if not self._available:
            return False
        try:
            return self._was_requested()
        except HotkeyError as error:
            logger.warning("Voice input is off: %s", error)
            self._available = False
            return False
