"""Tasks spoken by the user after pressing the hotkey."""

import logging
from collections.abc import Callable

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

    def poll(self) -> str | None:
        """
        Records a task if the user asked to speak.

        It returns right away unless the hotkey was pressed.

        Returns:
            The spoken task, or None if there is none or it failed.

        Raises:
            HotkeyError: If the hotkey cannot be registered.
        """
        if not self._was_requested():
            return None
        try:
            task = self._record().strip()
        except (RecordingError, TranscriptionError) as error:
            logger.warning("Voice input failed: %s", error)
            return None
        return task or None
