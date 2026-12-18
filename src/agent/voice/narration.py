"""
Narration of what the agent is doing, in the background.

The agent acts faster than it can talk, so the narrator keeps only the
newest pending phrase: when the voice finishes one, it jumps to the
latest instead of reading a backlog of outdated steps. A phrase that is
already being spoken is never interrupted.
"""

import logging
import threading
from collections.abc import Callable

from agent.voice.language import Language
from agent.voice.speech import speak

logger = logging.getLogger(__name__)


class Narrator:
    """
    Speaks short phrases on a background thread, one at a time.

    Narration is a nice-to-have, so a failure while speaking is logged
    and never reaches the caller.
    """

    def __init__(self, speak_function: Callable[[str, Language], None]) -> None:
        """
        Creates a narrator. The background thread starts on first use.

        Args:
            speak_function: Says a text in a language and returns when
                it ends. It may raise, and the narrator will log it.
        """
        self._speak = speak_function
        self._condition = threading.Condition()
        self._pending: tuple[str, Language] | None = None
        self._speaking = False
        self._worker: threading.Thread | None = None

    def narrate(self, text: str, language: Language) -> None:
        """
        Queues a phrase and returns right away.

        A phrase still waiting from before is replaced by this one.

        Args:
            text: The phrase to say. Blank text is ignored.
            language: The language of the phrase.
        """
        if not text.strip():
            return

        with self._condition:
            self._pending = (text, language)
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._run, name="narrator", daemon=True
                )
                self._worker.start()
            self._condition.notify_all()

    def wait_until_quiet(self) -> None:
        """
        Drops the waiting phrase and waits for the current one to end.

        Used before the final answer, so it never overlaps a narration.
        """
        with self._condition:
            self._pending = None
            self._condition.wait_for(lambda: not self._speaking)

    def _run(self) -> None:
        """
        Worker loop: takes the newest pending phrase and says it.

        Runs for the whole life of the program, as a daemon thread.
        """
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending is not None)
                text, language = self._pending  # type: ignore
                self._pending = None
                self._speaking = True

            try:
                self._speak(text, language)
            except Exception as error:  # noqa: BLE001 - a thread must not die
                logger.warning("Narration failed: %s", error)
            finally:
                with self._condition:
                    self._speaking = False
                    self._condition.notify_all()


narrator = Narrator(speak)
