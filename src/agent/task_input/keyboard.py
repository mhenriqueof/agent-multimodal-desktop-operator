"""Tasks typed in the terminal, read without blocking the caller."""

import queue
import threading
from collections.abc import Callable


class KeyboardTaskSource:
    """
    Receives tasks typed in the terminal.

    A single background thread reads the lines, because a blocked read
    cannot be cancelled. The thread lives as long as the program.
    """

    def __init__(self, read_line: Callable[[], str] = input) -> None:
        """
        Creates the source. Reading starts on the first poll.

        Args:
            read_line: Blocks until a line is typed and returns it.
                Raises EOFError when there is no more input.
        """
        self._read_line = read_line
        self._lines: queue.Queue[str] = queue.Queue()
        self._worker: threading.Thread | None = None

    def poll(self) -> str | None:
        """
        Checks whether a line has been typed.

        Returns:
            The oldest unread line, without surrounding whitespace, or
            None if there is none or it is blank.
        """
        if self._worker is None:
            self._worker = threading.Thread(
                target=self._run, name="keyboard", daemon=True
            )
            self._worker.start()

        try:
            line = self._lines.get_nowait()
        except queue.Empty:
            return None
        return line.strip() or None

    def clear(self) -> None:
        """Discards the lines typed and not yet read."""
        while not self._lines.empty():
            self._lines.get_nowait()

    def _run(self) -> None:
        """Worker loop: queues each typed line until the input ends."""
        while True:
            try:
                self._lines.put(self._read_line())
            except EOFError:
                return
