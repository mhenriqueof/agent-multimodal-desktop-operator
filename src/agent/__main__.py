"""
Entry point of the agent: takes one task, by voice or keyboard, and runs it.

Usage:
    python -m agent
"""

import logging

from agent.logging_setup import setup_logging
from agent.loop.loop_graph import run_loop
from agent.loop.loop_schemas import LoopStatus
from agent.voice.hotkey import HotkeyError
from agent.voice.listening import listen
from agent.voice.recording import RecordingError
from agent.voice.transcription import TranscriptionError

logger = logging.getLogger(__name__)


def get_task() -> str:
    """
    Gets the task by voice, falling back to the keyboard.

    Returns:
        The task, without surrounding whitespace. Empty if the user
        neither said nor typed anything.

    Raises:
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    try:
        task = listen().strip()
    except (HotkeyError, RecordingError, TranscriptionError) as error:
        logger.warning("Voice input failed: %s", error)
        task = ""

    if task:
        logger.info("Heard: %s", task)
        return task
    return input("Type the task: ").strip()


def main() -> int:
    """
    Sets up logging, gets a task and runs the agent on it.

    Returns:
        The exit code: 0 if the task was done, 1 otherwise.
    """
    setup_logging()
    task = get_task()
    if not task:
        logger.info("No task given.")
        return 1

    state = run_loop(task)
    if state.status != LoopStatus.DONE:
        logger.error("The task failed: %s", state.error)
        return 1
    logger.info("Done: %s", state.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
