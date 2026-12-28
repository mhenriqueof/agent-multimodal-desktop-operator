"""
Entry point of the agent: runs tasks, typed or spoken, until told to quit.

Usage:
    python -m agent
"""

import logging
import time
from collections.abc import Sequence

from langgraph.errors import GraphRecursionError

from agent.logging_setup import setup_logging
from agent.loop.loop_graph import run_loop
from agent.loop.loop_schemas import LoopStatus
from agent.screen import ScreenCaptureError
from agent.settings import (
    TASK_INPUT_EXIT_COMMANDS,
    TASK_INPUT_FAREWELLS,
    TASK_INPUT_PROMPT,
)
from agent.task_input.keyboard import KeyboardTaskSource
from agent.task_input.source import TaskSource
from agent.task_input.voice import VoiceTaskSource
from agent.task_input.waiting import wait_for_task
from agent.text_utils import extract_words
from agent.voice.language import Language, detect_language
from agent.voice.speech import say

logger = logging.getLogger(__name__)


def get_task(sources: Sequence[TaskSource]) -> str:
    """
    Waits for a task from any of the sources.

    Args:
        sources: Where tasks can come from.

    Returns:
        The task, without surrounding whitespace.

    Raises:
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    for source in sources:
        source.clear()
    print(TASK_INPUT_PROMPT, flush=True)
    task = wait_for_task(sources)
    logger.info("Task: %s", task)
    return task


def is_exit_command(task: str) -> bool:
    """
    Checks whether the user asked to quit.

    Only a command on its own counts, so a task that merely contains
    one (such as "quit Spotify") still runs.

    Args:
        task: What the user typed or said.

    Returns:
        True if the whole task is an exit command.
    """
    return " ".join(extract_words(task)) in TASK_INPUT_EXIT_COMMANDS


def run_task(task: str) -> None:
    """
    Runs one task and reports how it went.

    Args:
        task: The task to run.
    """
    started = time.monotonic()
    try:
        state = run_loop(task)
    except (ScreenCaptureError, GraphRecursionError) as error:
        logger.error("The task failed: %s", error)
        return

    logger.info(
        "Run finished: status=%s iterations=%d seconds=%.0f",
        state.status.value,
        state.iteration,
        time.monotonic() - started,
    )

    if state.status == LoopStatus.STOPPED:
        logger.info("Task stopped.")
        return

    if state.status != LoopStatus.DONE:
        logger.error("The task failed: %s", state.error)
        return
    logger.info("Maya: %s", state.answer)


def main() -> int:
    """
    Sets up logging and runs tasks until the user quits.

    Returns:
        The exit code, 0 when the user quits.
    """
    setup_logging()
    sources = [KeyboardTaskSource(), VoiceTaskSource()]
    language = Language.ENGLISH
    try:
        while not is_exit_command(task := get_task(sources)):
            run_task(task)
        language = detect_language(task)
    except KeyboardInterrupt:
        pass
    farewell = TASK_INPUT_FAREWELLS[language.value]
    logger.info("Maya: %s", farewell)
    say(farewell, language)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
