"""
Entry point of the agent: takes one task, typed or spoken, and runs it.

Usage:
    python -m agent
"""

import logging

from agent.logging_setup import setup_logging
from agent.loop.loop_graph import run_loop
from agent.loop.loop_schemas import LoopStatus
from agent.settings import TASK_INPUT_PROMPT
from agent.task_input.keyboard import KeyboardTaskSource
from agent.task_input.voice import VoiceTaskSource
from agent.task_input.waiting import wait_for_task

logger = logging.getLogger(__name__)


def get_task() -> str:
    """
    Waits for a task, typed or spoken.

    Returns:
        The task, without surrounding whitespace.

    Raises:
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    print(TASK_INPUT_PROMPT, flush=True)
    task = wait_for_task([KeyboardTaskSource(), VoiceTaskSource()])
    logger.info("Task: %s", task)
    return task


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
