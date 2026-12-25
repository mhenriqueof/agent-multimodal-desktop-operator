"""Waiting for a task from any of the available sources."""

import time
from collections.abc import Callable, Sequence

from agent.settings import TASK_INPUT_POLL_SECONDS
from agent.task_input.source import TaskSource


def wait_for_task(
    sources: Sequence[TaskSource],
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """
    Waits until one of the sources delivers a task.

    Args:
        sources: Where tasks can come from, checked in order.
        sleep: Pauses between checks, to leave the CPU free.

    Returns:
        The first task delivered.
    """
    while True:
        for source in sources:
            if task := source.poll():
                return task
        sleep(TASK_INPUT_POLL_SECONDS)
