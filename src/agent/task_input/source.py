"""The common interface of the ways a task can reach the agent."""

from typing import Protocol


class TaskSource(Protocol):
    """A way of receiving tasks that can be checked without blocking."""

    def poll(self) -> str | None:
        """
        Checks whether a task has arrived.

        Returns:
            The task, or None if there is none yet.
        """
        ...

    def clear(self) -> None:
        """Discards any input received before now."""
        ...
