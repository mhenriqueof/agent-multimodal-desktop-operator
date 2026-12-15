"""
Persistent long-term memory of the agent.

Stores short plain-sentence facts about the user's computer (folders,
programs, sites, preferences) in a versioned JSON file. Loading is
tolerant, so a missing or damaged file never stops a run, and saving
is atomic, so a crash cannot destroy the stored facts.
"""

import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from agent.settings import (
    MEMORY_FILE_PATH,
    MEMORY_FORMAT_VERSION,
    MEMORY_MAX_FACT_CHARS,
    MEMORY_MAX_FACTS,
)

logger = logging.getLogger(__name__)


class MemoryStoreError(Exception):
    """Raised when the facts cannot be written to disk."""


def clean_facts(facts: Sequence[object]) -> list[str]:
    """
    Normalizes a list of facts so it is safe to store and to prompt with.

    Whitespace is collapsed. Items that are not text, are empty, or are
    longer than MEMORY_MAX_FACT_CHARS are dropped, as are duplicates.
    If more than MEMORY_MAX_FACTS remain, only the most recent ones
    (the end of the list) are kept.

    Args:
        facts: The candidate facts, in order from oldest to newest.

    Returns:
        The cleaned facts, in the same order.
    """
    cleaned: list[str] = []
    for fact in facts:
        if not isinstance(fact, str):
            continue
        sentence = " ".join(fact.split())
        if not sentence or len(sentence) > MEMORY_MAX_FACT_CHARS:
            continue
        if sentence not in cleaned:
            cleaned.append(sentence)
    return cleaned[-MEMORY_MAX_FACTS:]


def load_facts(path: str | Path = MEMORY_FILE_PATH) -> list[str]:
    """
    Loads the stored facts.

    Never raises: a missing, unreadable, damaged or unknown-version
    file is logged and treated as an empty memory.

    Args:
        path: Location of the memory file.

    Returns:
        The stored facts, or an empty list.
    """
    file = Path(path)
    if not file.exists():
        return []

    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning("Memory file could not be read, starting empty: %s", error)
        return []

    if (
        not isinstance(data, dict)
        or data.get("version") != MEMORY_FORMAT_VERSION
        or not isinstance(data.get("facts"), list)
    ):
        logger.warning("Memory file has an unknown format, starting empty.")
        return []
    return clean_facts(data["facts"])


def save_facts(facts: list[str], path: str | Path = MEMORY_FILE_PATH) -> list[str]:
    """
    Saves the facts atomically.

    The facts are cleaned first, written to a temporary file next to
    the target, and then moved over it, so the target is either the
    old content or the new one, never half-written.

    Args:
        facts: The facts to store.
        path: Location of the memory file.

    Returns:
        The facts as they were actually stored, after cleaning.

    Raises:
        MemoryStoreError: If the file cannot be written.
    """
    file = Path(path)
    stored = clean_facts(facts)
    payload = {"version": MEMORY_FORMAT_VERSION, "facts": stored}
    temporary = file.with_name(file.name + ".tmp")

    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, file)
    except OSError as error:
        raise MemoryStoreError(f"Could not save the memory: {error}") from error
    return stored


def forget_fact(number: int, path: str | Path = MEMORY_FILE_PATH) -> str:
    """
    Removes one stored fact, chosen by its position in the list.

    Args:
        number: The position of the fact, starting at 1, as shown by
            the list command.
        path: Location of the memory file.

    Returns:
        The fact that was removed.

    Raises:
        IndexError: If there is no fact with that number.
        MemoryStoreError: If the file cannot be written.
    """
    facts = load_facts(path)
    if not 1 <= number <= len(facts):
        raise IndexError(f"There is no fact number {number}.")

    removed = facts.pop(number - 1)
    save_facts(facts, path)
    return removed
