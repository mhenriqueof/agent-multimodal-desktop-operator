"""Tests for the persistent fact store."""

import json

from agent.memory.memory_store import clean_facts, load_facts, save_facts
from agent.settings import MEMORY_MAX_FACT_CHARS, MEMORY_MAX_FACTS


def test_load_missing_file_returns_empty(tmp_path):
    """A first run has no file, and that must not be treated as an error."""
    assert load_facts(tmp_path / "memory.json") == []


def test_save_then_load_roundtrip(tmp_path):
    """Facts, including accented text, must come back exactly as saved."""
    path = tmp_path / "memory.json"
    facts = ["The resume folder is in Documents/A1/currículo"]

    save_facts(facts, path)

    assert load_facts(path) == facts


def test_load_damaged_file_returns_empty(tmp_path):
    """A corrupted file must never stop the agent from running."""
    path = tmp_path / "memory.json"
    path.write_text("{not json", encoding="utf-8")

    assert load_facts(path) == []


def test_load_unknown_version_returns_empty(tmp_path):
    """A file from a future format must not be misread as version 1."""
    path = tmp_path / "memory.json"
    path.write_text(json.dumps({"version": 99, "facts": ["x"]}), encoding="utf-8")

    assert load_facts(path) == []


def test_save_writes_versioned_format_without_temp_file(tmp_path):
    """The versioned format allows future migrations, and the atomic
    write must not leave its temporary file behind."""
    path = tmp_path / "memory.json"

    save_facts(["The Steam app is in the Start menu"], path)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data == {"version": 1, "facts": ["The Steam app is in the Start menu"]}
    assert not (tmp_path / "memory.json.tmp").exists()


def test_clean_facts_drops_invalid_items_and_duplicates():
    """Only short, non-empty, unique text may reach the Brain's prompt."""
    facts = ["  A   fact ", "A fact", "", 42, "x" * (MEMORY_MAX_FACT_CHARS + 1)]

    assert clean_facts(facts) == ["A fact"]


def test_clean_facts_keeps_most_recent_when_over_cap():
    """The list is capped so the prompt stays small, and the newest win."""
    facts = [f"Fact {number}" for number in range(MEMORY_MAX_FACTS + 5)]

    cleaned = clean_facts(facts)

    assert len(cleaned) == MEMORY_MAX_FACTS
    assert cleaned[-1] == f"Fact {MEMORY_MAX_FACTS + 4}"
