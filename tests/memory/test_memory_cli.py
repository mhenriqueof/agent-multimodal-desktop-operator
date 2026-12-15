"""Tests for the memory command-line control."""

from unittest.mock import patch

import pytest

from agent.memory.memory_store import forget_fact, save_facts
from agent.memory.memory_cli import main


def test_forget_fact_removes_the_chosen_fact(tmp_path):
    """Numbers start at 1 because that is what the list command shows."""
    path = tmp_path / "memory.json"
    save_facts(["First", "Second", "Third"], path)

    removed = forget_fact(2, path)

    assert removed == "Second"
    from agent.memory.memory_store import load_facts

    assert load_facts(path) == ["First", "Third"]


@pytest.mark.parametrize("number", [0, 3, -1])
def test_forget_fact_rejects_numbers_out_of_range(tmp_path, number):
    """A wrong number must never delete the wrong fact."""
    path = tmp_path / "memory.json"
    save_facts(["First", "Second"], path)

    with pytest.raises(IndexError):
        forget_fact(number, path)


@patch(
    "agent.memory.memory_cli.load_facts", return_value=["Steam is in the Start menu"]
)
def test_list_command_prints_numbered_facts(mock_load, capsys):
    """The user needs the numbers to be able to forget a fact."""
    assert main(["list"]) == 0

    assert "1. Steam is in the Start menu" in capsys.readouterr().out


@patch(
    "agent.memory.memory_cli.forget_fact",
    side_effect=IndexError("There is no fact number 9."),
)
def test_forget_command_reports_missing_fact_with_exit_code_1(mock_forget, capsys):
    """A script calling the command must be able to detect the failure."""
    assert main(["forget", "9"]) == 1

    assert "no fact number 9" in capsys.readouterr().out
