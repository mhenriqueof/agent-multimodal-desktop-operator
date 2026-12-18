"""
Tests for the guard against closing a window by mistake.

Alt+F4 closes whatever has focus, so the loop only allows it when the
task itself asks to close something. The Brain is a mock.
"""

from unittest.mock import patch

import pytest

from agent.loop.loop_graph import decide_step
from agent.loop.loop_schemas import LoopState
from agent.planning_schemas import DecisionType, NextAction


def _shortcut(name: str) -> NextAction:
    """A press_shortcut decision with fixed description and reasoning."""
    return NextAction(
        decision=DecisionType.PRESS_SHORTCUT,
        description="Doing it",
        target=name,
        reasoning="because",
    )


def _state(task: str) -> LoopState:
    """A run for the task, with a screen description already made."""
    return LoopState(task=task, screen_description="a page")


@pytest.mark.parametrize(
    "task", ["Open the resume folder", "Pesquise quem dirigiu Inception"]
)
@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_close_window_is_rejected_when_the_task_does_not_ask_for_it(
    mock_decide, mock_facts, task, silent_narrator
):
    """A wrong Alt+F4 could close the browser or the agent's own terminal."""
    mock_decide.return_value = _shortcut("close_window")

    new_state = decide_step(_state(task))

    assert new_state.next_action is None
    assert new_state.error is not None
    assert new_state.error.startswith("decision rejected")
    silent_narrator.narrate.assert_not_called()


@pytest.mark.parametrize(
    "task",
    ["Close the browser", "Feche a janela do Chrome", "Find the movie and QUIT."],
)
@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_close_window_is_allowed_when_the_task_asks_to_close(
    mock_decide, mock_facts, task
):
    """Closing is legitimate when the user asked for it, in either language."""
    action = _shortcut(" Close_Window ")
    mock_decide.return_value = action

    new_state = decide_step(_state(task))

    assert new_state.next_action == action
    assert new_state.error is None


@pytest.mark.parametrize("name", ["close_tab", "back", "new_tab"])
@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_other_shortcuts_are_never_guarded(mock_decide, mock_facts, name):
    """Closing a tab is part of normal runs, so only close_window is blocked."""
    action = _shortcut(name)
    mock_decide.return_value = action

    new_state = decide_step(_state("Open the resume folder"))

    assert new_state.next_action == action


@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_a_word_that_only_contains_close_does_not_count(mock_decide, mock_facts):
    """'Closest' is not a request to close, so whole words must match."""
    mock_decide.return_value = _shortcut("close_window")

    new_state = decide_step(_state("Find the closest store"))

    assert new_state.next_action is None
