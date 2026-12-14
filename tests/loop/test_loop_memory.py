"""Tests for the long-term memory update at the end of a run."""

import logging
from unittest.mock import patch

from agent.brain.remembering import RememberingError
from agent.hands.actions_schemas import ActionResult
from agent.loop.loop_graph import remember_run
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import StepType


def _done_state(status: LoopStatus = LoopStatus.DONE) -> LoopState:
    """Builds a finished state with trusted and untrusted history records."""
    return LoopState(
        task="open folder",
        status=status,
        history=[
            ActionResult(
                step_type=StepType.OPEN_FILE_EXPLORER, summary="Opened File Explorer."
            ),
            ActionResult(step_type=StepType.READ_SCREEN, summary="Read the screen: x"),
            ActionResult(step_type=StepType.SPEAK, summary="Said: web text"),
        ],
    )


@patch("agent.loop.loop_graph.update_facts")
def test_remember_run_ignores_runs_that_did_not_finish(mock_update):
    """A failed run has nothing reliable to teach and would waste a request."""
    remember_run(_done_state(LoopStatus.FAILED))

    mock_update.assert_not_called()


@patch("agent.loop.loop_graph.save_facts")
@patch("agent.loop.loop_graph.update_facts", return_value=[])
@patch("agent.loop.loop_graph.load_facts", return_value=[])
def test_remember_run_sends_only_trusted_actions(mock_load, mock_update, mock_save):
    """Text read from web pages must never reach the memory extractor."""
    remember_run(_done_state())

    assert mock_update.call_args.args == ("open folder", ["Opened File Explorer."], [])


@patch("agent.loop.loop_graph.save_facts")
@patch("agent.loop.loop_graph.update_facts", return_value=["New fact"])
@patch("agent.loop.loop_graph.load_facts", return_value=["Old fact"])
def test_remember_run_saves_and_logs_changes(mock_load, mock_update, mock_save, caplog):
    """The user must see what the agent learned and what it dropped."""
    caplog.set_level(logging.INFO, logger="agent.loop.loop_graph")

    remember_run(_done_state())

    mock_save.assert_called_once_with(["New fact"])
    assert "remembered: New fact" in caplog.text
    assert "forgot: Old fact" in caplog.text


@patch("agent.loop.loop_graph.save_facts")
@patch("agent.loop.loop_graph.update_facts", return_value=["Same fact"])
@patch("agent.loop.loop_graph.load_facts", return_value=["Same fact"])
def test_remember_run_does_not_save_when_nothing_changed(
    mock_load, mock_update, mock_save
):
    """Avoids rewriting the file on every run."""
    remember_run(_done_state())

    mock_save.assert_not_called()


@patch("agent.loop.loop_graph.save_facts")
@patch("agent.loop.loop_graph.update_facts", side_effect=RememberingError("boom"))
@patch("agent.loop.loop_graph.load_facts", return_value=[])
def test_remember_run_never_raises_on_memory_failure(mock_load, mock_update, mock_save):
    """The task already succeeded, so a memory failure must not break the run."""
    remember_run(_done_state())

    mock_save.assert_not_called()
