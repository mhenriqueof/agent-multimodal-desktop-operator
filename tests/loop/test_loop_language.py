"""
Tests for the language of the run.

The agent must speak in the language of the task. The language is
detected once in run_loop and then travels in the state, so these tests
check both ends: where it is detected and where it is used.
"""

from unittest.mock import patch

from agent.loop.loop_graph import finish_step, run_loop
from agent.loop.loop_schemas import LoopState
from agent.planning_schemas import DecisionType, NextAction
from agent.voice.language import Language


@patch("agent.loop.loop_graph.remember_run")
@patch("agent.loop.loop_graph.clear_screenshots")
@patch("agent.loop.loop_graph.build_graph")
def test_run_loop_detects_the_language_of_the_task(
    mock_build_graph, mock_clear, mock_remember
):
    """A Portuguese task must start a run that speaks Portuguese."""
    mock_build_graph.return_value.invoke.side_effect = lambda state, config: (
        state.model_dump()
    )

    final_state = run_loop("Abra a pasta currículo")

    assert final_state.language == Language.PORTUGUESE


@patch("agent.loop.loop_graph.say")
@patch("agent.loop.loop_graph.compose_answer_text", return_value="Pronto.")
def test_finish_step_speaks_in_the_language_of_the_run(mock_compose, mock_say):
    """The final answer must be read by the voice of the task's language."""
    state = LoopState(
        task="Abra a pasta currículo",
        language=Language.PORTUGUESE,
        next_action=NextAction(
            decision=DecisionType.FINISH, description="Pronto", reasoning="done"
        ),
    )

    finish_step(state)

    mock_say.assert_called_once_with("Pronto.", Language.PORTUGUESE)
