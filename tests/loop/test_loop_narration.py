"""
Tests for the narration inside the loop.

The narrator is a mock (see conftest). What matters is that the Brain's
description is narrated only for real actions, that the final answer
waits for the voice, and that the run waits for it before ending.
"""

from unittest.mock import patch

import pytest

from agent.loop.loop_graph import decide_step, finish_step, run_loop
from agent.loop.loop_schemas import LoopState
from agent.planning_schemas import DecisionType, NextAction
from agent.voice.language import Language


def _action(decision: DecisionType, target: str = "") -> NextAction:
    """A decision with a recognizable description."""
    return NextAction(
        decision=decision,
        description="Abrindo a pasta",
        target=target,
        reasoning="because",
    )


@pytest.fixture
def state() -> LoopState:
    """A Portuguese run that already has a screen description."""
    return LoopState(
        task="Abra a pasta",
        language=Language.PORTUGUESE,
        screen_description="a desktop",
    )


@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_narrates_the_description(
    mock_decide, mock_facts, state, silent_narrator
):
    """The user hears what the agent is about to do, in their language."""
    mock_decide.return_value = _action(DecisionType.PRESS_KEY, "enter")

    decide_step(state)

    silent_narrator.narrate.assert_called_once_with(
        "Abrindo a pasta", Language.PORTUGUESE
    )


@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_does_not_narrate_finish(
    mock_decide, mock_facts, state, silent_narrator
):
    """The final answer is spoken anyway, a narration would be noise."""
    mock_decide.return_value = _action(DecisionType.FINISH)

    decide_step(state)

    silent_narrator.narrate.assert_not_called()


@patch("agent.loop.loop_graph.load_facts", return_value=[])
@patch("agent.loop.loop_graph.decide_next_action")
def test_decide_step_does_not_narrate_a_rejected_decision(
    mock_decide, mock_facts, state, silent_narrator
):
    """A decision that is never carried out must not be announced."""
    mock_decide.return_value = _action(
        DecisionType.CLICK, "the address bar of the File Explorer window"
    )

    new_state = decide_step(state)

    assert new_state.next_action is None
    silent_narrator.narrate.assert_not_called()


@patch("agent.loop.loop_graph.compose_answer_text", return_value="Pronto.")
@patch("agent.loop.loop_graph.say")
def test_finish_step_waits_for_the_narration_before_speaking(
    mock_say, mock_compose, state, silent_narrator
):
    """The answer must never overlap the last narrated phrase."""
    order: list[str] = []
    silent_narrator.wait_until_quiet.side_effect = lambda: order.append("wait")
    mock_say.side_effect = lambda *args: order.append("say")
    state = state.model_copy(update={"next_action": _action(DecisionType.FINISH)})

    finish_step(state)

    assert order == ["wait", "say"]


@patch("agent.loop.loop_graph.remember_run")
@patch("agent.loop.loop_graph.clear_screenshots")
@patch("agent.loop.loop_graph.build_graph")
def test_run_loop_waits_for_the_narration_before_returning(
    mock_build_graph, mock_clear, mock_remember, silent_narrator
):
    """A failed run must not cut a phrase in the middle when the program ends."""
    mock_build_graph.return_value.invoke.side_effect = lambda state, config: (
        state.model_dump()
    )

    run_loop("Abra a pasta")

    silent_narrator.wait_until_quiet.assert_called_once_with()
