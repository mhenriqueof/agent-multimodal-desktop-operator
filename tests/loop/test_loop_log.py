"""Tests for the perception-action loop's per-iteration logging."""

import logging

import pytest

from agent.loop.loop_graph import _format_iteration_log, record_progress
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import DecisionType, NextAction
from agent.settings import LOOP_LOG_DESCRIPTION_CHARS


def _action() -> NextAction:
    return NextAction(
        decision=DecisionType.CLICK,
        description="Click the search box",
        target="the search box",
        reasoning="The box is visible.",
    )


def test_log_shows_decision_reasoning_and_ok() -> None:
    """A good iteration must show what was decided, why, and that it worked."""
    state = LoopState(
        task="t", iteration=3, screen_description="A page.", next_action=_action()
    )

    text = _format_iteration_log(state)

    assert '[iter 03] click -> "the search box"' in text
    assert "why:    The box is visible." in text
    assert "result: ok" in text


def test_log_shortens_long_screen_description() -> None:
    """A long description must be cut, or it buries the decision in the log."""
    state = LoopState(
        task="t",
        screen_description="x" * (LOOP_LOG_DESCRIPTION_CHARS + 50),
        next_action=_action(),
    )

    text = _format_iteration_log(state)

    assert "x" * LOOP_LOG_DESCRIPTION_CHARS + "..." in text
    assert "x" * (LOOP_LOG_DESCRIPTION_CHARS + 1) not in text


def test_log_without_decision_says_so_and_shows_error() -> None:
    """A failed description or Brain call must still leave a readable line."""
    state = LoopState(task="t", error="describe failed: timeout")

    text = _format_iteration_log(state)

    assert "no decision" in text
    assert "describe failed: timeout" in text


def test_log_failure_shows_attempt_number() -> None:
    """The log must show which retry this is, to spot loops that stall."""
    state = LoopState(
        task="t", retries=1, error="click failed: x", next_action=_action()
    )

    text = _format_iteration_log(state)

    assert "FAILED (retry 2/2): click failed: x" in text


def test_record_progress_logs_the_iteration(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Every iteration must reach the log, or a run cannot be understood later."""
    state = LoopState(task="t", iteration=2, next_action=_action())

    with caplog.at_level(logging.INFO, logger="agent.loop.loop_graph"):
        record_progress(state)

    assert '[iter 02] click -> "the search box"' in caplog.text


def test_record_progress_logs_even_when_run_is_finished(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The final iteration must be logged too, not skipped by the early return."""
    state = LoopState(
        task="t", iteration=5, status=LoopStatus.DONE, next_action=_action()
    )

    with caplog.at_level(logging.INFO, logger="agent.loop.loop_graph"):
        record_progress(state)

    assert "[iter 05]" in caplog.text


def test_log_keeps_reasoning_on_one_line() -> None:
    """Stray line breaks in the reasoning must not push other fields onto its line."""
    action = NextAction(
        decision=DecisionType.CLICK,
        description="d",
        target="t",
        reasoning="First line.\r\nSecond   line.",
    )
    state = LoopState(task="t", next_action=action)

    text = _format_iteration_log(state)

    assert "why:    First line. Second line.\n  result: ok" in text


def test_log_shows_what_was_read_from_the_screen() -> None:
    """What the Eyes read is the evidence behind the answer, so it must be logged."""
    action = NextAction(
        decision=DecisionType.READ_SCREEN,
        description="d",
        target="q",
        reasoning="r",
    )
    state = LoopState(
        task="t", observations=["Old.", "Christopher Nolan"], next_action=action
    )

    text = _format_iteration_log(state)

    assert "read:   Christopher Nolan" in text
    assert "Old." not in text
