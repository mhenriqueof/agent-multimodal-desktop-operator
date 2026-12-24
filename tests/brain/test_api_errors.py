"""Tests for provider failures in the Brain's requests."""

from unittest.mock import Mock

import pytest
from groq import RateLimitError

from agent.brain import answering, deciding


def _failing_llm() -> Mock:
    """Builds a model whose request fails like a provider error."""
    llm = Mock()
    llm.invoke.side_effect = RateLimitError("limit reached", response=Mock(), body=None)
    return llm


def test_decision_request_failure_is_an_expected_error(monkeypatch):
    """A used-up quota must end the run cleanly, not with a traceback."""
    monkeypatch.setattr(deciding, "_get_llm", _failing_llm)

    with pytest.raises(deciding.DecisionError):
        deciding.decide_next_action("task", "screen", [], [])


def test_answer_request_failure_is_an_expected_error(monkeypatch):
    """The loop only records an answer failure it recognizes."""
    monkeypatch.setattr(answering, "_get_llm", _failing_llm)

    with pytest.raises(answering.AnswerError):
        answering.compose_answer_text("task", [], [])
