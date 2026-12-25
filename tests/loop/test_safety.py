"""Tests for the detection of risky actions."""

import pytest

from agent.loop.safety import is_risky
from agent.planning_schemas import DecisionType, NextAction


@pytest.mark.parametrize(
    ("decision", "target", "expected"),
    [
        (DecisionType.CLICK, "the 'Buy now' button on the right", True),
        (DecisionType.DOUBLE_CLICK, "o botão Excluir no topo", True),
        (DecisionType.CLICK, "the search button at the top", False),
        (DecisionType.READ_SCREEN, "What is the price to buy it?", False),
    ],
)
def test_is_risky_only_flags_risky_clicks(decision, target, expected):
    """Missing a purchase is dangerous, and asking about a reading is noise."""
    action = NextAction(
        decision=decision, description="d", target=target, reasoning="r"
    )

    assert is_risky(action) is expected
