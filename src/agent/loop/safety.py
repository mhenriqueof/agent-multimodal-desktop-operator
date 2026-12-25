"""Detection of actions that need the user's approval before being done."""

from agent.planning_schemas import DecisionType, NextAction
from agent.settings import LOOP_RISKY_WORDS
from agent.text_utils import extract_words

_CLICK_DECISIONS = frozenset({DecisionType.CLICK, DecisionType.DOUBLE_CLICK})


def is_risky(action: NextAction) -> bool:
    """
    Checks whether an action could buy, delete or send something.

    It reads the description of what is about to be clicked, so it is a
    safety net and not a guarantee: an unlabeled icon gets through.

    Args:
        action: The action the Brain chose.

    Returns:
        True if it is a click on something with a risky word.
    """
    if action.decision not in _CLICK_DECISIONS:
        return False
    return not LOOP_RISKY_WORDS.isdisjoint(extract_words(action.target))
