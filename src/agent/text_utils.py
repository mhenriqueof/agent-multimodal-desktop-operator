"""Small text helpers shared across the agent."""

import re

_WORD_REGEX = re.compile(r"[^\W\d_]+")


def extract_words(text: str) -> list[str]:
    """
    Splits a text into its lowercase words.

    A word is a run of letters, accented ones included. Digits,
    underscores, spaces and punctuation separate words.

    Args:
        text: The text to split.

    Returns:
        The lowercase words, in order of appearance.
    """
    return _WORD_REGEX.findall(text.lower())
