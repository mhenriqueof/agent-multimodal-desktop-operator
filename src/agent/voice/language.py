"""
Detection of the language of the user's task.

The agent speaks in the language the user wrote or said the task in.
Only Portuguese and English are supported, so a small rule-based check
is enough: it is free, instant and does not need a request to a model.
"""

import re
from enum import StrEnum

from agent.settings import (
    LANGUAGE_ENGLISH_WORDS,
    LANGUAGE_PORTUGUESE_LETTERS,
    LANGUAGE_PORTUGUESE_WORDS,
)

_WORD_REGEX = re.compile(r"[^\W\d_]+")


class Language(StrEnum):
    """
    The languages the agent can speak.

    The values are the keys of SPEECH_VOICES in the settings.
    """

    PORTUGUESE = "pt"
    ENGLISH = "en"


def detect_language(text: str) -> Language:
    """
    Guesses whether a text is Portuguese or English.

    A Portuguese letter (such as ã or ç) decides it right away, since
    plain English text does not use them. Otherwise the words typical
    of each language are counted, and English wins ties, so it is also
    the default for empty or unrecognizable text.

    Args:
        text: The text to check, usually the user's task.

    Returns:
        The detected language.
    """
    lowered = text.lower()
    if any(letter in LANGUAGE_PORTUGUESE_LETTERS for letter in lowered):
        return Language.PORTUGUESE

    words = _WORD_REGEX.findall(lowered)
    portuguese = sum(word in LANGUAGE_PORTUGUESE_WORDS for word in words)
    english = sum(word in LANGUAGE_ENGLISH_WORDS for word in words)
    return Language.PORTUGUESE if portuguese > english else Language.ENGLISH
