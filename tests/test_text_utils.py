"""Tests for the shared text helpers."""

from agent.text_utils import extract_words


def test_extract_words_lowercases_and_keeps_accented_letters():
    """Accents must stay inside words, or Portuguese words would be cut and missed by the language and close-word checks."""
    assert extract_words("Feche a JANELA, não") == ["feche", "a", "janela", "não"]


def test_extract_words_splits_on_digits_and_underscores():
    """Digits and underscores are not letters, so they must separate words like punctuation does."""
    assert extract_words("gtx_1060 card") == ["gtx", "card"]
