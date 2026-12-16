"""
Tests for the language detection of the user's task.

The agent speaks in the language of the task, so a wrong guess means an
English voice reading Portuguese text, or the other way round.
"""

from agent.settings import SPEECH_VOICES
from agent.voice.language import Language, detect_language


def test_accented_task_is_portuguese():
    """Accents never appear in plain English tasks, so they settle it."""
    assert detect_language("Abra a pasta currículo") == Language.PORTUGUESE


def test_unaccented_portuguese_task_is_portuguese():
    """Voice commands are often typed without accents, words must decide."""
    assert detect_language("pesquise sobre o preco da placa") == Language.PORTUGUESE


def test_english_task_is_english():
    """The main demo task has no Portuguese marker and must stay English."""
    task = "Find the cheapest GTX 1060 graphics card on Amazon"
    assert detect_language(task) == Language.ENGLISH


def test_mostly_english_task_with_one_portuguese_word_is_english():
    """A single shared or foreign word must not flip the whole task."""
    assert detect_language("open the folder de documentos") == Language.ENGLISH


def test_empty_text_defaults_to_english():
    """Empty text has no evidence, so it falls back to the default."""
    assert detect_language("") == Language.ENGLISH


def test_every_language_has_a_voice():
    """A language without a voice would make the speech step fail."""
    assert {language.value for language in Language} == set(SPEECH_VOICES)
