"""
Output of the agent's spoken words.

Converts text into speech with the voice of the task's language and
plays it, blocking until it ends. speak() reports failures, and say()
prints the text instead, so a finished run is never lost because of
the voice.
"""

import logging
import tempfile
from pathlib import Path

from agent.settings import SPEECH_AUDIO_FILE_NAME, SPEECH_VOICES
from agent.voice.language import Language
from agent.voice.playback import PlaybackError, play_audio
from agent.voice.synthesis import SynthesisError, synthesize_to_file

logger = logging.getLogger(__name__)


def speak(text: str, language: Language = Language.ENGLISH) -> None:
    """
    Says a text out loud, and returns when it ends.

    Args:
        text: The text to say. Blank text is ignored.
        language: The language of the text, which picks the voice.

    Raises:
        SynthesisError: If the speech audio cannot be generated.
        PlaybackError: If the audio cannot be played.
    """
    if not text.strip():
        return

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / SPEECH_AUDIO_FILE_NAME
        synthesize_to_file(text, SPEECH_VOICES[language.value], path)
        play_audio(path)


def say(text: str, language: Language = Language.ENGLISH) -> None:
    """
    Delivers an answer to the user out loud, and returns when it ends.

    If speaking fails for any reason, the text is printed instead.

    Args:
        text: The text to say. Blank text is ignored.
        language: The language of the text, which picks the voice.
    """
    try:
        speak(text, language)
    except (SynthesisError, PlaybackError) as error:
        logger.warning("Could not speak, printing instead: %s", error)
        print(text)
