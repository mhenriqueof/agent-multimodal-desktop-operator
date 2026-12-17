"""
Output of the agent's spoken answers.

Converts the text into speech with the voice of the task's language and
plays it, blocking until it ends. If speaking fails for any reason, the
text is printed instead, so a finished run is never lost because of the
voice.
"""

import logging
import tempfile
from pathlib import Path

from agent.settings import SPEECH_AUDIO_FILE_NAME, SPEECH_VOICES
from agent.voice.language import Language
from agent.voice.playback import PlaybackError, play_audio
from agent.voice.synthesis import SynthesisError, synthesize_to_file

logger = logging.getLogger(__name__)


def say(text: str, language: Language = Language.ENGLISH) -> None:
    """
    Delivers an answer to the user out loud, and returns when it ends.

        Args:
            text: The text to say. Blank text is ignored.
            language: The language of the text, which picks the voice.
    """
    if not text.strip():
        return

    try:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / SPEECH_AUDIO_FILE_NAME
            synthesize_to_file(text, SPEECH_VOICES[language.value], path)
            play_audio(path)
    except (SynthesisError, PlaybackError) as error:
        logger.warning("Could not speak, printing instead: %s", error)
        print(text)
