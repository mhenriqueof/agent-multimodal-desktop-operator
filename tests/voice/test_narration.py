"""
Tests for the background narrator.

A fake speaker replaces the real voice, and events make the timing
deterministic. What matters is the backlog policy (only the newest
waiting phrase survives), that the final answer can wait for the
current phrase, and that narration never breaks anything.
"""

import threading
import time

from agent.voice.language import Language
from agent.voice.narration import Narrator

TIMEOUT_SECONDS = 2.0


class FakeSpeaker:
    """A speak function that records phrases and can be held in the middle."""

    def __init__(self) -> None:
        self.spoken: list[tuple[str, Language]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def __call__(self, text: str, language: Language) -> None:
        self.started.set()
        self.release.wait(timeout=TIMEOUT_SECONDS)
        self.spoken.append((text, language))

    def texts(self) -> list[str]:
        return [text for text, _language in self.spoken]


def _wait_for(condition) -> None:
    """Waits until the condition is true, or fails after the timeout."""
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while not condition():
        assert time.monotonic() < deadline, "condition was not met in time"
        time.sleep(0.01)


def test_narrate_speaks_the_text_in_the_given_language():
    """The phrase and its language must reach the voice untouched."""
    speaker = FakeSpeaker()
    narrator = Narrator(speaker)

    narrator.narrate("Abrindo a pasta", Language.PORTUGUESE)

    _wait_for(lambda: speaker.spoken)
    assert speaker.spoken == [("Abrindo a pasta", Language.PORTUGUESE)]


def test_only_the_newest_waiting_phrase_is_spoken():
    """The voice is slower than the agent, so stale phrases must be skipped."""
    speaker = FakeSpeaker()
    speaker.release.clear()
    narrator = Narrator(speaker)

    narrator.narrate("first", Language.ENGLISH)
    assert speaker.started.wait(TIMEOUT_SECONDS)
    narrator.narrate("second", Language.ENGLISH)
    narrator.narrate("third", Language.ENGLISH)
    speaker.release.set()

    _wait_for(lambda: len(speaker.spoken) == 2)
    assert speaker.texts() == ["first", "third"]


def test_wait_until_quiet_lets_the_current_phrase_finish_and_drops_the_rest():
    """The final answer must not overlap a phrase, nor wait for stale ones."""
    speaker = FakeSpeaker()
    speaker.release.clear()
    narrator = Narrator(speaker)

    narrator.narrate("current", Language.ENGLISH)
    assert speaker.started.wait(TIMEOUT_SECONDS)
    narrator.narrate("stale", Language.ENGLISH)
    threading.Timer(0.1, speaker.release.set).start()

    narrator.wait_until_quiet()

    assert speaker.texts() == ["current"]


def test_wait_until_quiet_returns_right_away_when_nothing_is_playing():
    """A run that never narrated must not hang before its final answer."""
    Narrator(FakeSpeaker()).wait_until_quiet()


def test_blank_text_is_ignored():
    """There is nothing to say, so the voice must not even be called."""
    speaker = FakeSpeaker()
    narrator = Narrator(speaker)

    narrator.narrate("   ", Language.ENGLISH)

    assert not speaker.started.wait(0.1)


def test_a_failing_phrase_does_not_stop_the_narrator():
    """Losing the voice for one phrase must not silence the whole run."""
    calls: list[str] = []

    def flaky(text: str, language: Language) -> None:
        calls.append(text)
        if text == "boom":
            raise RuntimeError("no network")

    narrator = Narrator(flaky)

    narrator.narrate("boom", Language.ENGLISH)
    _wait_for(lambda: calls == ["boom"])
    narrator.narrate("next", Language.ENGLISH)

    _wait_for(lambda: calls == ["boom", "next"])
