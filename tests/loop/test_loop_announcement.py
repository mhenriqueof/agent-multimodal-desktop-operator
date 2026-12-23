"""Tests for the opening announcement inside the loop."""

from unittest.mock import Mock

from agent.brain.announcing import AnnouncementError
from agent.loop import loop_graph
from agent.loop.loop_graph import _announce  # the real one, before the fixture
from agent.voice.language import Language


def test_announce_speaks_the_sentence(monkeypatch):
    """The user must hear that the task was understood."""
    monkeypatch.setattr(loop_graph, "compose_announcement", Mock(return_value="Sure!"))
    narrator = Mock()
    monkeypatch.setattr(loop_graph, "narrator", narrator)

    _announce("open it", Language.ENGLISH)

    narrator.narrate.assert_called_once_with("Sure!", Language.ENGLISH)


def test_announce_failure_does_not_stop_the_run(monkeypatch):
    """An announcement is optional, so its failure must not raise."""
    failing = Mock(side_effect=AnnouncementError("boom"))
    monkeypatch.setattr(loop_graph, "compose_announcement", failing)
    narrator = Mock()
    monkeypatch.setattr(loop_graph, "narrator", narrator)

    _announce("open it", Language.ENGLISH)

    narrator.narrate.assert_not_called()
