"""Shared fixtures for the loop tests."""

from unittest.mock import Mock, patch

import pytest


@pytest.fixture(autouse=True)
def silent_narrator():
    """Keeps the loop tests off the network and the speakers."""
    with patch("agent.loop.loop_graph.narrator") as mock_narrator:
        yield mock_narrator


@pytest.fixture(autouse=True)
def silent_announcement(monkeypatch):
    """Keeps run_loop tests from calling the model or speaking."""
    monkeypatch.setattr("agent.loop.loop_graph._announce", Mock())


@pytest.fixture(autouse=True)
def stop_key():
    """Keeps the loop tests from registering a real hotkey."""
    with patch("agent.loop.loop_graph.stop_requested", return_value=False) as fake:
        yield fake


@pytest.fixture(autouse=True)
def settle_pause():
    """Loop tests must not spend real time waiting for the screen."""
    with patch("agent.loop.loop_graph.time.sleep") as sleep:
        yield sleep
