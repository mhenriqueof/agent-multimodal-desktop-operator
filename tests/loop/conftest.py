"""
Shared fixtures for the loop tests.

The narrator talks on a background thread through the network and the
speakers, so it is replaced by a mock in every loop test.
"""

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def silent_narrator():
    """Keeps the loop tests off the network and the speakers."""
    with patch("agent.loop.loop_graph.narrator") as mock_narrator:
        yield mock_narrator
