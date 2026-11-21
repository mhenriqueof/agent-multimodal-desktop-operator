"""
Data models for the agent's vision-based screen reading (State schema
for LangGraph).

Defines the graph's shared State that flows between nodes. Unlike the
element-locating step, the Eyes reply here is free text.
"""

from pydantic import BaseModel


class ReadingState(BaseModel):
    """
    Input state for the reading node: a screenshot and what to read in it.

    Attributes:
        image_path: Filesystem path to the screenshot to analyze.
        question: What to read from the screen (e.g. "the names and
            prices of the first five search results").
        answer: The text the vision model read from the screen. None
            until the reading node has run.
    """

    image_path: str
    question: str
    answer: str | None = None
