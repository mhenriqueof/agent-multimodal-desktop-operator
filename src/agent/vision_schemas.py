"""
Data models for the agent's vision-based element locating (State schema
for LangGraph).

Defines the JSON reply the Eyes (vision LLM) must produce, and the
graph's shared State that flows between nodes.
"""

from pydantic import BaseModel


class VisualTarget(BaseModel):
    """
    The result of locating a described UI element within a screenshot.

    Attributes:
        found: Whether the described element was located in the image.
        x: Horizontal coordinate of the element's center. Normalized
            (0-1000) as returned by the vision model, and converted to
            pixels in the original screenshot's coordinate space before
            leaving the vision node. None if not found.
        y: Vertical coordinate of the element's center, with the same
            normalized-then-pixels behavior as x. None if not found.
        reasoning: Brief explanation of what was seen and why this
            location was chosen (or why nothing matched), useful for
            debugging and logs.
    """

    found: bool
    x: int | None = None
    y: int | None = None
    reasoning: str


class VisionState(BaseModel):
    """
    Input state for the vision node: a screenshot and what to find in it.

    Attributes:
        image_path: Filesystem path to the screenshot to analyze.
        target_description: Plain-language description of the UI
            element to locate (e.g. "the search bar at the top of
            the page").
        result: The located element's coordinates. None until the
            vision node has run.
    """

    image_path: str
    target_description: str
    result: VisualTarget | None = None
