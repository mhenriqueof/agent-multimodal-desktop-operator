"""
Data models for the agent's vision-based element locating (State schema
for LangGraph).

Defines the structured output the Eyes (vision LLM) must produce, and the
graph's shared State that flows between nodes.
"""

from pydantic import BaseModel


class VisualTarget(BaseModel):
    """
    The result of locating a described UI element within a screenshot.

    Attributes:
        found: Whether the described element was located in the image.
        x: Horizontal pixel coordinate of the element's center, in the
            original screenshot's coordinate space. None if not found.
        y: Vertical pixel coordinate of the element's center, in the
            original screenshot's coordinate space. None if not found.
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
