"""
Data models for the agent's desktop input actions (State schema for
LangGraph).

Defines the record of an action sent to the desktop by the Hands, and
the graph's shared State that flows between nodes.
"""

from pydantic import BaseModel

from agent.planning_schemas import ActionStep, StepType


class ActionResult(BaseModel):
    """
    Record of an input action that was sent to the desktop.

    A returned result only means the input was sent. Whether it had
    the intended effect on screen is not known at this level.

    Attributes:
        step_type: The kind of action that was performed.
        summary: Short description of what was sent and where
            (e.g. "Clicked at (842, 402)").
    """

    step_type: StepType
    summary: str


class ActionState(BaseModel):
    """
    Input state for the actions node: a step to perform on the desktop.

    Attributes:
        step: The plan step to execute.
        x: Horizontal pixel coordinate, for steps that need one
            (e.g. click). None otherwise.
        y: Vertical pixel coordinate, for steps that need one
            (e.g. click). None otherwise.
        replace_existing: Whether a type_text step should first select
            all text in the focused field, so the typed text replaces
            it instead of being added to it. Used on retries.
        result: The record of the performed action. None until the
            actions node has run.
    """

    step: ActionStep
    x: int | None = None
    y: int | None = None
    replace_existing: bool = False
    result: ActionResult | None = None
