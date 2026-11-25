"""
Data models for the agent's perception-action loop (State schema for
LangGraph).

Defines the loop's status values and the shared State that carries the
agent's memory between iterations.
"""

from enum import Enum

from pydantic import BaseModel, Field

from agent.actions_schemas import ActionResult
from agent.planning_schemas import ActionPlan, NextAction


class LoopStatus(str, Enum):
    """
    The overall status of a loop run.

    Kept as a closed enum (not free strings) so the router can branch
    on it safely.
    """

    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class LoopState(BaseModel):
    """
    The agent's memory between loop iterations.

    Attributes:
        task: The raw text task received from the user.
        plan: The action plan produced by the Brain. None until the
            planning node has run.
        step_index: Position of the plan step currently being executed.
        screenshot_path: Path to the latest screenshot. None before the
            first capture.
        previous_screenshot_path: Path to the screenshot taken before the
            last action, used for the before/after comparison.
        retries: Attempts already made on the current step. Reset to 0
            when the loop moves to the next step.
        history: Records of the actions sent so far, in order.
        observations: Text the Eyes read from the screen during the run
            (e.g. product names and prices), used to build the answer.
        screen_description: The Eyes' text description of the latest
            screenshot, used by the Brain to decide the next action.
            None until the first description has been made.
        answer: The final text to be spoken. None until the run ends.
        status: Whether the run is still going, finished, or failed.
        error: Description of the latest problem: a failed attempt on the
            current step, or the reason the whole run failed. None when
            the last attempt went well.
        next_action: The action the Brain chose for the current
            iteration. None until the decision node has run.
        iteration: How many decisions the Brain has made so far in this
            run, used to stop a run that makes no progress.
    """

    task: str
    plan: ActionPlan | None = None
    step_index: int = 0
    screenshot_path: str | None = None
    previous_screenshot_path: str | None = None
    retries: int = 0
    history: list[ActionResult] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    screen_description: str | None = None
    answer: str | None = None
    status: LoopStatus = LoopStatus.RUNNING
    error: str | None = None
    next_action: NextAction | None = None
    iteration: int = 0
