"""
Data models for the agent's action planning (State schema for LangGraph).

Defines the structured output the Brain (LLM) must produce, and the
graph's shared State that flows between nodes.
"""

from enum import Enum

from pydantic import BaseModel


class StepType(str, Enum):
    """
    The vocabulary of actions the agent's Hands (PyAutoGUI) can execute.

    Each value corresponds to a concrete, executable action in later
    modules. Kept intentionally small and closed (not open-ended strings)
    so downstream code can safely branch on it.
    """

    TYPE_TEXT = "type_text"
    TYPE_AND_SUBMIT = "type_and_submit"
    SEARCH_IN_FIELD = "search_in_field"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    PRESS_KEY = "press_key"
    PRESS_SHORTCUT = "press_shortcut"
    OPEN_START_MENU = "open_start_menu"
    OPEN_FILE_EXPLORER = "open_file_explorer"
    READ_SCREEN = "read_screen"
    SPEAK = "speak"


class ActionStep(BaseModel):
    """
    A single, executable step within an action plan.

    Attributes:
        step_type: The category of action to perform.
        description: Human-readable summary of the step, useful for
            logging, debugging, and TTS narration.
        target: The concrete parameter for this step (e.g. text to type, an
            element to click, or a key to press). Empty string for steps that
            don't require one (e.g. read_screen).
        field: Visual description of the box to click before typing,
            only for search_in_field. Empty otherwise.
    """

    step_type: StepType
    description: str
    target: str = ""
    field: str = ""


class DecisionType(str, Enum):
    """
    The kinds of decision the Brain can make on each loop iteration.

    Mirrors the executable step types, minus speak, plus finish.
    """

    TYPE_TEXT = "type_text"
    TYPE_AND_SUBMIT = "type_and_submit"
    SEARCH_IN_FIELD = "search_in_field"
    CLICK = "click"
    DOUBLE_CLICK = "double_click"
    PRESS_KEY = "press_key"
    PRESS_SHORTCUT = "press_shortcut"
    OPEN_START_MENU = "open_start_menu"
    OPEN_FILE_EXPLORER = "open_file_explorer"
    READ_SCREEN = "read_screen"
    FINISH = "finish"


class NextAction(BaseModel):
    """
    The single next action the Brain chooses after looking at the screen.

    Attributes:
        decision: What to do next, or finish when the task is complete.
        description: Human-readable summary of the action, for logs.
        target: The concrete parameter for the action (text to type, element
        to click, key to press, or the question to read). Empty for finish.
        field: Visual description of the box to click, only for
            search_in_field (e.g. "the address bar at the top of the
            browser window"). Empty for every other decision.
        reasoning: Why this action was chosen, based on what the Brain
            was told about the screen. Used for debugging only.
    """

    decision: DecisionType
    description: str
    target: str = ""
    field: str = ""
    reasoning: str
