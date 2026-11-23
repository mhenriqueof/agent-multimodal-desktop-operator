"""
Data models for the agent's action planning (State schema for LangGraph).

Defines the structured output the Brain (LLM) must produce, and the
graph's shared State that flows between nodes.
"""

from enum import Enum

from pydantic import BaseModel, Field


class StepType(str, Enum):
    """
    The vocabulary of actions the agent's Hands (PyAutoGUI) can execute.

    Each value corresponds to a concrete, executable action in later
    modules. Kept intentionally small and closed (not open-ended strings)
    so downstream code can safely branch on it.
    """

    NAVIGATE = "navigate"
    TYPE_TEXT = "type_text"
    CLICK = "click"
    PRESS_KEY = "press_key"
    READ_SCREEN = "read_screen"
    SPEAK = "speak"


class ActionStep(BaseModel):
    """
    A single, executable step within an action plan.

    Attributes:
        step_type: The category of action to perform.
        description: Human-readable summary of the step, useful for
            logging, debugging, and TTS narration.
        target: The concrete parameter for this step (e.g. a URL to navigate
            to, text to type, an element to click, or a key to press). Empty
            string for steps that don't require one (e.g. read_screen).
    """

    step_type: StepType
    description: str
    target: str = ""


class ActionPlan(BaseModel):
    """
    A complete, ordered plan of steps to accomplish a user's task.

    Attributes:
        goal: A short restatement of the user's original task, for
            traceability and logging.
        steps: The ordered list of steps the agent will execute.
    """

    goal: str
    steps: list[ActionStep] = Field(default_factory=list)


class AgentState(BaseModel):
    """
    The shared state that flows through the LangGraph graph.

    Attributes:
        task: The raw text task received from the user.
        plan: The structured action plan produced by the Brain node.
            None until the planning node has run.
    """

    task: str
    plan: ActionPlan | None = None


class DecisionType(str, Enum):
    """
    The kinds of decision the Brain can make on each loop iteration.

    Mirrors the executable step types, minus speak, plus finish.
    """

    NAVIGATE = "navigate"
    TYPE_TEXT = "type_text"
    CLICK = "click"
    PRESS_KEY = "press_key"
    READ_SCREEN = "read_screen"
    FINISH = "finish"


class NextAction(BaseModel):
    """
    The single next action the Brain chooses after looking at the screen.

    Attributes:
        decision: What to do next, or finish when the task is complete.
        description: Human-readable summary of the action, for logs.
        target: The concrete parameter for the action (URL or search
            terms, text to type, element to click, key to press, or the
            question to read). Empty for finish.
        reasoning: Why this action was chosen, based on what the Brain
            was told about the screen. Used for debugging only.
    """

    decision: DecisionType
    description: str
    target: str = ""
    reasoning: str
