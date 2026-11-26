"""
LangGraph graph definition for the desktop input actions step.

Builds a minimal graph with a single Node that performs one plan step
on the desktop (mouse and keyboard input) using PyAutoGUI.
"""

import time

import pyautogui
import pyperclip
from langgraph.graph import END, StateGraph

from agent.actions_schemas import ActionResult, ActionState
from agent.planning_schemas import StepType
from agent.settings import (
    ACTIONS_ADDRESS_BAR_DELAY_SECONDS,
    ACTIONS_ALLOWED_KEYS,
    ACTIONS_CLIPBOARD_DELAY_SECONDS,
    ACTIONS_MOVE_DURATION_SECONDS,
    ACTIONS_PASTE_SETTLE_SECONDS,
    ACTIONS_PAUSE_SECONDS,
)


class ActionError(Exception):
    """Raised when an action cannot be performed or is not supported."""


def _configure_input() -> None:
    """
    Applies the input-safety settings for PyAutoGUI.

    The fail-safe stays on so that moving the mouse to the top-left corner of
    the screen aborts the run, and every call is followed by a short pause.
    """
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = ACTIONS_PAUSE_SECONDS


def _check_in_bounds(x: int, y: int) -> None:
    """
    Verifies that a coordinate lies inside the screen.

    Args:
        x: Horizontal pixel coordinate.
        y: Vertical pixel coordinate.

    Raises:
        ActionError: If the coordinate is outside the screen.
    """
    width, height = pyautogui.size()
    if not (0 <= x < width and 0 <= y < height):
        raise ActionError(
            f"Coordinate ({x}, {y}) is outside the {width}x{height} screen."
        )


def _paste_text(text: str) -> None:
    """
    Types text into the focused window by pasting it from the clipboard.

    Direct key-by-key typing silently drops accented characters and
    some symbols on this keyboard layout, so the text goes through the
    clipboard instead. The previous clipboard text is restored
    afterwards (non-text clipboard content is not preserved).

    Args:
        text: The text to type.

    Raises:
        ActionError: If the clipboard cannot be read or written.
    """
    try:
        original = pyperclip.paste()
        pyperclip.copy(text)
    except pyperclip.PyperclipException as error:
        raise ActionError(f"Clipboard access failed: {error}") from error

    try:
        time.sleep(ACTIONS_CLIPBOARD_DELAY_SECONDS)
        pyautogui.hotkey("ctrl", "v")
        time.sleep(ACTIONS_PASTE_SETTLE_SECONDS)
    finally:
        pyperclip.copy(original)


def _click(state: ActionState) -> ActionResult:
    """
    Moves the mouse to the state's coordinates and clicks.

    Args:
        state: The action state, which must carry x and y.

    Returns:
        A record of the click that was sent.

    Raises:
        ActionError: If the coordinates are missing or off-screen.
    """
    if state.x is None or state.y is None:
        raise ActionError("A click step needs x and y coordinates.")

    _check_in_bounds(state.x, state.y)
    pyautogui.moveTo(state.x, state.y, duration=ACTIONS_MOVE_DURATION_SECONDS)
    pyautogui.click()
    return ActionResult(
        step_type=StepType.CLICK,
        summary=f"Clicked at ({state.x}, {state.y}).",
    )


def _type_text(state: ActionState) -> ActionResult:
    """
    Types the step's target text into the currently focused window. On a retry,
    the existing text in the field is selected first so it gets replaced.

    Args:
        state: The action state, whose step target is the text to type.

    Returns:
        A record of the text that was typed.

    Raises:
        ActionError: If there is no text to type.
    """
    text = state.step.target
    if not text:
        raise ActionError("A type_text step needs text in its target.")

    if state.replace_existing:
        pyautogui.hotkey("ctrl", "a")
    _paste_text(text)

    return ActionResult(
        step_type=StepType.TYPE_TEXT,
        summary=f"Typed {len(text)} characters.",
    )


def _navigate(state: ActionState) -> ActionResult:
    """
    Opens a URL, or searches for plain text, in the focused browser window.

    Focuses the address bar with Ctrl+L, pastes the target, and presses
    Enter. The browser decides whether the text is an address or a search.
    The browser window must already have focus, and this does not wait
    for the page to load.

    Args:
        state: The action state, whose step target is a URL or search terms.

    Returns:
        A record of the target that was sent.

    Raises:
        ActionError: If there is nothing to open or search for.
    """
    url = state.step.target
    if not url:
        raise ActionError("A navigate step needs a URL in its target.")

    pyautogui.hotkey("ctrl", "l")
    time.sleep(ACTIONS_ADDRESS_BAR_DELAY_SECONDS)
    _paste_text(url)
    pyautogui.press("enter")
    return ActionResult(
        step_type=StepType.NAVIGATE,
        summary=f"Navigated to {url}.",
    )


def _press_key(state: ActionState) -> ActionResult:
    """
    Presses a single key on the keyboard.

    Only the keys in ACTIONS_ALLOWED_KEYS can be pressed, so that a
    faulty plan cannot trigger keys like the Windows key or Delete.

    Args:
        state: The action state, whose step target is the key name
            (case and surrounding spaces are ignored).

    Returns:
        A record of the key that was sent.

    Raises:
        ActionError: If there is no key, or it is not an allowed key.
    """
    key = state.step.target.strip().lower()
    if not key:
        raise ActionError("A press_key step needs a key in its target.")
    if key not in ACTIONS_ALLOWED_KEYS:
        allowed = ", ".join(sorted(ACTIONS_ALLOWED_KEYS))
        raise ActionError(f"Key '{key}' is not allowed. Allowed keys: {allowed}.")

    pyautogui.press(key)
    return ActionResult(
        step_type=StepType.PRESS_KEY,
        summary=f"Pressed {key}.",
    )


def perform_action(state: ActionState) -> ActionState:
    """
    Node: performs the plan step in State on the desktop.

    Args:
        state: The current graph state, containing the step to perform and, for
        clicks, the target coordinates.

    Returns:
        The updated state, with `result` populated. A returned result only means
        the input was sent, not that it had the intendedeffect on screen.

    Raises:
        ActionError: If the step type is not supported or its input is invalid.
    """
    _configure_input()

    step_type = state.step.step_type
    if step_type == StepType.CLICK:
        result = _click(state)
    elif step_type == StepType.TYPE_TEXT:
        result = _type_text(state)
    elif step_type == StepType.NAVIGATE:
        result = _navigate(state)
    elif step_type == StepType.PRESS_KEY:
        result = _press_key(state)
    else:
        raise ActionError(f"Step type '{step_type.value}' is not supported yet.")

    return ActionState(
        step=state.step,
        x=state.x,
        y=state.y,
        replace_existing=state.replace_existing,
        result=result,
    )


def build_graph():
    """
    Assembles and compiles the desktop-actions graph.

    Returns:
        A compiled LangGraph graph ready to be invoked with an
        ActionState (or a dict with a "step" key).
    """
    graph = StateGraph(ActionState)
    graph.add_node("perform_action", perform_action)
    graph.set_entry_point("perform_action")
    graph.add_edge("perform_action", END)
    return graph.compile()
