"""
LangGraph graph definition for the desktop input actions step.

Builds a minimal graph with a single Node that performs one plan step
on the desktop (mouse and keyboard input) using PyAutoGUI.
"""

import time

import pyautogui
import pyperclip
from langgraph.graph import END, StateGraph

from agent.hands.actions_schemas import ActionResult, ActionState
from agent.planning_schemas import StepType
from agent.settings import (
    ACTIONS_ALLOWED_KEYS,
    ACTIONS_ALLOWED_SHORTCUTS,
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


def _move_to_target(state: ActionState) -> tuple[int, int]:
    """
    Moves the mouse to the state's coordinates.

    Args:
        state: The action state, which must carry x and y.

    Returns:
        The (x, y) pixel coordinates the mouse moved to.

    Raises:
        ActionError: If the coordinates are missing or off-screen.
    """
    if state.x is None or state.y is None:
        raise ActionError(
            f"A {state.step.step_type.value} step needs x and y coordinates."
        )

    _check_in_bounds(state.x, state.y)
    pyautogui.moveTo(state.x, state.y, duration=ACTIONS_MOVE_DURATION_SECONDS)
    return state.x, state.y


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
    x, y = _move_to_target(state)
    pyautogui.click()
    return ActionResult(
        step_type=StepType.CLICK,
        summary=f'Clicked "{state.step.target}" at ({x}, {y}).',
    )


def _double_click(state: ActionState) -> ActionResult:
    """
    Moves the mouse to the state's coordinates and double clicks.

    Args:
        state: The action state, which must carry x and y.

    Returns:
        A record of the double click that was sent.

    Raises:
        ActionError: If the coordinates are missing or off-screen.
    """
    x, y = _move_to_target(state)
    pyautogui.doubleClick()
    return ActionResult(
        step_type=StepType.DOUBLE_CLICK,
        summary=f'Double clicked "{state.step.target}" at ({x}, {y}).',
    )


def _enter_text(state: ActionState) -> str:
    """
    Types the step's target text into the currently focused window. On a retry,
    the existing text in the field is selected first so it gets replaced.

    Args:
        state: The action state, whose step target is the text to type.

    Returns:
        The text that was typed.

    Raises:
        ActionError: If there is no text to type.
    """
    text = state.step.target
    if not text:
        raise ActionError(
            f"A {state.step.step_type.value} step needs text in its target."
        )

    if state.replace_existing:
        pyautogui.hotkey("ctrl", "a")
    _paste_text(text)
    return text


def _type_text(state: ActionState) -> ActionResult:
    """
    Types the step's target text into the currently focused window.

    Args:
        state: The action state, whose step target is the text to type.

    Returns:
        A record of the text that was typed.

    Raises:
        ActionError: If there is no text to type.
    """
    text = _enter_text(state)
    return ActionResult(
        step_type=StepType.TYPE_TEXT,
        summary=f'Typed "{text}".',
    )


def _type_and_submit(state: ActionState) -> ActionResult:
    """
    Types the step's target text and presses enter right after.

    Args:
        state: The action state, whose step target is the text to type.

    Returns:
        A record of the text that was typed and submitted.

    Raises:
        ActionError: If there is no text to type.
    """
    text = _enter_text(state)
    pyautogui.press("enter")
    return ActionResult(
        step_type=StepType.TYPE_AND_SUBMIT,
        summary=f'Typed "{text}" and pressed enter.',
    )


def _search_in_field(state: ActionState) -> ActionResult:
    """
    Clicks a search box, pastes the step's text into it and presses enter.

    The click, the paste and enter happen in one action, so a search
    does not need a screen check between them. If the click misses the
    box, the paste and enter have no visible effect and the loop's
    verification flags it.

    Args:
        state: The action state, whose step target is the text to
            search and which must carry the x and y of the box.

    Returns:
        A record of the search that was sent.

    Raises:
        ActionError: If the coordinates are missing or off-screen, or
            there is no text to search.
    """
    text = state.step.target
    if not text:
        raise ActionError("A search_in_field step needs text in its target.")

    x, y = _move_to_target(state)
    pyautogui.click()
    _enter_text(state)
    pyautogui.press("enter")
    return ActionResult(
        step_type=StepType.SEARCH_IN_FIELD,
        summary=f'Searched "{text}" in "{state.step.field}" at ({x}, {y}).',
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


def _press_shortcut(state: ActionState) -> ActionResult:
    """
    Sends one of the allowed keyboard shortcuts.

    Only the names in ACTIONS_ALLOWED_SHORTCUTS can be sent, so that a
    faulty plan cannot trigger arbitrary key combinations.

    Args:
        state: The action state, whose step target is the shortcut
            name (case and surrounding spaces are ignored).

    Returns:
        A record of the shortcut that was sent.

    Raises:
        ActionError: If there is no name, or it is not an allowed one.
    """
    name = state.step.target.strip().lower()
    if not name:
        raise ActionError("A press_shortcut step needs a name in its target.")
    keys = ACTIONS_ALLOWED_SHORTCUTS.get(name)
    if keys is None:
        allowed = ", ".join(sorted(ACTIONS_ALLOWED_SHORTCUTS))
        raise ActionError(f"Shortcut '{name}' is not allowed. Allowed: {allowed}.")

    pyautogui.hotkey(*keys)
    return ActionResult(
        step_type=StepType.PRESS_SHORTCUT,
        summary=f"Pressed the {name} shortcut.",
    )


def _open_start_menu(state: ActionState) -> ActionResult:
    """
    Opens the Windows Start menu by pressing the Windows key.

    This is a dedicated action instead of an allowed key in press_key,
    so a faulty plan cannot use the Windows key as a general key press.
    The Start menu puts focus on its search field, so the next step can
    type the name of a program or folder right away.

    Args:
        state: The action state. It needs no target or coordinates.

    Returns:
        A record of the key that was sent.
    """
    pyautogui.press("win")
    return ActionResult(
        step_type=StepType.OPEN_START_MENU,
        summary="Opened the Start menu.",
    )


def _open_file_explorer(state: ActionState) -> ActionResult:
    """
    Opens a File Explorer window with the Windows+E shortcut.

    This is a dedicated action instead of an allowed hotkey in
    press_key, so a faulty plan cannot send arbitrary shortcuts.

    Args:
        state: The action state. It needs no target or coordinates.

    Returns:
        A record of the shortcut that was sent.
    """
    pyautogui.hotkey("win", "e")
    return ActionResult(
        step_type=StepType.OPEN_FILE_EXPLORER,
        summary="Opened File Explorer.",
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
    elif step_type == StepType.DOUBLE_CLICK:
        result = _double_click(state)
    elif step_type == StepType.TYPE_TEXT:
        result = _type_text(state)
    elif step_type == StepType.TYPE_AND_SUBMIT:
        result = _type_and_submit(state)
    elif step_type == StepType.SEARCH_IN_FIELD:
        result = _search_in_field(state)
    elif step_type == StepType.PRESS_KEY:
        result = _press_key(state)
    elif step_type == StepType.PRESS_SHORTCUT:
        result = _press_shortcut(state)
    elif step_type == StepType.OPEN_START_MENU:
        result = _open_start_menu(state)
    elif step_type == StepType.OPEN_FILE_EXPLORER:
        result = _open_file_explorer(state)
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
