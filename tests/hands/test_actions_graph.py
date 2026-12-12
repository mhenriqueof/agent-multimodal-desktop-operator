"""Tests for the desktop input actions graph."""

from unittest.mock import MagicMock, call, patch

import pyautogui
import pyperclip
import pytest

from agent.hands.actions_graph import (
    ActionError,
    _check_in_bounds,
    _click,
    _configure_input,
    _double_click,
    _open_file_explorer,
    _open_start_menu,
    _paste_text,
    _press_key,
    _press_shortcut,
    _search_in_field,
    _type_and_submit,
    _type_text,
    build_graph,
    perform_action,
)
from agent.hands.actions_schemas import ActionState
from agent.planning_schemas import ActionStep, StepType
from agent.settings import ACTIONS_MOVE_DURATION_SECONDS, ACTIONS_PAUSE_SECONDS


def _click_state(x: int | None = 842, y: int | None = 402) -> ActionState:
    step = ActionStep(
        step_type=StepType.CLICK,
        description="Click the search bar",
        target="the search bar at the top of the page",
    )
    return ActionState(step=step, x=x, y=y)


def _type_state(text: str, replace_existing: bool = False) -> ActionState:
    step = ActionStep(
        step_type=StepType.TYPE_TEXT,
        description="Type the search query",
        target=text,
    )
    return ActionState(step=step, replace_existing=replace_existing)


def _press_state(key: str) -> ActionState:
    step = ActionStep(
        step_type=StepType.PRESS_KEY,
        description="Submit the search",
        target=key,
    )
    return ActionState(step=step)


def test_configure_input_enables_failsafe_and_pause(monkeypatch):
    """The emergency brake must be on, and every call must be followed
    by a pause. monkeypatch restores the globals after the test."""
    monkeypatch.setattr(pyautogui, "FAILSAFE", False)
    monkeypatch.setattr(pyautogui, "PAUSE", 0.0)
    _configure_input()
    assert pyautogui.FAILSAFE is True
    assert pyautogui.PAUSE == ACTIONS_PAUSE_SECONDS


@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_check_in_bounds_accepts_coordinates_inside_the_screen(_size):
    """The first and last pixel of the screen are valid targets."""
    _check_in_bounds(0, 0)
    _check_in_bounds(1919, 1079)


@pytest.mark.parametrize("x, y", [(1920, 500), (500, 1080), (-1, 500), (500, -1)])
@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_check_in_bounds_rejects_coordinates_outside_the_screen(_size, x, y):
    """Pixels count from 0, so 1920 and 1080 are already off-screen."""
    with pytest.raises(ActionError):
        _check_in_bounds(x, y)


@patch("agent.hands.actions_graph.time.sleep")
@patch("agent.hands.actions_graph.pyautogui.hotkey")
@patch("agent.hands.actions_graph.pyperclip.copy")
@patch("agent.hands.actions_graph.pyperclip.paste", return_value="banana")
def test_paste_text_pastes_and_restores_the_clipboard(
    _paste, mock_copy, mock_hotkey, _sleep
):
    """The text goes in via the clipboard, and the user's previous
    clipboard text must come back afterwards."""
    _paste_text("ção")

    mock_hotkey.assert_called_once_with("ctrl", "v")
    assert mock_copy.call_args_list == [call("ção"), call("banana")]


@patch("agent.hands.actions_graph.time.sleep")
@patch(
    "agent.hands.actions_graph.pyautogui.hotkey",
    side_effect=RuntimeError("boom"),
)
@patch("agent.hands.actions_graph.pyperclip.copy")
@patch("agent.hands.actions_graph.pyperclip.paste", return_value="banana")
def test_paste_text_restores_the_clipboard_when_pasting_fails(
    _paste, mock_copy, _hotkey, _sleep
):
    """A failed paste must not leave the user's clipboard overwritten."""
    with pytest.raises(RuntimeError):
        _paste_text("hello")

    assert mock_copy.call_args_list[-1] == call("banana")


@patch(
    "agent.hands.actions_graph.pyperclip.paste",
    side_effect=pyperclip.PyperclipException("no clipboard"),
)
def test_paste_text_wraps_clipboard_errors(_paste):
    """Clipboard failures must surface as ActionError, like the other
    action failures."""
    with pytest.raises(ActionError):
        _paste_text("hello")


@patch("agent.hands.actions_graph.pyautogui.click")
@patch("agent.hands.actions_graph.pyautogui.moveTo")
@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_click_moves_then_clicks_and_records_it(_size, mock_move, mock_click):
    """A click glides to the coordinates, clicks once, and reports
    exactly what was sent."""
    result = _click(_click_state())

    mock_move.assert_called_once_with(842, 402, duration=ACTIONS_MOVE_DURATION_SECONDS)
    mock_click.assert_called_once_with()
    assert result.step_type == StepType.CLICK
    assert result.summary == (
        'Clicked "the search bar at the top of the page" at (842, 402).'
    )


@patch("agent.hands.actions_graph.pyautogui.click")
def test_click_requires_coordinates(mock_click):
    """Without coordinates there is nowhere to click, and nothing
    must be clicked blindly."""
    with pytest.raises(ActionError):
        _click(_click_state(x=None, y=None))

    mock_click.assert_not_called()


@patch("agent.hands.actions_graph.pyautogui.click")
@patch("agent.hands.actions_graph.pyautogui.moveTo")
@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_click_refuses_off_screen_coordinates(_size, mock_move, mock_click):
    """Off-screen coordinates must be rejected before the mouse moves."""
    with pytest.raises(ActionError):
        _click(_click_state(x=5000, y=5000))

    mock_move.assert_not_called()
    mock_click.assert_not_called()


@patch("agent.hands.actions_graph._paste_text")
def test_type_text_pastes_the_target_and_records_it(mock_paste):
    """The step's target is the text to type."""
    result = _type_text(_type_state("GTX 1060"))

    mock_paste.assert_called_once_with("GTX 1060")
    assert result.step_type == StepType.TYPE_TEXT
    assert result.summary == 'Typed "GTX 1060".'


@patch("agent.hands.actions_graph._paste_text")
def test_type_text_requires_text(mock_paste):
    """An empty target means there is nothing to type."""
    with pytest.raises(ActionError):
        _type_text(_type_state(""))

    mock_paste.assert_not_called()


@patch("agent.hands.actions_graph._paste_text")
@patch("agent.hands.actions_graph.pyautogui.hotkey")
def test_type_text_selects_all_before_pasting_when_replacing(mock_hotkey, mock_paste):
    """On a retry the old text must be selected first, so the paste
    replaces it instead of duplicating it. The order matters."""
    calls = MagicMock()
    calls.attach_mock(mock_hotkey, "hotkey")
    calls.attach_mock(mock_paste, "paste")

    _type_text(_type_state("GTX 1060", replace_existing=True))

    assert calls.mock_calls == [
        call.hotkey("ctrl", "a"),
        call.paste("GTX 1060"),
    ]


@patch("agent.hands.actions_graph._paste_text")
@patch("agent.hands.actions_graph.pyautogui.hotkey")
def test_type_text_does_not_select_all_by_default(mock_hotkey, _paste):
    """The first attempt must only add text. Selecting everything
    there could wipe out what the user already typed."""
    _type_text(_type_state("GTX 1060"))

    mock_hotkey.assert_not_called()


@patch("agent.hands.actions_graph.pyautogui.click")
@patch("agent.hands.actions_graph.pyautogui.moveTo")
@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
@patch("agent.hands.actions_graph._configure_input")
def test_perform_action_populates_result_and_preserves_input(
    _configure, _size, _move, _click_call
):
    """The Node should return the original step and coordinates
    untouched, adding only the result."""
    state = _click_state()

    result_state = perform_action(state)

    assert result_state.result is not None
    assert result_state.result.summary == (
        'Clicked "the search bar at the top of the page" at (842, 402).'
    )
    assert result_state.step == state.step
    assert (result_state.x, result_state.y) == (842, 402)


@patch("agent.hands.actions_graph._paste_text")
@patch("agent.hands.actions_graph.pyautogui.hotkey")
@patch("agent.hands.actions_graph._configure_input")
def test_perform_action_preserves_replace_existing(_configure, _hotkey, _paste):
    """The Node builds a new state, so the flag must be copied into it
    or it would silently reset to False."""
    result_state = perform_action(_type_state("GTX 1060", replace_existing=True))

    assert result_state.replace_existing is True


@pytest.mark.parametrize("step_type", [StepType.READ_SCREEN, StepType.SPEAK])
@patch("agent.hands.actions_graph._configure_input")
def test_perform_action_rejects_unsupported_step_types(_configure, step_type):
    """Step types the Hands don't handle must fail loudly, not be
    silently ignored."""
    step = ActionStep(step_type=step_type, description="Unsupported")

    with pytest.raises(ActionError, match=step_type.value):
        perform_action(ActionState(step=step))


@patch(
    "agent.hands.actions_graph._click",
    side_effect=pyautogui.FailSafeException(),
)
@patch("agent.hands.actions_graph._configure_input")
def test_perform_action_lets_the_failsafe_pass_through(_configure, _click_call):
    """The emergency brake must stop the whole run, not be wrapped
    into an error the agent might retry."""
    with pytest.raises(pyautogui.FailSafeException):
        perform_action(_click_state())


@patch("agent.hands.actions_graph.pyautogui.click")
@patch("agent.hands.actions_graph.pyautogui.moveTo")
@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
@patch("agent.hands.actions_graph._configure_input")
def test_build_graph_runs_end_to_end(_configure, _size, _move, _click_call):
    """The compiled graph should accept a state and return the
    recorded action."""
    graph = build_graph()
    output = graph.invoke(_click_state())

    assert output["result"].step_type == StepType.CLICK


@patch("agent.hands.actions_graph.pyautogui.press")
def test_press_key_presses_the_key_and_records_it(mock_press):
    """The step's target is the key to press, and the record says
    exactly what was sent."""
    result = _press_key(_press_state("enter"))

    mock_press.assert_called_once_with("enter")
    assert result.step_type == StepType.PRESS_KEY
    assert result.summary == "Pressed enter."


@patch("agent.hands.actions_graph.pyautogui.press")
def test_press_key_ignores_case_and_surrounding_spaces(mock_press):
    """The key name comes from an LLM, so ' Enter ' must still work."""
    _press_key(_press_state(" Enter "))

    mock_press.assert_called_once_with("enter")


@patch("agent.hands.actions_graph.pyautogui.press")
def test_press_key_requires_a_key(mock_press):
    """An empty target means there is nothing to press, and no key
    must be sent blindly."""
    with pytest.raises(ActionError):
        _press_key(_press_state(""))

    mock_press.assert_not_called()


@pytest.mark.parametrize("key", ["win", "delete"])
@patch("agent.hands.actions_graph.pyautogui.press")
def test_press_key_refuses_keys_outside_the_allowlist(mock_press, key):
    """A faulty plan must not be able to press keys that can do
    damage, so anything outside the allowlist is rejected."""
    with pytest.raises(ActionError, match="not allowed"):
        _press_key(_press_state(key))

    mock_press.assert_not_called()


@patch("agent.hands.actions_graph.pyautogui.press")
@patch("agent.hands.actions_graph._configure_input")
def test_perform_action_routes_press_key_steps(_configure, mock_press):
    """The Node must hand press_key steps to the key handler instead
    of rejecting them as unsupported."""
    result_state = perform_action(_press_state("enter"))

    mock_press.assert_called_once_with("enter")
    assert result_state.result is not None
    assert result_state.result.step_type == StepType.PRESS_KEY


def _submit_state(text: str, replace_existing: bool = False) -> ActionState:
    step = ActionStep(
        step_type=StepType.TYPE_AND_SUBMIT,
        description="Search",
        target=text,
    )
    return ActionState(step=step, replace_existing=replace_existing)


@patch("agent.hands.actions_graph.pyautogui.press")
@patch("agent.hands.actions_graph._paste_text")
def test_type_and_submit_pastes_then_presses_enter(mock_paste, mock_press):
    """Typing and Enter in one action saves a whole loop iteration."""
    result = _type_and_submit(_submit_state("Inception director"))

    mock_paste.assert_called_once_with("Inception director")
    mock_press.assert_called_once_with("enter")
    assert result.step_type == StepType.TYPE_AND_SUBMIT
    assert result.summary == 'Typed "Inception director" and pressed enter.'


@patch("agent.hands.actions_graph.pyautogui.press")
@patch("agent.hands.actions_graph._paste_text")
def test_type_and_submit_requires_text(mock_paste, mock_press):
    """With nothing to type, Enter must not be sent either."""
    with pytest.raises(ActionError):
        _type_and_submit(_submit_state(""))

    mock_press.assert_not_called()


@patch("agent.hands.actions_graph.pyautogui.press")
def test_open_start_menu_presses_the_windows_key(mock_press):
    """Opening the Start menu must send exactly the Windows key, and
    nothing else, so the action stays safe and predictable."""
    step = ActionStep(
        step_type=StepType.OPEN_START_MENU,
        description="Open the Start menu",
    )

    result = _open_start_menu(ActionState(step=step))

    mock_press.assert_called_once_with("win")
    assert result.step_type == StepType.OPEN_START_MENU
    assert result.summary == "Opened the Start menu."


@patch("agent.hands.actions_graph.pyautogui.press")
def test_press_key_still_rejects_the_windows_key(mock_press):
    """The Windows key is only reachable through open_start_menu, so a
    faulty press_key decision cannot trigger it."""
    step = ActionStep(
        step_type=StepType.PRESS_KEY,
        description="Press a key",
        target="win",
    )

    with pytest.raises(ActionError):
        _press_key(ActionState(step=step))

    mock_press.assert_not_called()


@patch("agent.hands.actions_graph.pyautogui.hotkey")
def test_open_file_explorer_sends_windows_e(mock_hotkey):
    """Opening File Explorer must send exactly Windows+E, so the
    action stays safe and predictable."""
    step = ActionStep(
        step_type=StepType.OPEN_FILE_EXPLORER,
        description="Open File Explorer",
    )

    result = _open_file_explorer(ActionState(step=step))

    mock_hotkey.assert_called_once_with("win", "e")
    assert result.step_type == StepType.OPEN_FILE_EXPLORER
    assert result.summary == "Opened File Explorer."


@patch("agent.hands.actions_graph.pyautogui.doubleClick")
@patch("agent.hands.actions_graph.pyautogui.moveTo")
@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_double_click_moves_then_double_clicks(_size, mock_move, mock_double):
    """Opening a file or folder needs a double click at the located
    element, so the mouse must move there first."""
    step = ActionStep(
        step_type=StepType.DOUBLE_CLICK,
        description="Open the folder",
        target="the Reports folder",
    )

    result = _double_click(ActionState(step=step, x=300, y=400))

    mock_move.assert_called_once()
    assert mock_move.call_args.args[:2] == (300, 400)
    mock_double.assert_called_once_with()
    assert result.summary == 'Double clicked "the Reports folder" at (300, 400).'


@patch("agent.hands.actions_graph.pyautogui.doubleClick")
def test_double_click_requires_coordinates(mock_double):
    """Without coordinates there is nothing to double click, and no
    input must be sent."""
    step = ActionStep(step_type=StepType.DOUBLE_CLICK, description="Open it")

    with pytest.raises(ActionError):
        _double_click(ActionState(step=step))

    mock_double.assert_not_called()


@patch("agent.hands.actions_graph.pyautogui.hotkey")
def test_press_shortcut_sends_the_mapped_keys(mock_hotkey):
    """A shortcut name must turn into exactly its key combination."""
    step = ActionStep(
        step_type=StepType.PRESS_SHORTCUT, description="d", target=" New_Tab "
    )

    result = _press_shortcut(ActionState(step=step))

    mock_hotkey.assert_called_once_with("ctrl", "t")
    assert result.summary == "Pressed the new_tab shortcut."


@patch("agent.hands.actions_graph.pyautogui.hotkey")
def test_press_shortcut_rejects_unknown_names(mock_hotkey):
    """A faulty plan must not be able to send a combination that is
    not in the allowed set."""
    step = ActionStep(
        step_type=StepType.PRESS_SHORTCUT, description="d", target="ctrl+alt+delete"
    )

    with pytest.raises(ActionError):
        _press_shortcut(ActionState(step=step))

    mock_hotkey.assert_not_called()


def _search_in_field_state(text: str, x: int | None = 300, y: int | None = 40):
    step = ActionStep(
        step_type=StepType.SEARCH_IN_FIELD,
        description="Search",
        target=text,
        field="the address bar",
    )
    return ActionState(step=step, x=x, y=y)


@patch("agent.hands.actions_graph.pyautogui.press")
@patch("agent.hands.actions_graph._paste_text")
@patch("agent.hands.actions_graph.pyautogui.click")
@patch("agent.hands.actions_graph.pyautogui.moveTo")
@patch("agent.hands.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_search_in_field_clicks_pastes_then_presses_enter(
    _size, mock_move, mock_click, mock_paste, mock_press
):
    """A search is one action: click the box, paste, enter. Skipping the
    screen check in between is what saves a whole iteration."""
    result = _search_in_field(_search_in_field_state("Inception director"))

    assert mock_move.call_args.args[:2] == (300, 40)
    mock_click.assert_called_once_with()
    mock_paste.assert_called_once_with("Inception director")
    mock_press.assert_called_once_with("enter")
    assert result.step_type == StepType.SEARCH_IN_FIELD
    assert result.summary == (
        'Searched "Inception director" in "the address bar" at (300, 40).'
    )


@patch("agent.hands.actions_graph.pyautogui.press")
@patch("agent.hands.actions_graph._paste_text")
@patch("agent.hands.actions_graph.pyautogui.click")
def test_search_in_field_requires_text(mock_click, mock_paste, mock_press):
    """With nothing to search, nothing must be clicked, pasted or sent."""
    with pytest.raises(ActionError):
        _search_in_field(_search_in_field_state(""))

    mock_click.assert_not_called()
    mock_paste.assert_not_called()
    mock_press.assert_not_called()


@patch("agent.hands.actions_graph.pyautogui.press")
@patch("agent.hands.actions_graph._paste_text")
@patch("agent.hands.actions_graph.pyautogui.click")
def test_search_in_field_requires_coordinates(mock_click, mock_paste, mock_press):
    """Without coordinates the box was never located, so no input
    may be sent."""
    with pytest.raises(ActionError):
        _search_in_field(_search_in_field_state("gtx 1060", x=None, y=None))

    mock_click.assert_not_called()
    mock_paste.assert_not_called()
    mock_press.assert_not_called()
