"""Tests for the desktop input actions graph."""

from unittest.mock import MagicMock, call, patch

import pyautogui
import pyperclip
import pytest

from agent.actions_graph import (
    ActionError,
    _check_in_bounds,
    _click,
    _configure_input,
    _navigate,
    _paste_text,
    _press_key,
    _type_text,
    build_graph,
    perform_action,
)
from agent.actions_schemas import ActionState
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


def _navigate_state(url: str) -> ActionState:
    step = ActionStep(
        step_type=StepType.NAVIGATE,
        description="Open the store",
        target=url,
    )
    return ActionState(step=step)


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


@patch("agent.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_check_in_bounds_accepts_coordinates_inside_the_screen(_size):
    """The first and last pixel of the screen are valid targets."""
    _check_in_bounds(0, 0)
    _check_in_bounds(1919, 1079)


@pytest.mark.parametrize("x, y", [(1920, 500), (500, 1080), (-1, 500), (500, -1)])
@patch("agent.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_check_in_bounds_rejects_coordinates_outside_the_screen(_size, x, y):
    """Pixels count from 0, so 1920 and 1080 are already off-screen."""
    with pytest.raises(ActionError):
        _check_in_bounds(x, y)


@patch("agent.actions_graph.time.sleep")
@patch("agent.actions_graph.pyautogui.hotkey")
@patch("agent.actions_graph.pyperclip.copy")
@patch("agent.actions_graph.pyperclip.paste", return_value="banana")
def test_paste_text_pastes_and_restores_the_clipboard(
    _paste, mock_copy, mock_hotkey, _sleep
):
    """The text goes in via the clipboard, and the user's previous
    clipboard text must come back afterwards."""
    _paste_text("ção")

    mock_hotkey.assert_called_once_with("ctrl", "v")
    assert mock_copy.call_args_list == [call("ção"), call("banana")]


@patch("agent.actions_graph.time.sleep")
@patch(
    "agent.actions_graph.pyautogui.hotkey",
    side_effect=RuntimeError("boom"),
)
@patch("agent.actions_graph.pyperclip.copy")
@patch("agent.actions_graph.pyperclip.paste", return_value="banana")
def test_paste_text_restores_the_clipboard_when_pasting_fails(
    _paste, mock_copy, _hotkey, _sleep
):
    """A failed paste must not leave the user's clipboard overwritten."""
    with pytest.raises(RuntimeError):
        _paste_text("hello")

    assert mock_copy.call_args_list[-1] == call("banana")


@patch(
    "agent.actions_graph.pyperclip.paste",
    side_effect=pyperclip.PyperclipException("no clipboard"),
)
def test_paste_text_wraps_clipboard_errors(_paste):
    """Clipboard failures must surface as ActionError, like the other
    action failures."""
    with pytest.raises(ActionError):
        _paste_text("hello")


@patch("agent.actions_graph.pyautogui.click")
@patch("agent.actions_graph.pyautogui.moveTo")
@patch("agent.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_click_moves_then_clicks_and_records_it(_size, mock_move, mock_click):
    """A click glides to the coordinates, clicks once, and reports
    exactly what was sent."""
    result = _click(_click_state())

    mock_move.assert_called_once_with(842, 402, duration=ACTIONS_MOVE_DURATION_SECONDS)
    mock_click.assert_called_once_with()
    assert result.step_type == StepType.CLICK
    assert result.summary == "Clicked at (842, 402)."


@patch("agent.actions_graph.pyautogui.click")
def test_click_requires_coordinates(mock_click):
    """Without coordinates there is nowhere to click, and nothing
    must be clicked blindly."""
    with pytest.raises(ActionError):
        _click(_click_state(x=None, y=None))

    mock_click.assert_not_called()


@patch("agent.actions_graph.pyautogui.click")
@patch("agent.actions_graph.pyautogui.moveTo")
@patch("agent.actions_graph.pyautogui.size", return_value=(1920, 1080))
def test_click_refuses_off_screen_coordinates(_size, mock_move, mock_click):
    """Off-screen coordinates must be rejected before the mouse moves."""
    with pytest.raises(ActionError):
        _click(_click_state(x=5000, y=5000))

    mock_move.assert_not_called()
    mock_click.assert_not_called()


@patch("agent.actions_graph._paste_text")
def test_type_text_pastes_the_target_and_records_it(mock_paste):
    """The step's target is the text to type."""
    result = _type_text(_type_state("GTX 1060"))

    mock_paste.assert_called_once_with("GTX 1060")
    assert result.step_type == StepType.TYPE_TEXT
    assert result.summary == "Typed 8 characters."


@patch("agent.actions_graph._paste_text")
def test_type_text_requires_text(mock_paste):
    """An empty target means there is nothing to type."""
    with pytest.raises(ActionError):
        _type_text(_type_state(""))

    mock_paste.assert_not_called()


@patch("agent.actions_graph._paste_text")
@patch("agent.actions_graph.pyautogui.hotkey")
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


@patch("agent.actions_graph._paste_text")
@patch("agent.actions_graph.pyautogui.hotkey")
def test_type_text_does_not_select_all_by_default(mock_hotkey, _paste):
    """The first attempt must only add text. Selecting everything
    there could wipe out what the user already typed."""
    _type_text(_type_state("GTX 1060"))

    mock_hotkey.assert_not_called()


@patch("agent.actions_graph.pyautogui.press")
@patch("agent.actions_graph._paste_text")
@patch("agent.actions_graph.time.sleep")
@patch("agent.actions_graph.pyautogui.hotkey")
def test_navigate_focuses_address_bar_then_pastes_url_then_enters(
    mock_hotkey, _sleep, mock_paste, mock_press
):
    """The order matters: the address bar must have focus before the
    URL is pasted, and Enter comes last."""
    url = "https://www.amazon.com/s?k=GTX+1060"
    calls = MagicMock()
    calls.attach_mock(mock_hotkey, "hotkey")
    calls.attach_mock(mock_paste, "paste")
    calls.attach_mock(mock_press, "press")

    result = _navigate(_navigate_state(url))

    assert calls.mock_calls == [
        call.hotkey("ctrl", "l"),
        call.paste(url),
        call.press("enter"),
    ]
    assert result.step_type == StepType.NAVIGATE
    assert result.summary == f"Navigated to {url}."


@patch("agent.actions_graph.pyautogui.hotkey")
def test_navigate_requires_url(mock_hotkey):
    """An empty target means there is nowhere to go, and no keys
    must be sent blindly."""
    with pytest.raises(ActionError):
        _navigate(_navigate_state(""))

    mock_hotkey.assert_not_called()


@patch("agent.actions_graph.pyautogui.click")
@patch("agent.actions_graph.pyautogui.moveTo")
@patch("agent.actions_graph.pyautogui.size", return_value=(1920, 1080))
@patch("agent.actions_graph._configure_input")
def test_perform_action_populates_result_and_preserves_input(
    _configure, _size, _move, _click_call
):
    """The Node should return the original step and coordinates
    untouched, adding only the result."""
    state = _click_state()

    result_state = perform_action(state)

    assert result_state.result is not None
    assert result_state.result.summary == "Clicked at (842, 402)."
    assert result_state.step == state.step
    assert (result_state.x, result_state.y) == (842, 402)


@patch("agent.actions_graph._paste_text")
@patch("agent.actions_graph.pyautogui.hotkey")
@patch("agent.actions_graph._configure_input")
def test_perform_action_preserves_replace_existing(_configure, _hotkey, _paste):
    """The Node builds a new state, so the flag must be copied into it
    or it would silently reset to False."""
    result_state = perform_action(_type_state("GTX 1060", replace_existing=True))

    assert result_state.replace_existing is True


@pytest.mark.parametrize("step_type", [StepType.READ_SCREEN, StepType.SPEAK])
@patch("agent.actions_graph._configure_input")
def test_perform_action_rejects_unsupported_step_types(_configure, step_type):
    """Step types the Hands don't handle must fail loudly, not be
    silently ignored."""
    step = ActionStep(step_type=step_type, description="Unsupported")

    with pytest.raises(ActionError, match=step_type.value):
        perform_action(ActionState(step=step))


@patch(
    "agent.actions_graph._click",
    side_effect=pyautogui.FailSafeException(),
)
@patch("agent.actions_graph._configure_input")
def test_perform_action_lets_the_failsafe_pass_through(_configure, _click_call):
    """The emergency brake must stop the whole run, not be wrapped
    into an error the agent might retry."""
    with pytest.raises(pyautogui.FailSafeException):
        perform_action(_click_state())


@patch("agent.actions_graph.pyautogui.click")
@patch("agent.actions_graph.pyautogui.moveTo")
@patch("agent.actions_graph.pyautogui.size", return_value=(1920, 1080))
@patch("agent.actions_graph._configure_input")
def test_build_graph_runs_end_to_end(_configure, _size, _move, _click_call):
    """The compiled graph should accept a state and return the
    recorded action."""
    graph = build_graph()
    output = graph.invoke(_click_state())

    assert output["result"].step_type == StepType.CLICK


@patch("agent.actions_graph.pyautogui.press")
def test_press_key_presses_the_key_and_records_it(mock_press):
    """The step's target is the key to press, and the record says
    exactly what was sent."""
    result = _press_key(_press_state("enter"))

    mock_press.assert_called_once_with("enter")
    assert result.step_type == StepType.PRESS_KEY
    assert result.summary == "Pressed enter."


@patch("agent.actions_graph.pyautogui.press")
def test_press_key_ignores_case_and_surrounding_spaces(mock_press):
    """The key name comes from an LLM, so ' Enter ' must still work."""
    _press_key(_press_state(" Enter "))

    mock_press.assert_called_once_with("enter")


@patch("agent.actions_graph.pyautogui.press")
def test_press_key_requires_a_key(mock_press):
    """An empty target means there is nothing to press, and no key
    must be sent blindly."""
    with pytest.raises(ActionError):
        _press_key(_press_state(""))

    mock_press.assert_not_called()


@pytest.mark.parametrize("key", ["win", "delete"])
@patch("agent.actions_graph.pyautogui.press")
def test_press_key_refuses_keys_outside_the_allowlist(mock_press, key):
    """A faulty plan must not be able to press keys that can do
    damage, so anything outside the allowlist is rejected."""
    with pytest.raises(ActionError, match="not allowed"):
        _press_key(_press_state(key))

    mock_press.assert_not_called()


@patch("agent.actions_graph.pyautogui.press")
@patch("agent.actions_graph._configure_input")
def test_perform_action_routes_press_key_steps(_configure, mock_press):
    """The Node must hand press_key steps to the key handler instead
    of rejecting them as unsupported."""
    result_state = perform_action(_press_state("enter"))

    mock_press.assert_called_once_with("enter")
    assert result_state.result is not None
    assert result_state.result.step_type == StepType.PRESS_KEY
