"""
LangGraph graph definition for the agent's perception-action loop.

Holds the nodes of the loop. Each node does one job: observing the
screen, acting on the current plan step, and (in later additions)
verifying the result and routing to the next step.
"""

import logging
import re
import time

from langgraph.graph import END, START, StateGraph

from agent.brain.announcing import AnnouncementError, compose_announcement
from agent.brain.answering import AnswerError, compose_answer_text
from agent.brain.deciding import DecisionError, decide_next_action
from agent.brain.remembering import RememberingError, update_facts
from agent.eyes import reading_graph, vision_graph
from agent.eyes.reading_schemas import ReadingState
from agent.eyes.vision_graph import VisionError
from agent.eyes.vision_schemas import VisionState
from agent.hands import actions_graph
from agent.hands.actions_graph import ActionError
from agent.hands.actions_schemas import ActionResult, ActionState
from agent.loop.loop_schemas import LoopState, LoopStatus
from agent.loop.safety import is_risky
from agent.memory.memory_store import MemoryStoreError, load_facts, save_facts
from agent.planning_schemas import ActionStep, DecisionType, NextAction, StepType
from agent.screen import (
    capture_screenshot,
    clear_screenshots,
    screen_change_fraction,
    wait_until_stable,
)
from agent.settings import (
    APPROVAL_TIMEOUT_SECONDS,
    EYES_SCREEN_DESCRIPTION_QUESTION,
    LISTENING_APPROVE_PROMPT,
    LISTENING_APPROVE_SPOKEN,
    LISTENING_CONFIRM_SPOKEN,
    LOOP_CAPTCHA_KEYWORDS,
    LOOP_CLOSE_WORDS,
    LOOP_LOG_DESCRIPTION_CHARS,
    LOOP_MAX_ITERATIONS,
    LOOP_MAX_STEP_RETRIES,
    LOOP_MIN_SCREEN_CHANGE,
    LOOP_RECURSION_LIMIT,
    LOOP_REPEAT_EXEMPT_KEYS,
    LOOP_REPEAT_FAIL_COUNT,
    LOOP_REPEAT_WARNING_COUNT,
    LOOP_SETTLE_SECONDS,
    LOOP_SORT_WORDS,
    USER_WAIT_TIMEOUT_SECONDS,
)
from agent.text_utils import extract_words
from agent.voice.hotkey import HotkeyError
from agent.voice.language import Language, detect_language
from agent.voice.listening import stop_requested, wait_for_confirmation
from agent.voice.narration import narrator
from agent.voice.speech import say

_VERIFIED_STEP_TYPES = frozenset(
    {
        StepType.DOUBLE_CLICK,
        StepType.TYPE_TEXT,
        StepType.SEARCH_IN_FIELD,
        StepType.PRESS_KEY,
        StepType.PRESS_SHORTCUT,
        StepType.OPEN_START_MENU,
        StepType.OPEN_FILE_EXPLORER,
    }
)
_UNTRUSTED_STEP_TYPES = frozenset({StepType.READ_SCREEN, StepType.SPEAK})

_WORD_REGEX = re.compile(r"[^\W\d_]+")

_SORT_REMINDER = "Sort the results by price first, using the 'Sort by' control."

logger = logging.getLogger(__name__)


class LoopError(Exception):
    """Raised when the loop state is inconsistent (e.g. there is no plan)."""


class ElementNotFoundError(Exception):
    """Raised when the Eyes report that the described element is not visible."""


def _current_step(state: LoopState) -> ActionStep:
    """
    Returns the step for the action the Brain chose in this iteration.

    Args:
        state: The current loop state.

    Returns:
        The decided action, as a step the Hands and Eyes can perform.

    Raises:
        LoopError: If there is no decision, or the decision is to
            finish, which has no step to perform.
    """
    action = state.next_action
    if action is None:
        raise LoopError("The loop has no decided action to perform.")
    if action.decision == DecisionType.FINISH:
        raise LoopError("A finish decision has no step to perform.")
    return ActionStep(
        step_type=StepType(action.decision.value),
        description=action.description,
        target=action.target,
        field=action.field,
    )


def _locate(state: LoopState, description: str) -> tuple[int, int]:
    """
    Asks the Eyes where an element is on the latest screenshot.

    Args:
        state: The current loop state, which must hold a screenshot.
        description: The visual description of the element to locate.

    Returns:
        The (x, y) pixel coordinates of the element.

    Raises:
        LoopError: If there is no screenshot to look at.
        ElementNotFoundError: If the Eyes cannot see the element.
        VisionError: If the vision request fails.
    """
    if state.screenshot_path is None:
        raise LoopError("Cannot locate an element without a screenshot.")

    output = vision_graph.build_graph().invoke(
        VisionState(
            image_path=state.screenshot_path,
            target_description=description,
        )
    )
    target = output["result"]
    if not target.found or target.x is None or target.y is None:
        raise ElementNotFoundError(target.reasoning)
    return target.x, target.y


def _describe_screen(screenshot_path: str) -> str:
    """
    Asks the Eyes for a short text description of a screenshot.

    Args:
        screenshot_path: Path to the screenshot to describe.

    Returns:
        The plain-text description of the screen.

    Raises:
        VisionError: If the vision request fails or its reply is empty.
    """
    output = reading_graph.build_graph().invoke(
        ReadingState(
            image_path=screenshot_path,
            question=EYES_SCREEN_DESCRIPTION_QUESTION,
        )
    )
    return output["answer"]


def _build_action_state(state: LoopState, step: ActionStep) -> ActionState:
    """
    Prepares the input the Hands need for the step.

    Clicks get their coordinates from the Eyes. Typing on a retry
    replaces the field's text instead of adding to it.

    Args:
        state: The current loop state.
        step: The step to perform.

    Returns:
        The ActionState to send to the actions graph.
    """
    if step.step_type in (StepType.CLICK, StepType.DOUBLE_CLICK):
        x, y = _locate(state, step.target)
        return ActionState(step=step, x=x, y=y)
    if step.step_type == StepType.SEARCH_IN_FIELD:
        if not step.field:
            raise ActionError("A search_in_field step needs a field to click.")
        x, y = _locate(state, step.field)
        return ActionState(step=step, x=x, y=y, replace_existing=state.retries > 0)
    if step.step_type == StepType.TYPE_TEXT:
        return ActionState(step=step, replace_existing=state.retries > 0)
    return ActionState(step=step)


def _stopped(state: LoopState) -> LoopState:
    """
    Marks the run as stopped by the user.

    Args:
        state: The current loop state.

    Returns:
        The state with status STOPPED and the reason in `error`.
    """
    return state.model_copy(
        update={"status": LoopStatus.STOPPED, "error": "Stopped by the user."}
    )


def observe_screen(state: LoopState) -> LoopState:
    """
    Node: captures the screen before the current step is performed.

    Args:
        state: The current loop state.

    Returns:
        The updated state, with `screenshot_path` pointing at the new
        screenshot.

    Raises:
        ScreenCaptureError: If the screenshot cannot be taken.
    """
    path = capture_screenshot(f"iter_{state.iteration:02d}_before")
    return state.model_copy(update={"screenshot_path": path})


def describe_screen_step(state: LoopState) -> LoopState:
    """
    Node: asks the Eyes to describe the latest screenshot.

    The description is what the Brain reads to decide the next action.
    A failed request does not raise: it is recorded in `error` so the
    router can decide whether to retry.

    Args:
        state: The current loop state, holding the latest screenshot.

    Returns:
        The updated state. On success, `screen_description` holds the
        description. On a failed attempt, `error` describes what went
        wrong.

    Raises:
        LoopError: If there is no screenshot to describe.
    """
    if state.screenshot_path is None:
        raise LoopError("Cannot describe the screen without a screenshot.")

    try:
        description = _describe_screen(state.screenshot_path)
    except VisionError as error:
        return state.model_copy(update={"error": f"describe failed: {error}"})

    update: dict = {"screen_description": description}
    if state.error is not None and state.error.startswith("describe failed"):
        update["error"] = None
    return state.model_copy(update=update)


def _decision_key(action: NextAction) -> str:
    """
    Builds the key that identifies a decision for repeat counting.

    Args:
        action: The action the Brain chose.

    Returns:
        The decision type and target joined in one string.
    """
    return f"{action.decision.value}:{action.target.strip().lower()}"


def _with_repeat_warning(state: LoopState) -> str | None:
    """
    Adds a warning about repeated decisions to the last error.

    Args:
        state: The current loop state.

    Returns:
        The last error, followed by a warning if any decision has been
        made LOOP_REPEAT_WARNING_COUNT times or more. None if there is
        neither.
    """
    scroll_keys = {
        f"{DecisionType.PRESS_KEY.value}:{key}" for key in LOOP_REPEAT_EXEMPT_KEYS
    }
    repeated = [
        key
        for key, count in state.decision_counts.items()
        if (
            count >= LOOP_REPEAT_WARNING_COUNT
            and key not in scroll_keys
            and not key.startswith(f"{DecisionType.WAIT.value}:")
        )
    ]
    if not repeated:
        return state.error
    warning = (
        f"You already made these decisions several times: "
        f"{', '.join(repeated)}. Do something different, or finish if "
        f"the readings already answer the task."
    )
    return f"{state.error} {warning}" if state.error else warning


def _explorer_guard_error(action: NextAction) -> str | None:
    """
    Rejects decisions that use the address bar or search box of File Explorer.

    Folders are opened like a person would: the sidebar first, then
    double clicks. A weaker Brain ignores this rule in its prompt, so
    it is also enforced here, in code.

    Args:
        action: The action the Brain chose.

    Returns:
        A message telling the Brain what to do instead, or None if the
        decision is allowed.
    """
    if action.decision == DecisionType.SEARCH_IN_FIELD:
        described = action.field
    elif action.decision == DecisionType.CLICK:
        described = action.target
    else:
        return None

    text = described.lower()
    mentions_box = any(w in text for w in ("address bar", "search box", "search bar"))
    if "explorer" not in text or not mentions_box:
        return None
    return (
        "Do not use the address bar or the search box of File Explorer. "
        "Click the first folder of the path in the sidebar, then "
        "double_click each next folder in the main pane."
    )


def _captcha_guard_error(action: NextAction) -> str | None:
    """
    Rejects decisions that click a CAPTCHA or a human verification.

    The agent must not solve these itself: the user does. A weaker
    Brain ignores this rule in its prompt, so it is also enforced
    here, in code.

    Args:
        action: The action the Brain chose.

    Returns:
        A message telling the Brain what to do instead, or None if the
        decision is allowed.
    """
    if action.decision == DecisionType.SEARCH_IN_FIELD:
        described = action.field
    elif action.decision in (DecisionType.CLICK, DecisionType.DOUBLE_CLICK):
        described = action.target
    else:
        return None

    text = described.lower()
    if not any(keyword in text for keyword in LOOP_CAPTCHA_KEYWORDS):
        return None
    return (
        "Never click a CAPTCHA or a human verification yourself. "
        "Decide ask_user, so the user solves it."
    )


def _shortcut_guard_error(action: NextAction, task: str) -> str | None:
    """
    Rejects closing the focused window when the task did not ask for it.

    Alt+F4 closes whatever window has focus, which could be the browser
    with unsaved work or the terminal the agent runs in. The prompt says
    to use it only when asked, but a weaker Brain ignores that, so it is
    also enforced here, in code. Only the task is checked, since it is
    the one text that is fully trusted.

    Args:
        action: The action the Brain chose.
        task: The raw text task received from the user.

    Returns:
        A message telling the Brain what to do instead, or None if the
        decision is allowed.
    """
    if action.decision != DecisionType.PRESS_SHORTCUT:
        return None
    if action.target.strip().lower() != "close_window":
        return None

    words = set(extract_words(task))
    if words & LOOP_CLOSE_WORDS:
        return None
    return (
        "Do not close the window: the task does not ask to close "
        "anything. Try something else, or finish if the task is done."
    )


def decide_step(state: LoopState) -> LoopState:
    """
    Node: asks the Brain for the next action.

    The Brain gets the task, the screen description, what was done and
    read so far, and the last error, so it can try something different
    after a failure. The error is cleared once the Brain has seen it.
    If the screen could not be described, no decision is made, because
    it would rest on an outdated screen. If the run already used all of
    its iterations, it is marked FAILED without asking the Brain.
    A decision that uses the address bar or search box of File Explorer
    is rejected and recorded in error. So is a decision that clicks a
    CAPTCHA, or that closes the window when the task does not ask for it.

    Args:
        state: The current loop state, holding the screen description.

    Returns:
        The updated state. On success, `next_action` holds the decision,
        `iteration` is increased and `error` is cleared. On a failed
        attempt, `error` describes what went wrong.

    Raises:
        LoopError: If there is no screen description to decide from.
    """
    if stop_requested():
        return _stopped(state).model_copy(update={"next_action": None})

    if state.error is not None and state.error.startswith("describe failed"):
        return state.model_copy(update={"next_action": None})
    if state.screen_description is None:
        raise LoopError("Cannot decide without a screen description.")

    if state.iteration >= LOOP_MAX_ITERATIONS:
        return state.model_copy(
            update={
                "next_action": None,
                "status": LoopStatus.FAILED,
                "error": f"The run used all {LOOP_MAX_ITERATIONS} iterations "
                "without finishing.",
            }
        )

    try:
        action = decide_next_action(
            task=state.task,
            screen_description=state.screen_description,
            history=[record.summary for record in state.history],
            observations=state.observations,
            last_error=_with_repeat_warning(state),
            facts=load_facts(),
        )
    except DecisionError as error:
        return state.model_copy(
            update={"next_action": None, "error": f"decide failed: {error}"}
        )

    guard_error = (
        _explorer_guard_error(action)
        or _captcha_guard_error(action)
        or _shortcut_guard_error(action, state.task)
        or _sort_guard_error(action, state)
    )
    if guard_error is not None:
        return state.model_copy(
            update={"next_action": None, "error": f"decision rejected: {guard_error}"}
        )

    key = _decision_key(action)
    count = state.decision_counts.get(key, 0) + 1
    counts = {**state.decision_counts, key: count}

    exempt = action.decision in (DecisionType.ASK_USER, DecisionType.WAIT) or (
        action.decision == DecisionType.PRESS_KEY
        and action.target.strip().lower() in LOOP_REPEAT_EXEMPT_KEYS
    )
    update: dict = {
        "next_action": action,
        "iteration": state.iteration + 1,
        "decision_counts": counts,
        "error": None,
    }
    if count >= LOOP_REPEAT_FAIL_COUNT and not exempt:
        update["status"] = LoopStatus.FAILED
        update["error"] = f"The Brain made the same decision {count} times: {key}."
    elif action.decision not in (DecisionType.FINISH, DecisionType.ASK_USER):
        narrator.narrate(action.description, state.language)
    return state.model_copy(update=update)


def act_on_step(state: LoopState) -> LoopState:
    """
    Node: performs the current plan step on the desktop.

    A failed attempt (element not found, invalid input, failed model
    request) does not raise: it is recorded in `error` so the router can
    decide whether to retry. A returned success only means the input was
    sent, not that it had an effect; the verify step checks that.

    Args:
        state: The current loop state, holding the latest screenshot.

    Returns:
        The updated state. On success, the action record is appended to
        `history` and `error` is cleared. On a failed attempt, `error`
        describes what went wrong.

    Raises:
        LoopError: If the state is inconsistent (no plan, bad index,
            or no screenshot for a click).
    """
    step = _current_step(state)

    try:
        action_state = _build_action_state(state, step)
        if stop_requested():
            return _stopped(state)
        output = actions_graph.build_graph().invoke(action_state)
    except (ActionError, VisionError, ElementNotFoundError) as error:
        message = f"{step.step_type.value} failed: {error}"
        return state.model_copy(update={"error": message})

    return state.model_copy(
        update={
            "history": [*state.history, output["result"]],
            "error": None,
        }
    )


def _no_effect_error(step: ActionStep) -> str:
    """
    Describes an action that did not change the screen.

    Args:
        step: The step that was performed.

    Returns:
        The error message, with advice when the step was a scroll down.
    """
    message = f"{step.step_type.value} had no visible effect on the screen."
    is_scroll_down = (
        step.step_type == StepType.PRESS_KEY
        and step.target.strip().lower() == "pagedown"
    )
    if is_scroll_down:
        message += (
            " This is the bottom of the page: do not press pagedown again. "
            "If you need more results, click the 'Next' page button, which "
            "may be on this screen. Press pageup only if it is not there."
        )
    return message


def verify_step(state: LoopState) -> LoopState:
    """
    Node: checks that the last action had a visible effect on the screen.

    Waits until the screen is stable, then compares it with the screenshot
    taken before the action. Only the step types in _VERIFIED_STEP_TYPES
    are verified. If the action already failed, or its step type is not
    verified, the state is returned as it is. Clicks also wait for the screen
    to settle, but are never flagged.

    This only detects whether the screen reacted at all, not whether it
    reacted correctly. A page that never settles (constant animation) is
    still compared, as it would show a change anyway.

    Args:
        state: The current loop state, holding the "before" screenshot.

    Returns:
        The updated state. `screenshot_path` points at the new
        screenshot and `previous_screenshot_path` at the one before the
        action. If the screen did not react, `error` says so.

    Raises:
        LoopError: If the state is inconsistent (no plan, bad index, or
            no "before" screenshot).
        ScreenCaptureError: If a screenshot cannot be taken.
    """
    if state.error is not None:
        return state

    step = _current_step(state)
    if step.step_type not in _VERIFIED_STEP_TYPES | {StepType.CLICK}:
        return state
    if state.screenshot_path is None:
        raise LoopError("Cannot verify a step without a 'before' screenshot.")

    time.sleep(LOOP_SETTLE_SECONDS)
    after_path, _stable = wait_until_stable(f"iter_{state.iteration:02d}_after")
    change = screen_change_fraction(state.screenshot_path, after_path)

    update: dict = {
        "previous_screenshot_path": state.screenshot_path,
        "screenshot_path": after_path,
    }
    if step.step_type != StepType.CLICK and change <= LOOP_MIN_SCREEN_CHANGE:
        update["error"] = _no_effect_error(step)
    return state.model_copy(update=update)


def route_after_progress(state: LoopState) -> str:
    """
    Router: decides where the loop goes after the progress node.

    Args:
        state: The current loop state.

    Returns:
        "observe" to run another iteration while the run is still
        RUNNING, or "end" once it is DONE or FAILED.
    """
    return "observe" if state.status == LoopStatus.RUNNING else "end"


def build_graph():
    """
    Assembles and compiles the perception-action loop graph.

    Each iteration observes the screen, asks the Eyes to describe it,
    and asks the Brain for the next action. The decision is routed to
    the act and verify nodes (input), the confirm node (approval of a
    risky action), the read node, the ask node (help from the user), or
    the finish node. Every branch ends in the progress node, which
    counts failed attempts. The run ends when it is DONE or FAILED.

    Returns:
        A compiled LangGraph graph ready to be invoked with a LoopState
        (or a dict with a "task" key). Prefer run_loop, which also sets
        the recursion limit.
    """
    graph = StateGraph(LoopState)
    graph.add_node("observe_screen", observe_screen)
    graph.add_node("describe_screen_step", describe_screen_step)
    graph.add_node("decide_step", decide_step)
    graph.add_node("act_on_step", act_on_step)
    graph.add_node("verify_step", verify_step)
    graph.add_node("read_screen_step", read_screen_step)
    graph.add_node("finish_step", finish_step)
    graph.add_node("record_progress", record_progress)
    graph.add_node("ask_user_step", ask_user_step)
    graph.add_node("confirm_step", confirm_step)

    decision_routes = {
        "act": "act_on_step",
        "confirm": "confirm_step",
        "read": "read_screen_step",
        "finish": "finish_step",
        "progress": "record_progress",
        "ask": "ask_user_step",
    }
    progress_routes = {"observe": "observe_screen", "end": END}
    graph.add_edge(START, "observe_screen")
    graph.add_edge("observe_screen", "describe_screen_step")
    graph.add_edge("describe_screen_step", "decide_step")
    graph.add_conditional_edges("decide_step", route_decision, decision_routes)  # type: ignore
    graph.add_conditional_edges(
        "confirm_step",
        route_after_confirmation,
        {"act": "act_on_step", "progress": "record_progress"},
    )
    graph.add_edge("act_on_step", "verify_step")
    graph.add_edge("verify_step", "record_progress")
    graph.add_edge("read_screen_step", "record_progress")
    graph.add_edge("finish_step", "record_progress")
    graph.add_edge("ask_user_step", "record_progress")
    graph.add_conditional_edges(
        "record_progress",
        route_after_progress,
        progress_routes,  # type: ignore
    )
    return graph.compile()


def read_screen_step(state: LoopState) -> LoopState:
    """
    Node: reads information from the latest screenshot.

    Asks the reading Eyes the question held in the step's target (or its
    description, if the target is empty) and stores the answer in
    `observations`. Reading sends no input, so this step is not verified
    by comparing screenshots. A failed request does not raise: it is
    recorded in `error` so the router can decide whether to retry.

    Args:
        state: The current loop state, holding the latest screenshot.

    Returns:
        The updated state. On success, the answer is appended to
        `observations`, a record is appended to `history`, and `error`
        is cleared. On a failed attempt, `error` describes what went
        wrong.

    Raises:
        LoopError: If the state is inconsistent (no plan, bad index, the
            step is not a read_screen step, or there is no screenshot).
    """
    step = _current_step(state)
    if step.step_type != StepType.READ_SCREEN:
        raise LoopError(f"Step type '{step.step_type.value}' cannot be read.")
    if state.screenshot_path is None:
        raise LoopError("Cannot read the screen without a screenshot.")

    question = step.target or step.description
    try:
        output = reading_graph.build_graph().invoke(
            ReadingState(image_path=state.screenshot_path, question=question)
        )
    except VisionError as error:
        return state.model_copy(update={"error": f"read_screen failed: {error}"})

    record = ActionResult(
        step_type=step.step_type,
        summary=f"Read the screen: {question}",
    )
    return state.model_copy(
        update={
            "observations": [*state.observations, output["answer"]],
            "history": [*state.history, record],
            "error": None,
        }
    )


def finish_step(state: LoopState) -> LoopState:
    """
    Node: composes the final answer, says it and ends the run.

    The Brain writes the answer from the task and everything the Eyes
    read during the run. A failed composition does not raise: it is
    recorded in `error` so the router can decide whether to retry.

    Args:
        state: The current loop state, holding the observations and a
            finish decision.

    Returns:
        The updated state. On success, `answer` holds the spoken text, a
        record is appended to `history`, `error` is cleared and the
        status is DONE. On a failed attempt, `error` describes what went
        wrong and the status is unchanged.

    Raises:
        LoopError: If the Brain's decision is not to finish.
    """
    action = state.next_action
    if action is None or action.decision != DecisionType.FINISH:
        raise LoopError("The finish node needs a finish decision.")

    try:
        answer = compose_answer_text(
            state.task,
            state.observations,
            [record.summary for record in state.history],
            final_screen=state.screen_description,
        )
    except AnswerError as error:
        return state.model_copy(update={"error": f"finish failed: {error}"})

    narrator.wait_until_quiet()
    say(answer, state.language)
    record = ActionResult(
        step_type=StepType.SPEAK,
        summary=f"Said: {answer}",
    )
    return state.model_copy(
        update={
            "answer": answer,
            "history": [*state.history, record],
            "status": LoopStatus.DONE,
            "error": None,
        }
    )


def ask_user_step(state: LoopState) -> LoopState:
    """
    Node: asks the user for help out loud and waits until they are done.

    Used for what the agent must not or cannot do itself, such as
    solving a CAPTCHA. The Brain's description is what gets said. If the
    user does not answer in time, the run is marked FAILED.

    Args:
        state: The current loop state, holding an ask_user decision.

    Returns:
        The updated state. On success, a record is appended to `history`
        and `error` is cleared, so the next iteration looks at the
        screen again. If the wait times out, the status is FAILED.

    Raises:
        LoopError: If the Brain's decision is not to ask the user.
    """
    action = state.next_action
    if action is None or action.decision != DecisionType.ASK_USER:
        raise LoopError("The ask_user node needs an ask_user decision.")

    if stop_requested():
        return _stopped(state)

    narrator.wait_until_quiet()
    request = action.description.rstrip(". ")
    instruction = LISTENING_CONFIRM_SPOKEN[state.language.value]
    say(f"{request}. {instruction}", state.language)
    if not wait_for_confirmation(USER_WAIT_TIMEOUT_SECONDS):
        return state.model_copy(
            update={
                "status": LoopStatus.FAILED,
                "error": "The user did not answer in time.",
            }
        )

    record = ActionResult(
        step_type=StepType.SPEAK,
        summary="Asked the user for help and waited.",
    )
    return state.model_copy(update={"history": [*state.history, record], "error": None})


def confirm_step(state: LoopState) -> LoopState:
    """
    Node: asks the user to approve a risky action before it is done.

    Anything other than an approval in time stops the run.

    Args:
        state: The current loop state, holding a risky decision.

    Returns:
        The state as it was if approved. Otherwise the status is FAILED.

    Raises:
        LoopError: If there is no decision to approve.
    """
    action = state.next_action
    if action is None:
        raise LoopError("The confirm node needs a decision.")

    if stop_requested():
        return _stopped(state)

    narrator.wait_until_quiet()
    request = action.description.rstrip(". ")
    say(f"{request}. {LISTENING_APPROVE_SPOKEN[state.language.value]}", state.language)
    try:
        approved = wait_for_confirmation(
            APPROVAL_TIMEOUT_SECONDS, LISTENING_APPROVE_PROMPT
        )
    except HotkeyError as error:
        logger.warning("Approval is unavailable: %s", error)
        approved = False

    if approved:
        return state
    return state.model_copy(
        update={
            "status": LoopStatus.FAILED,
            "error": "The user did not approve the action.",
        }
    )


def route_after_confirmation(state: LoopState) -> str:
    """
    Router: acts only if the run was not stopped by the confirmation.

    Args:
        state: The current loop state, after the confirm node.

    Returns:
        "act" if the action was approved, "progress" otherwise.
    """
    return "act" if state.status == LoopStatus.RUNNING else "progress"


def _one_line(text: str) -> str:
    """
    Collapses all whitespace, including line breaks, into single spaces.

    Args:
        text: The text to flatten.

    Returns:
        The text on a single line.
    """
    return " ".join(text.split())


def _format_iteration_log(state: LoopState) -> str:
    """
    Builds the multi-line log text that summarizes one loop iteration.

    Shows the Brain's decision and reasoning, a shortened screen
    description, and how the iteration went, so a run can be understood
    without opening the saved screenshots.

    Args:
        state: The loop state at the end of an iteration, before
            record_progress updates the retry counter.

    Returns:
        The log text, one line per field, without a trailing newline.
    """
    action = state.next_action
    if action is None:
        decision_line = "no decision"
        reasoning = "-"
    else:
        decision_line = f'{action.decision.value} -> "{action.target}"'
        reasoning = _one_line(action.reasoning)

    description = _one_line(state.screen_description or "-")
    if len(description) > LOOP_LOG_DESCRIPTION_CHARS:
        description = description[:LOOP_LOG_DESCRIPTION_CHARS].rstrip() + "..."

    if state.status == LoopStatus.STOPPED:
        result = "stopped by the user"
    elif state.error is None:
        result = "ok"
    else:
        attempt = min(state.retries + 1, LOOP_MAX_STEP_RETRIES)
        result = f"FAILED (retry {attempt}/{LOOP_MAX_STEP_RETRIES}): {state.error}"

    lines = [
        f"[iter {state.iteration:02d}] {decision_line}",
        f"  screen: {description}",
        f"  why:    {reasoning}",
    ]
    if (
        action is not None
        and action.decision == DecisionType.READ_SCREEN
        and state.error is None
        and state.observations
    ):
        lines.append(f"  read:   {_one_line(state.observations[-1])}")
    lines.append(f"  result: {result}")
    return "\n".join(lines)


def record_progress(state: LoopState) -> LoopState:
    """
    Node: records how the iteration went and counts consecutive failures.

    A run that is already DONE or FAILED is returned untouched, so this
    node never undoes the finish node or the iteration limit. After a
    failed attempt the loop goes back to observe, so the Brain sees the
    error and chooses something different. Once the failures in a row
    reach LOOP_MAX_STEP_RETRIES, the whole run is marked FAILED.

    Args:
        state: The current loop state, after the act, read, finish or
            decision node.

    Returns:
        The updated state. A good iteration resets `retries`. A failed
        one increases it, and may mark the run FAILED.
    """
    if state.status == LoopStatus.RUNNING and stop_requested():
        state = _stopped(state)

    logger.info(_format_iteration_log(state))

    if state.status != LoopStatus.RUNNING:
        return state

    if state.error is None:
        return state.model_copy(update={"retries": 0})

    retries = state.retries + 1
    if retries >= LOOP_MAX_STEP_RETRIES:
        message = (
            f"The run failed after {retries} failures in a row. "
            f"Last error: {state.error}"
        )
        return state.model_copy(
            update={
                "retries": retries,
                "status": LoopStatus.FAILED,
                "error": message,
            }
        )
    return state.model_copy(update={"retries": retries})


def route_decision(state: LoopState) -> str:
    """
    Router: picks the node that handles the Brain's decision.

    Args:
        state: The current loop state, after the decision node.

    Returns:
        "progress" if there is no fresh decision (the screen could not
        be described, the Brain failed, or the run ran out of iterations),
        also when the run is already FAILED, so a decision that ended the
        run is not carried out. "finish" for a finish decision, "ask" for
        ask_user, "read" for read_screen, and "act" for every other decision.
    """
    action = state.next_action
    if action is None:
        return "progress"
    if state.status != LoopStatus.RUNNING:
        return "progress"
    if action.decision == DecisionType.FINISH:
        return "finish"
    if action.decision == DecisionType.ASK_USER:
        return "ask"
    if action.decision == DecisionType.READ_SCREEN:
        return "read"
    return "confirm" if is_risky(action) else "act"


def remember_run(state: LoopState) -> None:
    """
    Updates the long-term memory after a finished run.

    Only a DONE run teaches anything. Records that carry text read from
    the screen (read_screen and the spoken answer) are left out, so
    web page content never reaches the memory. A failure is logged and
    never raised, because the task itself already succeeded.

    Args:
        state: The final loop state of the run.
    """
    if state.status != LoopStatus.DONE:
        return

    actions = [
        record.summary
        for record in state.history
        if record.step_type not in _UNTRUSTED_STEP_TYPES
    ]
    try:
        existing = load_facts()
        updated = update_facts(state.task, actions, existing)
        if updated == existing:
            return
        save_facts(updated)
    except (RememberingError, MemoryStoreError) as error:
        logger.warning("Memory was not updated: %s", error)
        return

    for fact in updated:
        if fact not in existing:
            logger.info("remembered: %s", fact)
    for fact in existing:
        if fact not in updated:
            logger.info("forgot: %s", fact)


def _sort_guard_error(action: NextAction, state: LoopState) -> str | None:
    """
    Rejects, once, reading or scrolling results that should be sorted first.

    Args:
        action: The action the Brain chose.
        state: The current loop state.

    Returns:
        The reminder to sort, or None if the decision is allowed.
    """
    reads = action.decision == DecisionType.READ_SCREEN or (
        action.decision == DecisionType.PRESS_KEY
        and action.target.strip().lower() == "pagedown"
    )
    wants_sort = not LOOP_SORT_WORDS.isdisjoint(extract_words(state.task))
    can_sort = "sort by" in (state.screen_description or "").lower()
    sorted_already = any(
        record.step_type == StepType.CLICK and "sort" in record.summary.lower()
        for record in state.history
    )
    reminded = _SORT_REMINDER in (state.error or "")
    if reads and wants_sort and can_sort and not sorted_already and not reminded:
        return _SORT_REMINDER
    return None


def _announce(task: str, language: Language) -> None:
    """
    Says, in the background, what the agent is about to do.

    A failure is only logged, because the task does not depend on it.

    Args:
        task: The raw text task received from the user.
        language: The language of the task.
    """
    try:
        announcement = compose_announcement(task, language)
    except AnnouncementError as error:
        logger.warning("%s", error)
        return
    logger.info("Maya: %s", announcement)
    narrator.narrate(announcement, language)


def run_loop(task: str) -> LoopState:
    """
    Runs the whole agent loop for a task. A DONE run also updates the long-term memory.

    Args:
        task: The raw text task from the user.

    Returns:
        The final loop state. Check `status` to see whether the run is
        DONE or FAILED, and `error` for the reason if it failed.

    Raises:
        GraphRecursionError: If the run exceeds LOOP_RECURSION_LIMIT steps.
        ScreenCaptureError: If old screenshots cannot be deleted.
    """
    clear_screenshots()

    stop_requested()  # discards a press made before this run
    logger.info("Press Ctrl+Alt+M to stop the task.")

    initial_state = LoopState(task=task, language=detect_language(task))
    _announce(initial_state.task, initial_state.language)
    output = build_graph().invoke(
        initial_state,
        {"recursion_limit": LOOP_RECURSION_LIMIT},
    )
    narrator.wait_until_quiet()
    final_state = LoopState.model_validate(output)
    remember_run(final_state)
    return final_state
