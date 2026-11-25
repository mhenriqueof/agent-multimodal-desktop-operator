"""
LangGraph graph definition for the agent's perception-action loop.

Holds the nodes of the loop. Each node does one job: observing the
screen, acting on the current plan step, and (in later additions)
verifying the result and routing to the next step.
"""

from langgraph.graph import END, StateGraph

from agent import actions_graph, planning_graph, reading_graph, vision_graph
from agent.actions_graph import ActionError
from agent.actions_schemas import ActionResult, ActionState
from agent.answering import AnswerError, compose_answer_text
from agent.deciding import DecisionError, decide_next_action
from agent.loop_schemas import LoopState, LoopStatus
from agent.planning_schemas import ActionStep, AgentState, DecisionType, StepType
from agent.reading_schemas import ReadingState
from agent.screen import (
    capture_screenshot,
    screen_change_fraction,
    wait_until_stable,
)
from agent.settings import (
    EYES_SCREEN_DESCRIPTION_QUESTION,
    LOOP_MAX_ITERATIONS,
    LOOP_MAX_STEP_RETRIES,
    LOOP_MIN_SCREEN_CHANGE,
    LOOP_RECURSION_LIMIT,
)
from agent.speech import say
from agent.vision_graph import VisionError
from agent.vision_schemas import VisionState

_VERIFIED_STEP_TYPES = frozenset(
    {StepType.CLICK, StepType.TYPE_TEXT, StepType.NAVIGATE, StepType.PRESS_KEY}
)


class LoopError(Exception):
    """Raised when the loop state is inconsistent (e.g. there is no plan)."""


class ElementNotFoundError(Exception):
    """Raised when the Eyes report that the described element is not visible."""


def _current_step(state: LoopState) -> ActionStep:
    """
    Returns the step the loop is currently on.

    Uses the action the Brain decided in this iteration. Until the plan
    is removed, it falls back to the plan step at step_index.

    Args:
        state: The current loop state.

    Returns:
        The step to perform.

    Raises:
        LoopError: If there is no decision and no plan step, or the
            decision is to finish, which has no step to perform.
    """
    action = state.next_action
    if action is not None:
        if action.decision == DecisionType.FINISH:
            raise LoopError("A finish decision has no step to perform.")
        return ActionStep(
            step_type=StepType(action.decision.value),
            description=action.description,
            target=action.target,
        )
    if state.plan is None:
        raise LoopError("The loop has no decided action to perform.")
    if not 0 <= state.step_index < len(state.plan.steps):
        raise LoopError(f"Step index {state.step_index} is outside the plan.")
    return state.plan.steps[state.step_index]


def _locate(state: LoopState, step: ActionStep) -> tuple[int, int]:
    """
    Asks the Eyes where the step's target is on the latest screenshot.

    Args:
        state: The current loop state, which must hold a screenshot.
        step: The step whose target description is to be located.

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
            target_description=step.target,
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
    if step.step_type == StepType.CLICK:
        x, y = _locate(state, step)
        return ActionState(step=step, x=x, y=y)
    if step.step_type == StepType.TYPE_TEXT:
        return ActionState(step=step, replace_existing=state.retries > 0)
    return ActionState(step=step)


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
    path = capture_screenshot(f"step_{state.step_index:02d}_before")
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


def decide_step(state: LoopState) -> LoopState:
    """
    Node: asks the Brain for the next action.

    The Brain gets the task, the screen description, what was done and
    read so far, and the last error, so it can try something different
    after a failure. The error is cleared once the Brain has seen it.
    If the screen could not be described, no decision is made, because
    it would rest on an outdated screen. If the run already used all of
    its iterations, it is marked FAILED without asking the Brain.

    Args:
        state: The current loop state, holding the screen description.

    Returns:
        The updated state. On success, `next_action` holds the decision,
        `iteration` is increased and `error` is cleared. On a failed
        attempt, `error` describes what went wrong.

    Raises:
        LoopError: If there is no screen description to decide from.
    """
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
            last_error=state.error,
        )
    except DecisionError as error:
        return state.model_copy(
            update={"next_action": None, "error": f"decide failed: {error}"}
        )

    return state.model_copy(
        update={
            "next_action": action,
            "iteration": state.iteration + 1,
            "error": None,
        }
    )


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


def verify_step(state: LoopState) -> LoopState:
    """
    Node: checks that the last action had a visible effect on the screen.

    Waits until the screen is stable, then compares it with the screenshot
    taken before the action. Only the steps that send input (click, type_text,
    navigate, press_key) are verified. If the action already failed,
    or the step type sends no input, the state is returned as it is.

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
    if step.step_type not in _VERIFIED_STEP_TYPES:
        return state
    if state.screenshot_path is None:
        raise LoopError("Cannot verify a step without a 'before' screenshot.")

    after_path, _stable = wait_until_stable(f"step_{state.step_index:02d}_after")
    change = screen_change_fraction(state.screenshot_path, after_path)

    update: dict = {
        "previous_screenshot_path": state.screenshot_path,
        "screenshot_path": after_path,
    }
    if change <= LOOP_MIN_SCREEN_CHANGE:
        update["error"] = f"{step.step_type.value} had no visible effect on the screen."
    return state.model_copy(update=update)


def advance_or_retry(state: LoopState) -> LoopState:
    """
    Node: moves the loop forward after a step, or counts a failed attempt.

    If the last attempt went well, the loop moves to the next step and
    the retry counter is reset. After the last step, the run is DONE.
    If it failed, the retry counter goes up, and once it reaches
    LOOP_MAX_STEP_RETRIES the whole run is marked FAILED.

    When the run is DONE, step_index points one past the last step.

    Args:
        state: The current loop state, after the verify node.

    Returns:
        The updated state.

    Raises:
        LoopError: If there is no plan.
    """
    if state.plan is None:
        raise LoopError("The loop has no plan to execute.")

    if state.error is not None:
        retries = state.retries + 1
        if retries >= LOOP_MAX_STEP_RETRIES:
            message = (
                f"Step {state.step_index + 1} failed after {retries} attempts. "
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

    next_index = state.step_index + 1
    finished = next_index >= len(state.plan.steps)
    return state.model_copy(
        update={
            "step_index": next_index,
            "retries": 0,
            "status": LoopStatus.DONE if finished else LoopStatus.RUNNING,
        }
    )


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


def route_step(state: LoopState) -> str:
    """
    Router: picks the node that handles the current plan step.

    Steps that send input go to the act and verify nodes. Reading the
    screen and speaking have their own nodes, since they send no input
    and so cannot be verified by comparing screenshots.

    Args:
        state: The current loop state.

    Returns:
        "read" for read_screen steps, "speak" for speak steps, and
        "act" for every other step.

    Raises:
        LoopError: If there is no plan, or the step index is outside it.
    """
    step_type = _current_step(state).step_type
    if step_type == StepType.READ_SCREEN:
        return "read"
    if step_type == StepType.SPEAK:
        return "speak"
    return "act"


def plan_task(state: LoopState) -> LoopState:
    """
    Node: asks the Brain for the action plan of the task.

    A plan with no steps cannot be executed, so the run is marked
    FAILED right away. Errors from the Brain request itself are not
    caught: nothing in the loop could retry them meaningfully.

    Args:
        state: The current loop state, holding the raw task.

    Returns:
        The updated state, with `plan` populated, or marked FAILED if
        the plan has no steps.
    """
    output = planning_graph.build_graph().invoke(AgentState(task=state.task))
    plan = output["plan"]

    if not plan.steps:
        return state.model_copy(
            update={
                "plan": plan,
                "status": LoopStatus.FAILED,
                "error": "The Brain returned a plan with no steps.",
            }
        )
    return state.model_copy(update={"plan": plan})


def build_graph():
    """
    Assembles and compiles the perception-action loop graph.

    Each iteration observes the screen, asks the Eyes to describe it,
    and asks the Brain for the next action. The decision is routed to
    the act and verify nodes (input), the read node, or the finish
    node. Every branch ends in the progress node, which counts failed
    attempts. The run ends when it is DONE or FAILED.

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

    decision_routes = {
        "act": "act_on_step",
        "read": "read_screen_step",
        "finish": "finish_step",
        "progress": "record_progress",
    }
    progress_routes = {"observe": "observe_screen", "end": END}
    graph.set_entry_point("observe_screen")
    graph.add_edge("observe_screen", "describe_screen_step")
    graph.add_edge("describe_screen_step", "decide_step")
    graph.add_conditional_edges("decide_step", route_decision, decision_routes)  # type: ignore
    graph.add_edge("act_on_step", "verify_step")
    graph.add_edge("verify_step", "record_progress")
    graph.add_edge("read_screen_step", "record_progress")
    graph.add_edge("finish_step", "record_progress")
    graph.add_conditional_edges(
        "record_progress", route_after_progress, progress_routes  # type: ignore
    )
    return graph.compile()


def run_loop(task: str) -> LoopState:
    """
    Runs the whole agent loop for a task.

    Args:
        task: The raw text task from the user.

    Returns:
        The final loop state. Check `status` to see whether the run is
        DONE or FAILED, and `error` for the reason if it failed.

    Raises:
        GraphRecursionError: If the run exceeds LOOP_RECURSION_LIMIT steps.
    """
    output = build_graph().invoke(
        LoopState(task=task),
        {"recursion_limit": LOOP_RECURSION_LIMIT},
    )
    return LoopState.model_validate(output)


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


def speak_answer(state: LoopState) -> LoopState:
    """
    Node: composes the final answer from the observations and says it.

    The Brain writes the answer from the task and everything the Eyes
    read during the run. A failed composition does not raise: it is
    recorded in `error` so the router can decide whether to retry.

    Args:
        state: The current loop state, holding the observations.

    Returns:
        The updated state. On success, `answer` holds the spoken text, a
        record is appended to `history`, and `error` is cleared. On a
        failed attempt, `error` describes what went wrong.

    Raises:
        LoopError: If the state is inconsistent (no plan, bad index, or
            the step is not a speak step).
    """
    step = _current_step(state)
    if step.step_type != StepType.SPEAK:
        raise LoopError(f"Step type '{step.step_type.value}' cannot be spoken.")

    try:
        answer = compose_answer_text(state.task, state.observations)
    except AnswerError as error:
        return state.model_copy(update={"error": f"speak failed: {error}"})

    say(answer)
    record = ActionResult(
        step_type=step.step_type,
        summary=f"Said: {answer}",
    )
    return state.model_copy(
        update={
            "answer": answer,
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
        answer = compose_answer_text(state.task, state.observations)
    except AnswerError as error:
        return state.model_copy(update={"error": f"finish failed: {error}"})

    say(answer)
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
        be described, the Brain failed, or the run ran out of
        iterations), "finish" for a finish decision, "read" for
        read_screen, and "act" for every other decision.
    """
    action = state.next_action
    if action is None:
        return "progress"
    if action.decision == DecisionType.FINISH:
        return "finish"
    if action.decision == DecisionType.READ_SCREEN:
        return "read"
    return "act"
