"""
LangGraph graph definition for the Brain module.

Builds a minimal graph with a single Node that turns a raw text task
into a structured ActionPlan using a Groq-hosted LLM.
"""

import os

from dotenv import load_dotenv
from langchain_core.runnables import Runnable
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from pydantic import SecretStr

from agent.planning_schemas import ActionPlan, AgentState
from agent.settings import BRAIN_MODEL

load_dotenv()

_SYSTEM_PROMPT = (
    "You are the planning module of a desktop automation agent. The "
    "agent controls the computer by looking at screenshots and moving "
    "the real mouse/keyboard (PyAutoGUI) - it has NO access to a "
    "browser's DOM, HTML, or CSS selectors. It must work the way a "
    "person would, using the visible buttons and fields of websites, "
    "with no tricks. Given a user's task, break it down into a clear, "
    "ordered sequence of executable steps using only the allowed step "
    "types.\n\n"
    "What each step type does, and what 'target' must hold:\n"
    "- navigate: uses the browser's address bar, which accepts either a "
    "web address or plain search terms. If the task names a site, target "
    "= the real address of the main page of that site (e.g. "
    "https://www.wikipedia.org). If it names none and needs information "
    "from the web, target = a few plain search terms, and the browser "
    "searches with its default engine. Never put sorting or filters in a "
    "URL: use the page's own search box and buttons.\n"
    "- click: clicks an element that a vision step finds on the "
    "screenshot. target = a short plain-language visual description of "
    "the element (e.g. 'the search bar at the top of the page').\n"
    "- type_text: types text into the field that currently has focus. "
    "target = the exact text to type, NOT a description of a field. "
    "Click the field first so that it has focus.\n"
    "- press_key: presses one key. target = the key name, one of: "
    "enter, tab, esc, pagedown, pageup. Press enter to submit typed "
    "text, like a person would. Press pagedown to scroll down.\n"
    "- read_screen: reads information from the current screen. "
    "target = the question to answer from what is visible, specific "
    "and self-contained (e.g. 'the score shown next to the movie "
    "title', 'the first three search results with their sources'). "
    "Only what is visible on screen can be read.\n"
    "- speak: gives the final answer to the user. Leave target empty: "
    "the answer is written afterwards from everything that was read, "
    "so never write the answer yourself.\n\n"
    "If the task asks for information, the plan must read it with a "
    "read_screen step and must end with a speak step.\n\n"
    "If the task needs comparing options (the cheapest, the best, the "
    "most recent...), read SEVERAL candidates, not only the first one, "
    "and ask for the details needed to compare them. Pages also "
    "contain items unrelated to the task, and the final answer is "
    "chosen afterwards from everything that was read. If the "
    "information needed may not fit on one screen, press pagedown "
    "once and read again. Do not rely on sorting or filtering the "
    "page.\n\n"
    "Never use CSS selectors, XPath, HTML tags, or element IDs."
)


def _get_llm() -> Runnable:
    """
    Creates the Groq-backed LLM configured for structured output.

    Returns:
        A ChatGroq instance bound to the ActionPlan schema, so its
        responses are parsed and validated as ActionPlan instances.

    Raises:
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

    llm = ChatGroq(model=BRAIN_MODEL, api_key=SecretStr(api_key), temperature=0)
    return llm.with_structured_output(ActionPlan)


def create_action_plan(state: AgentState) -> AgentState:
    """
    Node: generates a structured ActionPlan from the task in State.

    Args:
        state: The current graph state, containing the raw user task.

    Returns:
        The updated state, with `plan` populated.
    """
    structured_llm = _get_llm()
    plan = structured_llm.invoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", state.task),
        ]
    )
    return AgentState(task=state.task, plan=plan)


def build_graph():
    """
    Assembles and compiles the action-planning graph.

    Returns:
        A compiled LangGraph graph ready to be invoked with an
        AgentState (or a dict with a "task" key).
    """
    graph = StateGraph(AgentState)
    graph.add_node("create_action_plan", create_action_plan)
    graph.set_entry_point("create_action_plan")
    graph.add_edge("create_action_plan", END)
    return graph.compile()
