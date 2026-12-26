"""
Composition of the agent's final answer.

Turns the user's task and the text read from the screen into a short
answer suitable for being spoken, using a Groq-hosted LLM.
"""

import os

from dotenv import load_dotenv
from groq import APIConnectionError, InternalServerError, RateLimitError
from langchain_groq import ChatGroq
from pydantic import SecretStr

from agent.settings import BRAIN_MODEL

load_dotenv()

_SYSTEM_PROMPT = (
    "You are the answering module of a desktop automation agent. The "
    "agent has finished working on the user's task and has read some "
    "information from the screen. Using ONLY that information, write "
    "the final answer to the task.\n\n"
    "Rules:\n"
    "- You are the one who did the actions, so speak in the first "
    "person (for example 'I opened the folder')\n"
    "- You are the assistant who did the actions, talking to the "
    "person who asked. Sound natural, as in a spoken conversation: you "
    "may say what you did (such as 'I opened the folder') or how things "
    "are now (such as 'The folder is open'), without adding anything you "
    "did not do or see. Do not say 'for you' or its equivalent, because "
    "you already said it when you started.\n"
    "- First decide what the task asks for. If it only asks for an "
    "action (such as opening something), the answer is a short "
    "confirmation of what the agent did, based on the actions, in one "
    "sentence. In that case NEVER repeat or list what was read from "
    "the screen, even if it is long, because it was only used to "
    "navigate. Do not say that you could not find information. Use "
    "the final screen to judge whether the action worked: if it shows "
    "the expected result, confirm it, and if it clearly shows "
    "otherwise, say so.\n"
    "- LANGUAGE: write the answer in the language of the task, even if "
    "the information is in another language. A task in Portuguese gets "
    "an answer in Portuguese.\n"
    "- Write one or two complete, natural sentences in plain text, with "
    "no markdown, lists or special dash characters, because the answer "
    "will be spoken aloud.\n"
    "- The information can include things unrelated to the task, such "
    "as ads, menus or other items. Ignore whatever does not help "
    "answer it.\n"
    "- Refer to things by their common name, not by a full page or "
    "listing title, and keep qualifiers that change the meaning, such "
    "as Renewed, Used, estimated, or the source of a figure.\n"
    "- Each piece of information may end with a note about where it "
    "appeared on the screen. When the source matters, say it briefly "
    "(for example that it came from a summary box or from a named "
    "site). If the date or version in the note does not match what "
    "the task asked for, say so. If the only source was a summary box "
    "or a snippet, say briefly that the value comes from there.\n"
    "- You only know what was read, not everything that exists. When "
    "the task asks for the best of something, say it is the best among "
    "what you saw. If the information is partial or contradictory, say "
    "so. Never claim more than what was read.\n"
    "- If the information does not contain what the task asks for, "
    "say that you could not find it. Never invent anything."
)


class AnswerError(Exception):
    """Raised when the model returns no usable answer."""


def _get_llm() -> ChatGroq:
    """
    Creates the Groq-backed LLM used to write the final answer.

    Returns:
        A ChatGroq instance returning plain text.

    Raises:
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

    return ChatGroq(model=BRAIN_MODEL, api_key=SecretStr(api_key), temperature=0)  # type: ignore


def compose_answer_text(
    task: str,
    observations: list[str],
    actions: list[str],
    final_screen: str | None = None,
) -> str:
    """
    Writes the final answer to a task from what was read and what was done.

    Args:
        task: The raw text task received from the user.
        observations: The texts the Eyes read during the run, in order.
        actions: Short lines describing the actions that succeeded, in
            order.
        final_screen: Description of the screen when the run finished,
            used to judge whether the actions worked.

    Returns:
        A short plain-text answer, without surrounding whitespace.

    Raises:
        AnswerError: If the model returns an empty or non-text reply.
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    if observations:
        readings = "\n".join(
            f"{number}. {text}" for number, text in enumerate(observations, start=1)
        )
    else:
        readings = "(nothing was read from the screen)"

    if actions:
        done = "\n".join(
            f"{number}. {text}" for number, text in enumerate(actions, start=1)
        )
    else:
        done = "(no actions were done)"

    human_message = (
        f"Task: {task}\n\n"
        f"What the agent did:\n{done}\n\n"
        f"What was read from the screen:\n{readings}"
    )
    if final_screen:
        human_message += f"\n\nFinal screen:\n{final_screen}"
    try:
        response = _get_llm().invoke(
            [("system", _SYSTEM_PROMPT), ("human", human_message)]
        )
    except (APIConnectionError, InternalServerError, RateLimitError) as error:
        raise AnswerError(f"The answer request failed: {error}") from error

    content = response.content
    if not isinstance(content, str) or not content.strip():
        raise AnswerError("The model returned an empty answer.")
    return content.strip()
