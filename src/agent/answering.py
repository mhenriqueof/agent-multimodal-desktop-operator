"""
Composition of the agent's final answer.

Turns the user's task and the text read from the screen into a short
answer suitable for being spoken, using a Groq-hosted LLM.
"""

import os

from dotenv import load_dotenv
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
    "- LANGUAGE: write the answer in the language of the task, even if "
    "the information is in another language. A task in Portuguese gets "
    "an answer in Portuguese.\n"
    "- Write one or two complete, natural sentences in plain text, with "
    "no markdown, lists or special dash characters, because the answer "
    "will be spoken aloud.\n"
    "- The information may include items that do not match what the "
    "task asks for (for example fans, coolers or accessories when the "
    "task asks for graphics cards). Ignore them.\n"
    "- You only know the items that were read, not everything the "
    "store sells. When the task asks for the cheapest, best or most of "
    "something, say that it is the best among the items you saw "
    "(for example 'among the results I could see'), written in the "
    "language of the task. Never claim it is the best overall.\n"
    "- Mention a product by its brand and model, not by its full "
    "listing title, and keep any condition that is shown, such as "
    "Renewed or Used.\n"
    "- Give prices exactly as they appear, including the currency.\n"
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

    return ChatGroq(model=BRAIN_MODEL, api_key=SecretStr(api_key), temperature=0)


def compose_answer_text(task: str, observations: list[str]) -> str:
    """
    Writes the final answer to a task from what was read on the screen.

    Args:
        task: The raw text task received from the user.
        observations: The texts the Eyes read during the run, in order.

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

    response = _get_llm().invoke(
        [
            ("system", _SYSTEM_PROMPT),
            ("human", f"Task: {task}\n\nWhat was read from the screen:\n{readings}"),
        ]
    )

    content = response.content
    if not isinstance(content, str) or not content.strip():
        raise AnswerError("The model returned an empty answer.")
    return content.strip()
