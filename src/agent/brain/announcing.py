"""
Composition of the agent's opening announcement.

Turns the user's task into one short spoken sentence that says what the
agent is about to do, using a Groq-hosted LLM.
"""

import os

from dotenv import load_dotenv
from groq import APIError
from langchain_groq import ChatGroq
from pydantic import SecretStr

from agent.settings import BRAIN_MODEL

load_dotenv()

_SYSTEM_PROMPT = (
    "You are a voice assistant that operates the user's computer. The "
    "user just gave you a task and you are about to start it. Reply "
    "with ONE short, warm sentence, in the first person, saying what "
    "you are going to do for them.\n\n"
    "Rules:\n"
    "- Write in the language of the task.\n"
    "- State only your intention. You have not seen the screen yet, so "
    "never mention steps, clicks, places or results.\n"
    "- Use plain text with no markdown, because it will be spoken aloud."
)


class AnnouncementError(Exception):
    """Raised when the announcement cannot be written."""


def compose_announcement(task: str) -> str:
    """
    Writes the sentence that says what the agent is about to do.

    Args:
        task: The raw text task received from the user.

    Returns:
        One short plain-text sentence, without surrounding whitespace.

    Raises:
        AnnouncementError: If the request fails or the reply is empty.
        ValueError: If the GROQ_API_KEY environment variable is not set.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")

    llm = ChatGroq(
        model=BRAIN_MODEL,
        api_key=SecretStr(api_key),
        temperature=0,
        reasoning_effort="low",
    )
    try:
        response = llm.invoke([("system", _SYSTEM_PROMPT), ("human", task)])
    except APIError as error:
        raise AnnouncementError(f"The announcement failed: {error}") from error

    content = response.content
    if not isinstance(content, str) or not content.strip():
        raise AnnouncementError("The model returned an empty announcement.")
    return content.strip()
