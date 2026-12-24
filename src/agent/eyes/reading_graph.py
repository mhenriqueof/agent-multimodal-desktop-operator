"""
LangGraph graph definition for the vision-based screen reading step.

Builds a minimal graph with a single Node that answers a question about
what is shown in a screenshot, using a vision-capable LLM, and returns
the answer as plain text.
"""

from langgraph.graph import END, START, StateGraph
from openai import OpenAI, OpenAIError

from agent.eyes.reading_schemas import ReadingState
from agent.eyes.vision_graph import (
    VisionError,
    _create_completion,
    _get_client,
    _image_to_data_uri,
)
from agent.settings import EYES_MAX_COMPLETION_TOKENS, EYES_MODEL

_SYSTEM_PROMPT = (
    "You are the reading module of a desktop automation agent. Given a "
    "screenshot and a question about what is shown on it, answer the "
    "question using only what is visible in the image.\n\n"
    "Reply in plain text with no markdown formatting, as briefly as "
    "possible, with no preamble. "
    "Copy names, numbers, dates, scores and prices exactly as they "
    "appear on the screen, including units and currency symbols. After "
    "the answer, add a short note saying where on the screen it "
    "appears (for example a summary box, a search result from a named "
    "site, a product list) and the date or version it refers to, if "
    "visible. Do not guess: if the information is "
    "not visible, say so and describe what you see instead."
)


def _request_answer(client: OpenAI, data_uri: str, question: str) -> str:
    """
    Sends the screenshot and the question to the vision model.

    Args:
        client: The OpenAI-compatible client pointed at the Eyes provider.
        data_uri: The screenshot encoded as a base64 data URI.
        question: What to read from the screen.

    Returns:
        The model's text answer, without surrounding whitespace.

    Raises:
        VisionError: If the request fails, the response has no choices,
            or the reply text is empty.
    """
    try:
        response = _create_completion(
            client,
            model=EYES_MODEL,
            temperature=0,
            max_tokens=EYES_MAX_COMPLETION_TOKENS,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ],
        )
    except OpenAIError as error:
        raise VisionError(f"Reading request failed: {error}") from error

    if not response.choices:
        raise VisionError(f"Reading response contained no choices: {response}")

    choice = response.choices[0]
    content = choice.message.content
    if not content or not content.strip():
        raise VisionError(
            f"Reading model returned an empty reply "
            f"(finish_reason={choice.finish_reason})."
        )
    return content.strip()


def read_screen_text(state: ReadingState) -> ReadingState:
    """
    Node: reads text from a screenshot by answering a question about it.

    Args:
        state: The current graph state, containing the screenshot path
            and the question.

    Returns:
        The updated state, with `answer` populated.

    Raises:
        VisionError: If the vision request fails or its reply is empty.
    """
    data_uri = _image_to_data_uri(state.image_path)
    answer = _request_answer(_get_client(), data_uri, state.question)
    return ReadingState(
        image_path=state.image_path,
        question=state.question,
        answer=answer,
    )


def build_graph():
    """
    Assembles and compiles the screen-reading graph.

    Returns:
        A compiled LangGraph graph ready to be invoked with a
        ReadingState (or a dict with "image_path" and "question" keys).
    """
    graph = StateGraph(ReadingState)
    graph.add_node("read_screen_text", read_screen_text)
    graph.add_edge(START, "read_screen_text")
    graph.add_edge("read_screen_text", END)
    return graph.compile()
