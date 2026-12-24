"""
LangGraph graph definition for the vision-based element-locating step.

Builds a minimal graph with a single Node that locates a described UI element
within a screenshot using a vision-capable LLM, returning its pixel coordinates.
"""

import base64
import logging
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from openai import InternalServerError, OpenAI, OpenAIError, RateLimitError
from openai.types.chat import ChatCompletion
from PIL import Image
from pydantic import ValidationError

from agent.eyes.vision_schemas import VisionState, VisualTarget
from agent.settings import (
    EYES_BASE_URL,
    EYES_MAX_COMPLETION_TOKENS,
    EYES_MAX_RATE_LIMIT_WAIT_SECONDS,
    EYES_MODEL,
    EYES_RAW_REPLY_EXCERPT_CHARS,
    EYES_REQUEST_TIMEOUT_SECONDS,
    EYES_SERVER_ERROR_BACKOFF_SECONDS,
)

load_dotenv()

_SYSTEM_PROMPT = (
    "You are the vision module of a desktop automation agent. Given a "
    "screenshot and a plain-language description of a UI element, "
    "locate that element in the image.\n\n"
    "Return coordinates on a normalized 0-1000 scale for both axes, "
    "where (0, 0) is the top-left corner and (1000, 1000) is the "
    "bottom-right corner of the image, regardless of its actual pixel "
    "dimensions. Point to the visual center of the element.\n\n"
    "Reply with ONLY a JSON object, no other text, in this shape: "
    '{"found": true, "x": 500, "y": 500, "reasoning": "..."}. '
    "In 'reasoning', briefly describe what you see at that location. "
    "If the described element is not visible anywhere in the "
    'screenshot, reply with {"found": false, "x": null, "y": null, '
    '"reasoning": "..."} and explain what you see instead.'
)

_FOUND_PATTERN = re.compile(r'"?found"?\s*[:=]\s*(true|false)', re.IGNORECASE)
_COORDINATE_PATTERN = r'(?<![A-Za-z0-9_])"?{axis}"?\s*[:=]\s*(-?\d+(?:\.\d+)?)'

logger = logging.getLogger(__name__)

_RETRY_DELAY_PATTERN = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


class VisionError(Exception):
    """Raised when the vision model call fails or returns no usable reply."""


def _get_client() -> OpenAI:
    """
    Creates the OpenAI-compatible client pointed at the Eyes provider.

    Automatic retries are disabled so that failures surface immediately;
    retry and fallback policy belongs to the caller, not the client.

    Returns:
        An OpenAI client configured for the Google API.

    Raises:
        ValueError: If the GOOGLE_API_KEY environment variable is not set.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set. Add it to your .env file.")

    return OpenAI(
        base_url=EYES_BASE_URL,
        api_key=api_key,
        timeout=EYES_REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )


def _normalized_to_pixels(
    norm_x: int, norm_y: int, width: int, height: int
) -> tuple[int, int]:
    """
    Converts the model's 0-1000 normalized coordinates to real pixel coordinates.

    Args:
        norm_x: X coordinate on a 0-1000 scale.
        norm_y: Y coordinate on a 0-1000 scale.
        width: Actual width of the source image, in pixels.
        height: Actual height of the source image, in pixels.

    Returns:
        The (x, y) pixel coordinates within the original image.
    """
    pixel_x = round((norm_x / 1000) * width)
    pixel_y = round((norm_y / 1000) * height)
    return pixel_x, pixel_y


def _image_to_data_uri(image_path: str) -> str:
    """
    Reads an image file and encodes it as a base64 data URI.

    Args:
        image_path: Filesystem path to the image file.

    Returns:
        A data URI string (e.g. "data:image/png;base64,...") suitable
        for passing as image_url in a multimodal message.

    Raises:
        ValueError: If the image format cannot be determined.
    """
    with Image.open(image_path) as img:
        image_format = img.format

    if image_format is None:
        raise ValueError(f"Could not determine image format for: {image_path}")

    mime_type = f"image/{image_format.lower()}"

    with open(image_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


def _request_reply(client: OpenAI, data_uri: str, target_description: str) -> str:
    """
    Sends the screenshot and target description to the vision model.

    Args:
        client: The OpenAI-compatible client pointed at the Eyes provider.
        data_uri: The screenshot encoded as a base64 data URI.
        target_description: Plain-language description of the element.

    Returns:
        The model's raw text reply.

    Raises:
        VisionError: If the request fails, the response has no choices
            (some providers return HTTP 200 with an error body), or the
            reply text is empty.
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
                        {"type": "text", "text": target_description},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                },
            ],
        )
    except OpenAIError as error:
        raise VisionError(f"Vision request failed: {error}") from error

    if not response.choices:
        raise VisionError(f"Vision response contained no choices: {response}")

    choice = response.choices[0]
    content = choice.message.content
    if not content or not content.strip():
        raise VisionError(
            f"Vision model returned an empty reply "
            f"(finish_reason={choice.finish_reason})."
        )
    return content


def _salvage_target(raw_reply: str) -> VisualTarget | None:
    """
    Extracts a found element's coordinates from a reply that is not valid JSON.

    Only a reply that says the element was found and has both
    coordinates inside the 0-1000 scale is accepted, so a guess never
    becomes a click at wrong coordinates.

    Args:
        raw_reply: The model's raw text reply.

    Returns:
        The VisualTarget, or None if the reply cannot be trusted.
    """
    found = _FOUND_PATTERN.search(raw_reply)
    x_match = re.search(_COORDINATE_PATTERN.format(axis="x"), raw_reply)
    y_match = re.search(_COORDINATE_PATTERN.format(axis="y"), raw_reply)
    if not (found and x_match and y_match) or found.group(1).lower() != "true":
        return None

    x, y = round(float(x_match.group(1))), round(float(y_match.group(1)))
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return VisualTarget(
        found=True, x=x, y=y, reasoning="(recovered from a malformed reply)"
    )


def _parse_target(raw_reply: str) -> VisualTarget:
    """
    Extracts and validates the JSON object in the model's raw reply.

    The match runs from the first "{" to the last "}", so the reply
    must not contain stray braces outside the JSON object.

    Args:
        raw_reply: The model's raw text reply.

    Returns:
        The validated VisualTarget, still in the model's 0-1000
        normalized coordinates.

    Raises:
        VisionError: If no JSON object is found, or it does not match
            the VisualTarget schema. The message includes the start of
            the raw reply, to show how the model broke the format.
    """
    excerpt = raw_reply[:EYES_RAW_REPLY_EXCERPT_CHARS]
    match = re.search(r"\{.*\}", raw_reply, re.DOTALL)
    if match is None:
        raise VisionError(f"No JSON object in vision reply: {excerpt!r}")

    try:
        return VisualTarget.model_validate_json(match.group(0))
    except ValidationError as error:
        salvaged = _salvage_target(raw_reply)
        if salvaged is not None:
            return salvaged
        raise VisionError(f"Vision reply failed validation: {excerpt!r}") from error


def locate_element(state: VisionState) -> VisionState:
    """
    Node: locates a described UI element within a screenshot.

    Args:
        state: The current graph state, containing the screenshot path
            and the target description.

    Returns:
        The updated state, with `result` populated. Coordinates in the
        result are converted to real pixel space before being returned.

    Raises:
        VisionError: If the vision request fails or its reply is unusable.
    """
    with Image.open(state.image_path) as img:
        width, height = img.size

    data_uri = _image_to_data_uri(state.image_path)
    raw_reply = _request_reply(_get_client(), data_uri, state.target_description)
    result = _parse_target(raw_reply)

    if result.found and result.x is not None and result.y is not None:
        pixel_x, pixel_y = _normalized_to_pixels(result.x, result.y, width, height)
        result = VisualTarget(
            found=True, x=pixel_x, y=pixel_y, reasoning=result.reasoning
        )

    return VisionState(
        image_path=state.image_path,
        target_description=state.target_description,
        result=result,
    )


def _create_respecting_rate_limit(client: OpenAI, **request: Any) -> ChatCompletion:
    """
    Sends a chat request, waiting once if the provider asks to slow down.

    Args:
        client: The OpenAI-compatible client of the Eyes provider.
        **request: The arguments of the chat completion request.

    Returns:
        The provider's response.

    Raises:
        OpenAIError: If the request fails, the requested wait is missing
            or too long, or the second attempt fails too.
    """
    try:
        return client.chat.completions.create(**request)
    except RateLimitError as error:
        match = _RETRY_DELAY_PATTERN.search(str(error))
        if match is None or float(match.group(1)) > EYES_MAX_RATE_LIMIT_WAIT_SECONDS:
            raise
        delay = float(match.group(1)) + 1
        logger.info("Rate limit reached, waiting %.0f s...", delay)
        time.sleep(delay)
        return client.chat.completions.create(**request)


def _create_completion(client: OpenAI, **request: Any) -> ChatCompletion:
    """
    Sends a chat request, backing off while the provider has server errors.

    Args:
        client: The OpenAI-compatible client of the Eyes provider.
        **request: The arguments of the chat completion request.

    Returns:
        The provider's response.

    Raises:
        OpenAIError: If the request fails for another reason, or the
            server errors outlast every wait.
    """
    for delay in EYES_SERVER_ERROR_BACKOFF_SECONDS:
        try:
            return _create_respecting_rate_limit(client, **request)
        except InternalServerError:
            logger.info("The vision provider is busy, waiting %.0f s...", delay)
            time.sleep(delay)
    return _create_respecting_rate_limit(client, **request)


def build_graph():
    """
    Assembles and compiles the element-location graph.

    Returns:
        A compiled LangGraph graph ready to be invoked with a VisionState
        (or a dict with "image_path" and "target_description" keys).
    """
    graph = StateGraph(VisionState)
    graph.add_node("locate_element", locate_element)
    graph.add_edge(START, "locate_element")
    graph.add_edge("locate_element", END)
    return graph.compile()
