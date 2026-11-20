"""
Output of the agent's spoken answers.

For now the answer is printed to the console. This is the single place
to replace with text-to-speech later, without touching the loop.
"""


def say(text: str) -> None:
    """
    Delivers an answer to the user.

    Args:
        text: The text to say.
    """
    print(text)
