"""
Central configuration constants for the agent.

Non-secret values that control application behavior (model choices,
default parameters) live here so they're easy to find and change
without touching business logic.
"""

BRAIN_MODEL = "openai/gpt-oss-120b"
EYES_MODEL = "gemini-2.5-flash"
