"""
Central configuration constants for the agent.

Non-secret values that control application behavior (model choices,
default parameters) live here so they're easy to find and change
without touching business logic.
"""

BRAIN_MODEL = "openai/gpt-oss-120b"
EYES_MODEL = "dots-studio/dots-3-note-preview:free"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
EYES_REQUEST_TIMEOUT_SECONDS = 120.0
EYES_MAX_COMPLETION_TOKENS = 6000

ACTIONS_MOVE_DURATION_SECONDS = 0.3
ACTIONS_PAUSE_SECONDS = 0.5
ACTIONS_CLIPBOARD_DELAY_SECONDS = 0.1
ACTIONS_PASTE_SETTLE_SECONDS = 0.3
ACTIONS_ADDRESS_BAR_DELAY_SECONDS = 0.5
ACTIONS_ALLOWED_KEYS = frozenset({"enter", "tab", "esc", "pagedown", "pageup"})

LOOP_MAX_STEP_RETRIES = 3
LOOP_SCREENSHOT_DIR = "screenshots"
SCREEN_COMPARE_SIZE = (480, 270)
SCREEN_COMPARE_PIXEL_TOLERANCE = 25
SCREEN_STABLE_MAX_CHANGE = 0.001
SCREEN_STABLE_INTERVAL_SECONDS = 0.5
SCREEN_STABLE_TIMEOUT_SECONDS = 10.0
LOOP_MIN_SCREEN_CHANGE = 0.001
LOOP_RECURSION_LIMIT = 200
