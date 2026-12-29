"""Central configuration constants for the agent."""


# --- Data (created at runtime, gitignored) ---

DATA_DIRECTORY = "data"


# --- Brain (LLM) ---

BRAIN_MODEL = "openai/gpt-oss-120b"
BRAIN_MAX_TOOL_CALL_ATTEMPTS = 2
BRAIN_TOOL_NAME_HINT = (
    "\n\nCall the tool named NextAction exactly. The action you chose "
    "goes in its 'decision' field, never in the tool name."
)


# --- Eyes (vision model) ---

EYES_MODEL = "gemini-3.5-flash-lite"
EYES_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
EYES_REQUEST_TIMEOUT_SECONDS = 120.0
EYES_MAX_COMPLETION_TOKENS = 6000
EYES_SCREEN_DESCRIPTION_QUESTION = (
    "Describe this screen in plain text, in at most eight short lines, "
    "for an agent that must decide its next action. Say what is open "
    "(for example only the desktop, a web page, a folder window), the "
    "text shown in the address bar if there is one, and the main "
    "visible elements such as search boxes, buttons, links and results, "
    "with where each one is (top, middle, bottom, left, right). Mention "
    "any pop-up, banner or dialog covering the page, and which field "
    "seems to have focus. Say clearly if a CAPTCHA or any human "
    "verification is shown (an 'I am not a robot' box, an image puzzle, "
    "a security check). Always mention a 'Sort by' control if visible. "
    "Always mention page numbers or a 'Next' page button if visible. "
    "Do not guess what is not visible."
)
EYES_RAW_REPLY_EXCERPT_CHARS = 300
EYES_MAX_RATE_LIMIT_WAIT_SECONDS = 65.0
EYES_SERVER_ERROR_BACKOFF_SECONDS = (4.0, 8.0, 16.0)


# --- Hands (PyAutoGUI input) ---

ACTIONS_MOVE_DURATION_SECONDS = 0.3
ACTIONS_PAUSE_SECONDS = 0.5
ACTIONS_CLIPBOARD_DELAY_SECONDS = 0.1
ACTIONS_PASTE_SETTLE_SECONDS = 0.3
ACTIONS_ALLOWED_KEYS = frozenset({"enter", "tab", "esc", "pagedown", "pageup"})
ACTIONS_ALLOWED_SHORTCUTS = {
    "copy": ("ctrl", "c"),
    "paste": ("ctrl", "v"),
    "select_all": ("ctrl", "a"),
    "close_window": ("alt", "f4"),
    "new_tab": ("ctrl", "t"),
    "close_tab": ("ctrl", "w"),
    "back": ("alt", "left"),
}
ACTIONS_WAIT_SECONDS = 8.0


# --- Screen capture and comparison ---

SCREEN_COMPARE_SIZE = (480, 270)
SCREEN_COMPARE_PIXEL_TOLERANCE = 25
SCREEN_STABLE_MAX_CHANGE = 0.001
SCREEN_STABLE_INTERVAL_SECONDS = 0.5
SCREEN_STABLE_TIMEOUT_SECONDS = 10.0


# --- Loop ---

LOOP_SCREENSHOT_DIR = f"{DATA_DIRECTORY}/screenshots"
LOOP_MAX_STEP_RETRIES = 2
LOOP_MIN_SCREEN_CHANGE = 0.001
LOOP_RECURSION_LIMIT = 200
LOOP_MAX_ITERATIONS = 25
LOOP_LOG_DESCRIPTION_CHARS = 120
LOOP_REPEAT_WARNING_COUNT = 2
LOOP_REPEAT_FAIL_COUNT = 4
LOOP_REPEAT_EXEMPT_KEYS = frozenset({"pagedown", "pageup"})
LOOP_CAPTCHA_KEYWORDS = frozenset(
    {
        "captcha",
        "not a robot",
        "não sou um robô",
        "human verification",
        "verify you are human",
        "security check",
    }
)
LOOP_CLOSE_WORDS = frozenset(
    {
        "close", "closes", "closing", "quit", "exit", "shut",
        "fechar", "fecha", "feche", "fechando", "encerrar", "encerre",
        "sair", "saia",
    }
)  # fmt: skip
LOOP_RISKY_WORDS = frozenset(
    {
        "buy", "purchase", "pay", "checkout", "delete", "remove", "uninstall",
        "send", "submit",
        "comprar", "compre", "pagar", "pague", "finalizar", "excluir", "exclua",
        "apagar", "apague", "remover", "remova", "desinstalar", "enviar", "envie",
    }
)  # fmt: skip
LOOP_SETTLE_SECONDS = 1.5
LOOP_SORT_WORDS = frozenset({"cheapest", "lowest", "barato", "barata"})


# --- Long-term memory ---

MEMORY_FILE_PATH = f"{DATA_DIRECTORY}/memory.json"
MEMORY_FORMAT_VERSION = 1
MEMORY_MAX_FACTS = 50
MEMORY_MAX_FACT_CHARS = 200
MEMORY_SECRET_PATTERN = (
    r"(?i)(password|passwd|senha|token|secret|api[_ -]?key|cvv|"
    r"credit card|cart[aã]o|\bcpf\b|sk-[a-z0-9]|[a-z0-9]{32,})"
)


# --- Language detection ---

LANGUAGE_PORTUGUESE_LETTERS = frozenset("ãõçáéíóúâêôà")
LANGUAGE_PORTUGUESE_WORDS = frozenset(
    {
        "o", "de", "da", "para", "pelo", "pela", "na", "nas", "um", "uma",
        "que", "meu", "minha", "abra", "abrir", "pesquise", "pesquisar",
        "procure", "encontre", "qual", "quais", "quem", "quanto", "quantos",
        "sobre", "mais", "barato", "preco", "onde", "como", "quero", "sair",
    }
)  # fmt: skip
LANGUAGE_ENGLISH_WORDS = frozenset(
    {
        "the", "of", "for", "and", "to", "is", "what", "who", "which", "how",
        "open", "search", "find", "folder", "on", "in", "my", "cheapest",
        "price", "score",
    }
)  # fmt: skip


# --- Speech output (text-to-speech) ---

SPEECH_VOICES = {
    "pt": "pt-BR-FranciscaNeural",
    "en": "en-US-AriaNeural",
}
SPEECH_SYNTHESIS_TIMEOUT_SECONDS = 20.0
SPEECH_AUDIO_FILE_NAME = "speech.mp3"


# --- Listening (hotkey, recording, transcription) ---

LISTENING_HOTKEY_VIRTUAL_KEY = 0x4D
LISTENING_HOTKEY_POLL_SECONDS = 0.05
LISTENING_HOTKEY_START_TIMEOUT_SECONDS = 2.0
LISTENING_SAMPLE_RATE = 16000
LISTENING_MAX_RECORDING_SECONDS = 30.0
LISTENING_TRANSCRIPTION_MODEL = "whisper-large-v3-turbo"
LISTENING_TRANSCRIPTION_TIMEOUT_SECONDS = 20.0
LISTENING_RECORDING_PROMPT = "Listening... press Ctrl+Alt+M again to stop."
LISTENING_CONFIRM_PROMPT = "Press Ctrl+Alt+M when you are done..."
LISTENING_CONFIRM_SPOKEN = {
    "pt": "Quando terminar, pressione Control Alt M.",
    "en": "When you are done, press Control Alt M.",
}
USER_WAIT_TIMEOUT_SECONDS = 300.0
LISTENING_APPROVE_PROMPT = "Press Ctrl+Alt+M to approve, or wait to cancel..."
LISTENING_APPROVE_SPOKEN = {
    "pt": "Pressione Control Alt M para aprovar.",
    "en": "Press Control Alt M to approve.",
}
APPROVAL_TIMEOUT_SECONDS = 30.0


# --- Logging ---

LOGGING_DIRECTORY = f"{DATA_DIRECTORY}/logs"
LOGGING_FILE_NAME = "agent.log"
LOGGING_FILE_MAX_BYTES = 2_000_000
LOGGING_FILE_BACKUP_COUNT = 3
LOGGING_LEVEL = "INFO"
LOGGING_NOISY_LOGGERS = ("httpx", "httpx2", "httpcore")
LOGGING_NOISY_LEVEL = "WARNING"


# --- Task input ---

TASK_INPUT_POLL_SECONDS = 0.1
TASK_INPUT_PROMPT = (
    "Type a task and press Enter, or press Ctrl+Alt+M to speak. Say 'exit' to quit."
)
TASK_INPUT_EXIT_COMMANDS = frozenset({"exit", "quit", "sair"})
TASK_INPUT_FAREWELLS = {"pt": "Se cuida!", "en": "Take care!"}
