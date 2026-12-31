# Multimodal Desktop Operator
An AI agent that takes a voice or text task, looks at the screen and operates the mouse and keyboard
on Windows to complete it. Built with LangGraph, PyAutoGUI, Whisper and free-tier GPT and Gemini models.

[Short demo on LinkedIn - 1 task](https://lnkd.in/p/dsj9x73Y) &nbsp; · &nbsp; [Full demo on YouTube - 3 tasks](https://www.youtube.com/watch?v=Uo4OC_dwv-A)


## Objective
The goal of this project was to close the multimodality loop with **action**: an agent that listens,
sees, reasons, acts and answers out loud, using the computer as a person would.

It is the last of a series that covered
[vision](https://github.com/mhenriqueof/cv-personal-object-recognizer),
[text](https://github.com/mhenriqueof/nlp-conversational-system) and
[audio](https://github.com/mhenriqueof/asr-voice-translator).

It was also an opportunity to practice software engineering principles, including modular design,
typed and documented code, unit testing, continuous integration and structured version control.


## Overview
Instead of relying on browser automation or website APIs, the system uses:

* Real mouse and keyboard control (PyAutoGUI)
* A vision model that describes the screen and locates elements
* A language model that decides **one action at a time**
* Speech recognition and speech synthesis
* Long-term memory of facts about the computer

Example tasks:

* "Find the cheapest GTX 1060 3GB on Amazon"
* "Find out who directed the movie Inception"
* "Open a folder" or "open a program"


## How It Works
```
Task (voice or text) → Screenshot → Describe → Decide → Act → Verify → repeat → Spoken answer
```

Each iteration looks at the screen again, so the agent can notice a failure and try something else.

| Role           | Model / Service                |
|----------------|--------------------------------|
| Decisions      | `openai/gpt-oss-120b` (Groq)   |
| Vision         | `gemini-3.5-flash-lite` (Google) |
| Speech-to-text | `whisper-large-v3-turbo` (Groq) |
| Text-to-speech | Edge TTS                       |

Settings are in `src/agent/settings.py`.


## LangGraph
The agent is a state graph: each **node** does one job, **conditional edges** choose the next one,
and a typed **state** (Pydantic) carries the task, history, readings and errors between iterations.

```mermaid
flowchart TD
    observe[Observe screen] --> describe[Describe screen] --> decide{Decide}
    decide -->|input action| act[Act]
    decide -->|risky click| confirm[Ask approval]
    decide -->|read| read[Read screen]
    decide -->|CAPTCHA| ask[Ask for help]
    decide -->|finish| finish[Speak answer]
    decide -->|no valid decision| progress[Record progress]
    confirm -->|approved| act
    confirm -->|not approved| progress
    act --> verify[Verify effect] --> progress
    read --> progress
    ask --> progress
    finish --> progress
    progress -->|running| observe
    progress -->|done, failed or stopped| done([End])
```

Element location, screen reading and desktop actions are also small graphs, so each one can be tested
on its own.


## Memory
The agent remembers useful facts about your computer, such as where a folder is or which site you
prefer, so later tasks can use them.

```
Successful run → Task + actions → Model updates the facts → Filters → data/memory.json
```
 
* Text read from the screen is left out, so web page content is not used to create facts
* A filter rejects facts that look like passwords, keys or other secrets
* Facts are only hints: what is on the screen always wins
* The memory holds up to 50 facts, and you can see or delete them:

```powershell
python -m agent.memory.memory_cli list
python -m agent.memory.memory_cli forget NUMBER
```


## Local Data
The agent creates a `data/` folder as it runs. It is listed in `.gitignore`.

* `logs/`: run history, for debugging
* `screenshots/`: screen captures from the latest run, cleared when a new one starts
* `memory.json`: the facts the agent remembers


## Safety
An agent that controls a real computer needs limits:

* Only an allowed list of keys and shortcuts can be sent
* Clicks on elements described with words such as "buy", "delete" or "send" require your approval
* CAPTCHAs are never solved by the agent: it asks you to do it
* Runs stop on repeated failures, repeated decisions or too many iterations
* `Ctrl+Alt+M` stops a running task

These are safety nets, not guarantees. Watch the agent while it works.


## Usage
```powershell
python -m agent
```

Type a task and press Enter, or press `Ctrl+Alt+M` to speak and press it again to finish.
Portuguese and English are supported. Say or type `exit` or `sair` to quit.

The same hotkey also approves a risky action and confirms that you finished helping the agent.


## Installation
### Requirements
- Windows 10 (not tested on Windows 11), one monitor at 100% scaling
- Python 3.14
- Free API keys from [Groq](https://console.groq.com) and [Google AI Studio](https://aistudio.google.com)

### Setup
```powershell
git clone https://github.com/mhenriqueof/agent-multimodal-desktop-operator.git
cd agent-multimodal-desktop-operator
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_key
GOOGLE_API_KEY=your_key
```

### Tests
```powershell
pip install --group dev
pytest -q
```


## Limitations
* Controlling the screen is more fragile than browser automation and the free models can make mistakes
* Free API tiers have rate limits, which can slow down or stop a task
* Screenshots, audio and text are sent to external services, so keep private content off the screen


## Project Structure
```
src/agent/
├── brain/
│   ├── announcing.py       # Opening sentence about the task
│   ├── answering.py        # Final spoken answer
│   ├── deciding.py         # Next action decision
│   └── remembering.py      # Memory updates and filters
├── eyes/
│   ├── reading_graph.py    # Screen description and reading
│   ├── reading_schemas.py  # Reading state
│   ├── vision_graph.py     # Element location
│   └── vision_schemas.py   # Location state and result
├── hands/
│   ├── actions_graph.py    # Mouse and keyboard actions
│   └── actions_schemas.py  # Action state and result
├── loop/
│   ├── loop_graph.py       # Perception-action graph
│   ├── loop_schemas.py     # Loop state and status
│   └── safety.py           # Risky action detection
├── memory/
│   ├── memory_cli.py       # List and delete facts
│   └── memory_store.py     # JSON fact storage
├── task_input/
│   ├── keyboard.py         # Typed tasks
│   ├── source.py           # Common input interface
│   ├── voice.py            # Spoken tasks
│   └── waiting.py          # Waits for any input source
├── voice/
│   ├── hotkey.py           # Global Ctrl+Alt+M hotkey
│   ├── language.py         # Portuguese/English detection
│   ├── listening.py        # Recording and confirmation control
│   ├── narration.py        # Background narration
│   ├── playback.py         # Audio playback
│   ├── recording.py        # Microphone capture
│   ├── speech.py           # Spoken output
│   ├── synthesis.py        # Text-to-speech
│   └── transcription.py    # Speech-to-text
├── logging_setup.py        # Console and file logs
├── planning_schemas.py     # Action and decision models
├── screen.py               # Screenshots and change detection
├── settings.py             # Central configuration
├── text_utils.py           # Text helpers
└── __main__.py             # Entry point
```

---

This project brought vision, text and audio together with action, one more step toward the kind of
system I want to work with. <br>
I am very happy with what I learned while building it. Now I have a better understanding of what 
current AI agents are capable of and what some of their bottlenecks are.

Thanks!
