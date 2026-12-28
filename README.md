# **Multimodal Desktop Operator**
An AI agent that takes a voice or text task, looks at the screen and operates the mouse and keyboard
to complete it. Built with LangGraph, PyAutoGUI, Whisper and Groq/Gemini free models.

[Demonstration video on LinkedIn](ADD_VIDEO_LINK)


## **Objective**
The goal of this project was to close the multimodality loop with **action**: an agent that listens,
sees, reasons, acts and answers out loud, using the computer as a person would.

It is the last of a series that covered
[vision](https://github.com/mhenriqueof/cv-personal-object-recognizer),
[text](https://github.com/mhenriqueof/nlp-conversational-system) and
[audio](https://github.com/mhenriqueof/asr-voice-translator).

It was also an opportunity to practice software engineering principles, including modular design,
typed and documented code, unit testing, continuous integration and version control.


## **Overview**
Instead of relying on browser automation or website APIs, the system uses:
 
* Real mouse and keyboard control (PyAutoGUI)
* A vision model that describes the screen and locates elements
* A language model that decides **one action at a time**
* Speech recognition and speech synthesis
* Long-term memory of facts about the computer

Example tasks:

* "Find the cheapest GTX 1060 graphics card on Amazon"
* "Find out who directed the movie Inception"
* "Open a folder" or "open a program"


## **How It Works**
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


## **Safety**
An agent that controls a real computer needs limits:

* Only an allowed list of keys and shortcuts can be sent
* Clicks on elements described with words such as "buy", "delete" or "send" require your approval
* CAPTCHAs are never solved by the agent: it asks you to do it
* Runs stop on repeated failures, repeated decisions or too many iterations
* `Ctrl+Alt+M` stops a running task, and moving the mouse to the top-left corner aborts input

These are safety nets, not guarantees. Watch the agent while it works.


## **Usage**
```powershell
python -m agent
```

Type a task and press Enter, or press `Ctrl+Alt+M` to speak and press it again to finish.
Portuguese and English are supported. Say or type `exit` to quit.

The same hotkey also approves a risky action and confirms that you finished helping the agent.

### Memory
```powershell
python -m agent.memory.memory_cli list
python -m agent.memory.memory_cli forget NUMBER
```


## **Installation**
### Requirements
- Windows 10, one monitor at 100% scaling
- Python 3.14
- A browser already open for web tasks
- Free API keys from [Groq](https://console.groq.com) and [Google AI Studio](https://aistudio.google.com)

### Setup
```powershell
git clone https://github.com/mhenriqueof/agent-multimodal-desktop-operator.git
cd agent-multimodal-desktop-operator
python -m venv .venv
.venv\Scripts\Activate.ps1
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


## **Limitations**
* Controlling the screen is more fragile than browser automation, and the models can make mistakes
* Free API tiers have rate limits, which can slow down or stop a task
* Screenshots, audio and text are sent to external services, so keep private content off the screen


## **Project Structure**
```
src/agent/
├── brain/       # Decisions, announcements, answers and memory updates
├── eyes/        # Screen reading and element location
├── hands/       # Mouse and keyboard actions
├── loop/        # Perception-action graph and safety checks
├── memory/      # Long-term fact storage and CLI
├── task_input/  # Typed and spoken tasks
├── voice/       # Hotkey, recording, transcription and speech
└── __main__.py  # Entry point
```

---

This project brought vision, language and audio together with action, a first step toward the kind of
autonomous agents I want to work with. I am very happy with what I learned while building it.

Thanks!
