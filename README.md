# AI Voice Assistant

A Python desktop app with a graphical interface. Ask any question by voice or by typing.
The assistant searches **Wikipedia first**, then **Google**, shows a short summary from each
with links to the sources, and can read the answer aloud.

## Setup (Windows)
```
pip install -r requirements.txt
python voice_assistant.py
```
- Microphone input uses `sounddevice`, which includes its own audio library on Windows, so **PyAudio and Visual C++ Build Tools are not needed**.
- Needs a working microphone (for voice) and an internet connection. Allow microphone access in Windows Settings > Privacy & security > Microphone.
- No microphone? Just type your question in the box.
- macOS: `pip install -r requirements.txt` is usually enough. Linux: `sudo apt install libportaudio2 espeak python3-tk` first.

## How it works
1. Your question is cleaned (words like "search" or "Wikipedia" are removed).
2. Wikipedia is searched and the best page is summarized.
3. Google is searched; the result snippets are combined and summarized, and the top links are listed.
4. A short version is spoken aloud (turn off with the "Speak answers" checkbox).

## Limitations (good to know)
- Summaries are **extractive**: the app picks the most relevant existing sentences. It does not write new text.
- Google results come from `googlesearch-python`, which reads Google's public search page (not an official API). Google may block it if used too often; the app then shows only Wikipedia results.
- Speech recognition uses Google's free web service, so it needs internet and is not always accurate.

## Example questions
- "What is machine learning?"
- "Albert Einstein"
- "Best way to learn Python"
- Say or type "exit" to close the app.
