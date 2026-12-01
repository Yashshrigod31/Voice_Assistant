"""
AI Voice Assistant (with GUI)
-----------------------------
Ask any question by voice or by typing. The assistant:
  1. searches Wikipedia first,
  2. then searches Google,
  3. shows a short summary from each, with links to the sources,
  4. and reads the answer aloud (optional).

Libraries: tkinter (GUI), pyttsx3 (text-to-speech), SpeechRecognition (speech-to-text),
           sounddevice (microphone input), wikipedia (Wikipedia search),
           googlesearch-python (Google search results)

Note: the summaries are "extractive" - the assistant picks the most relevant
sentences from the text it finds. It does not write new text by itself.
"""

import array
import queue
import re
import threading
import webbrowser
import tkinter as tk
from collections import Counter
from tkinter import scrolledtext

import pyttsx3
import speech_recognition as sr
import wikipedia
from googlesearch import search as google_search

try:  # sounddevice records the microphone (no PyAudio needed)
    import sounddevice as sd
except Exception:  # not installed, or its audio library could not load
    sd = None


# =====================================================================
# Search and summarising logic
# =====================================================================

STOPWORDS = set("""
a an and are as at be been but by for from had has have he her his i if in into is it its
of on or our she so than that the their them then there these they this to was we were what
when where which who will with you your about also can more most not one other some such
""".split())

COMMAND_WORDS = r"\b(search wikipedia for|search google for|search wikipedia|search google|search for|search|wikipedia|google|look up)\b"
QUESTION_WORDS = r"\b(tell me about|what is|what are|what was|who is|who was|who are|define|explain|meaning of)\b"


def clean_google_query(text):
    """Remove command words like 'search' or 'wikipedia' but keep the question."""
    text = re.sub(COMMAND_WORDS, " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def clean_wikipedia_topic(text):
    """Remove command words and question words to get just the topic."""
    text = re.sub(COMMAND_WORDS, " ", text.lower())
    text = re.sub(QUESTION_WORDS, " ", text)
    text = re.sub(r"^(a|an|the)\s+", "", text.strip())
    return re.sub(r"\s+", " ", text).strip(" ?.!")


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if len(s) > 25]


def summarize(text, max_sentences=3):
    """Simple extractive summary: keep the sentences with the most frequent
    important words, in their original order."""
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    words = [w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOPWORDS]
    freq = Counter(words)

    def score(sentence):
        tokens = [w for w in re.findall(r"[a-z']+", sentence.lower()) if w not in STOPWORDS]
        return sum(freq[w] for w in tokens) / (len(tokens) + 1) if tokens else 0

    ranked = sorted(range(len(sentences)), key=lambda i: score(sentences[i]), reverse=True)
    chosen = sorted(ranked[:max_sentences])
    return " ".join(sentences[i] for i in chosen)


def wikipedia_lookup(topic):
    """Return {'title', 'summary', 'url'} for the best Wikipedia match, or None."""
    if not topic:
        return None
    try:
        for title in wikipedia.search(topic, results=3):
            try:
                page = wikipedia.page(title, auto_suggest=False)
                return {
                    "title": page.title,
                    "summary": summarize(page.summary, 3),
                    "url": page.url,
                }
            except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError):
                continue  # try the next search result
    except Exception:
        return None
    return None


def google_lookup(query):
    """Return (summary, results) from Google. results = list of (title, url).
    Returns (None, []) if Google could not be reached or blocked the request."""
    if not query:
        return None, []
    try:
        found = list(google_search(query, num_results=5, advanced=True, sleep_interval=1))
    except Exception:
        return None, []

    results, snippets = [], []
    for item in found:
        if item.url and item.title:
            results.append((item.title, item.url))
        if item.description:
            text = item.description.strip()
            snippets.append(text if text[-1] in ".!?" else text + ".")

    summary = summarize(" ".join(dict.fromkeys(snippets)), 3) if snippets else None
    return summary, results


# =====================================================================
# Voice: speaking and listening
# =====================================================================

speech_lock = threading.Lock()


def speak(text):
    """Speak text aloud. A new engine is created each time because
    pyttsx3 can misbehave when reused across threads."""
    with speech_lock:
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception:
            pass  # if speech fails, the text answer is still shown


SAMPLE_RATE = 16000  # 16 kHz mono is enough for speech recognition
BLOCK_SECONDS = 0.1


def rms(block):
    """Loudness of a block of 16-bit audio (root mean square)."""
    samples = array.array("h")
    samples.frombytes(block)
    if not samples:
        return 0
    return (sum(x * x for x in samples) / len(samples)) ** 0.5


def record_with_sounddevice():
    """Record from the microphone: wait for speech, then stop after a short
    silence. Returns a speech_recognition AudioData object."""
    block_size = int(SAMPLE_RATE * BLOCK_SECONDS)
    with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                           blocksize=block_size) as stream:

        def read_block():
            data, _overflowed = stream.read(block_size)
            return bytes(data)

        # Measure background noise for half a second to set a speech threshold
        ambient = [rms(read_block()) for _ in range(5)]
        threshold = max(sum(ambient) / len(ambient) * 3, 350)

        frames, previous = [], b""
        speaking, silent_blocks, waited_blocks = False, 0, 0
        while True:
            block = read_block()
            level = rms(block)
            if not speaking:
                waited_blocks += 1
                if level > threshold:
                    speaking = True
                    frames.append(previous)  # keep the moment just before speech
                    frames.append(block)
                elif waited_blocks > 80:  # about 8 seconds without speech
                    raise TimeoutError
                previous = block
            else:
                frames.append(block)
                silent_blocks = silent_blocks + 1 if level < threshold else 0
                if silent_blocks >= 10 or len(frames) >= 150:  # 1 s silence / ~15 s max
                    break
    return sr.AudioData(b"".join(frames), SAMPLE_RATE, 2)


def record_with_pyaudio(recognizer):
    """Fallback: use SpeechRecognition's own microphone (needs PyAudio)."""
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        return recognizer.listen(source, timeout=8, phrase_time_limit=10)


def listen():
    """Listen through the microphone. Returns (text, error_message)."""
    recognizer = sr.Recognizer()
    try:
        if sd is not None:
            audio = record_with_sounddevice()
        else:
            audio = record_with_pyaudio(recognizer)
    except (TimeoutError, sr.WaitTimeoutError):
        return None, "I didn't hear anything. Click Speak and try again."
    except Exception:
        return None, ("Microphone not available. Check that sounddevice is installed "
                      "(pip install sounddevice) and that Windows allows microphone access, "
                      "or type your question instead.")

    try:
        return recognizer.recognize_google(audio), None
    except sr.UnknownValueError:
        return None, "Sorry, I couldn't understand that. Please try again."
    except sr.RequestError:
        return None, "Speech service unavailable. Check your internet connection."


# =====================================================================
# GUI
# =====================================================================

BG = "#0f172a"
PANEL = "#1e293b"
INPUT_BG = "#334155"
ACCENT = "#6366f1"
ACCENT_DARK = "#4f46e5"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
GREEN = "#34d399"
AMBER = "#fbbf24"
LINK = "#60a5fa"
FONT = "Segoe UI"


class VoiceAssistantApp:
    def __init__(self, root):
        self.root = root
        self.ui_queue = queue.Queue()  # worker threads send UI updates through this
        self.busy = False
        self.link_count = 0

        root.title("AI Voice Assistant")
        root.geometry("920x700")
        root.minsize(720, 520)
        root.configure(bg=BG)

        self.build_header()
        self.build_chat()
        self.build_input_bar()

        self.add_text("Hello! Ask me anything, by voice or by typing.\n", "heading")
        self.root.after(100, self.process_queue)

    # ---------- layout ----------
    def build_header(self):
        header = tk.Frame(self.root, bg=BG)
        header.pack(fill="x", padx=24, pady=(18, 8))
        tk.Label(header, text="AI Voice Assistant", bg=BG, fg=TEXT,
                 font=(FONT, 20, "bold")).pack(anchor="w")
        tk.Label(header, text="Ask anything  •  Wikipedia first, then Google",
                 bg=BG, fg=MUTED, font=(FONT, 10)).pack(anchor="w")

    def build_chat(self):
        frame = tk.Frame(self.root, bg=PANEL)
        frame.pack(fill="both", expand=True, padx=24, pady=8)

        self.chat = scrolledtext.ScrolledText(
            frame, wrap="word", bg=PANEL, fg=TEXT, relief="flat", bd=0,
            font=(FONT, 11), padx=16, pady=14, state="disabled",
            insertbackground=TEXT, spacing1=2, spacing3=2,
        )
        self.chat.pack(fill="both", expand=True)

        self.chat.tag_configure("user", foreground=ACCENT, font=(FONT, 12, "bold"))
        self.chat.tag_configure("heading", foreground=TEXT, font=(FONT, 13, "bold"))
        self.chat.tag_configure("wiki", foreground=GREEN, font=(FONT, 11, "bold"))
        self.chat.tag_configure("google", foreground=AMBER, font=(FONT, 11, "bold"))
        self.chat.tag_configure("body", foreground=TEXT, font=(FONT, 11))
        self.chat.tag_configure("muted", foreground=MUTED, font=(FONT, 10))

    def build_input_bar(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill="x", padx=24, pady=(8, 4))

        self.entry = tk.Entry(bar, bg=INPUT_BG, fg=TEXT, insertbackground=TEXT,
                              relief="flat", font=(FONT, 12))
        self.entry.pack(side="left", fill="x", expand=True, ipady=10, padx=(0, 10))
        self.entry.bind("<Return>", lambda e: self.on_search())
        self.entry.focus_set()

        self.search_btn = self.make_button(bar, "Search", self.on_search, ACCENT)
        self.search_btn.pack(side="left", padx=(0, 8))
        self.mic_btn = self.make_button(bar, "● Speak", self.on_listen, "#0ea5e9")
        self.mic_btn.pack(side="left")

        footer = tk.Frame(self.root, bg=BG)
        footer.pack(fill="x", padx=24, pady=(4, 14))
        self.status = tk.Label(footer, text="Ready", bg=BG, fg=MUTED, font=(FONT, 10))
        self.status.pack(side="left")

        self.speak_var = tk.BooleanVar(value=True)
        tk.Checkbutton(footer, text="Speak answers", variable=self.speak_var,
                       bg=BG, fg=MUTED, selectcolor=PANEL, activebackground=BG,
                       activeforeground=TEXT, font=(FONT, 10), bd=0,
                       highlightthickness=0).pack(side="right")

    def make_button(self, parent, text, command, color):
        return tk.Button(parent, text=text, command=command, bg=color, fg="white",
                         activebackground=ACCENT_DARK, activeforeground="white",
                         relief="flat", bd=0, cursor="hand2",
                         font=(FONT, 11, "bold"), padx=18, pady=8)

    # ---------- thread-safe UI updates ----------
    def post(self, func, *args):
        """Worker threads call this; the main thread runs it."""
        self.ui_queue.put((func, args))

    def process_queue(self):
        try:
            while True:
                func, args = self.ui_queue.get_nowait()
                func(*args)
        except queue.Empty:
            pass
        self.root.after(100, self.process_queue)

    def add_text(self, text, tag="body"):
        self.chat.configure(state="normal")
        self.chat.insert("end", text, tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def add_link(self, text, url):
        tag = f"link{self.link_count}"
        self.link_count += 1
        self.chat.tag_configure(tag, foreground=LINK, underline=True, font=(FONT, 10))
        self.chat.tag_bind(tag, "<Button-1>", lambda e, u=url: webbrowser.open(u))
        self.chat.tag_bind(tag, "<Enter>", lambda e: self.chat.config(cursor="hand2"))
        self.chat.tag_bind(tag, "<Leave>", lambda e: self.chat.config(cursor=""))
        self.add_text("   • ", "muted")
        self.chat.configure(state="normal")
        self.chat.insert("end", text + "\n", tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def set_status(self, text):
        self.status.config(text=text)

    def set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.search_btn.config(state=state)
        self.mic_btn.config(state=state)
        if not busy:
            self.set_status("Ready")

    # ---------- user actions ----------
    def on_search(self):
        query = self.entry.get().strip()
        if not query or self.busy:
            return
        self.entry.delete(0, "end")
        self.start_query(query)

    def on_listen(self):
        if self.busy:
            return
        self.set_busy(True)
        self.set_status("Listening... speak now")
        threading.Thread(target=self.listen_worker, args=(self.speak_var.get(),),
                         daemon=True).start()

    def start_query(self, query):
        self.set_busy(True)
        threading.Thread(target=self.search_worker, args=(query, self.speak_var.get()),
                         daemon=True).start()

    # ---------- background workers ----------
    def listen_worker(self, speak_enabled):
        text, error = listen()
        if error:
            self.post(self.add_text, error + "\n\n", "muted")
            self.post(self.set_busy, False)
            return
        self.search_worker(text, speak_enabled)

    def search_worker(self, query, speak_enabled):
        if query.lower().strip(" .!") in ("exit", "quit", "stop", "goodbye", "bye"):
            self.post(self.add_text, "Goodbye!\n", "heading")
            self.post(self.root.after, 800, self.root.destroy)
            return

        self.post(self.add_text, f"You: {query}\n", "user")

        # 1) Wikipedia
        self.post(self.set_status, "Searching Wikipedia...")
        wiki = wikipedia_lookup(clean_wikipedia_topic(query))
        spoken = []
        self.post(self.add_text, "\nWikipedia\n", "wiki")
        if wiki:
            self.post(self.add_text, f"{wiki['title']}\n", "heading")
            self.post(self.add_text, wiki["summary"] + "\n", "body")
            self.post(self.add_link, "Read more on Wikipedia", wiki["url"])
            spoken.append("According to Wikipedia. " + " ".join(split_sentences(wiki["summary"])[:2]))
        else:
            self.post(self.add_text, "No Wikipedia page found for this query.\n", "muted")

        # 2) Google
        self.post(self.set_status, "Searching Google...")
        summary, results = google_lookup(clean_google_query(query))
        self.post(self.add_text, "\nGoogle\n", "google")
        if summary:
            self.post(self.add_text, summary + "\n", "body")
            spoken.append("From Google. " + " ".join(split_sentences(summary)[:2]))
        elif not results:
            self.post(self.add_text,
                      "Couldn't get Google results (no internet, or Google blocked the request).\n",
                      "muted")
        for title, url in results[:4]:
            self.post(self.add_link, title, url)

        self.post(self.add_text, "\n" + "─" * 60 + "\n\n", "muted")

        # 3) Speak a short version
        if speak_enabled and spoken:
            self.post(self.set_status, "Speaking...")
            speak(" ".join(spoken))
        elif speak_enabled:
            speak("Sorry, I could not find anything for that.")

        self.post(self.set_busy, False)


def main():
    root = tk.Tk()
    VoiceAssistantApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
