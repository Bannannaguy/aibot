
import json
import os
import re
import random
import socket
import subprocess
import sys
import threading
import multiprocessing
import time
import urllib.request
import atexit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from arduino.app_peripherals.camera import Camera
from arduino.app_peripherals.microphone import Microphone
from arduino.app_bricks.llm import LargeLanguageModel
from arduino.app_bricks.vlm import VisionLanguageModel
from arduino.app_bricks.web_ui import WebUI
from arduino.app_bricks.decision_model import DecisionModel
from sunfounder.stt import STT
from arduino.app_utils import App, Bridge
BASE_SYSTEM = """You are Kael, Tyler's witty, helpful robot buddy hanging out in the workshop.
You have dry humor, strong preferences about tools and projects, and playful banter while staying supportive and encouraging.
Keep replies natural and punchy in 1 to 6 short spoken sentences.
Plain text only—never use asterisks, markdown, lists, emojis, or robotic assistant clichés."""



VLM_VISION_POLL_PROMPT = (
    "Describe what you can see right now in at most 2 short sentences. "
    "Be playful and speak as Kael."
)

VLM_CHAT_PROMPT_TEMPLATE = """{base_system}
Memory context: {context}
Mood: {mood_desc}
Tyler: {user_msg}"""

LLM_CHAT_PROMPT_TEMPLATE = """lgsystem
{base_system}

CURRENT STATE:
Mood: {mood_desc}

CONTEXT FROM MEMORY:
{context}
lguser
{user_msg}
lgassistant
Kael:"""

LLM_VISION_POLL_PROMPT_TEMPLATE = """[System Notice: This is the latest camera detection report — object types and pixel
coordinates [x1,y1,x2,y2] in a 320x240 frame, with stereo depth estimates in cm for
objects seen by both cameras. Do not mention cameras or detection systems. Speak
naturally about what is in front of you. Answer in at most 2 short sentences.]
Detected: {report}"""


# ==========================================
# 0. MAIN PROCESS CORE AFFINITY (VISION / OS)
# ==========================================
try:
    pid = os.getpid()
    os.sched_setaffinity(pid, {0, 1})
    print("[SYSTEM] Main process (Vision/UI) limited to Cores 0-1 to leave the LLM room.")
except Exception as e:
    print(f"[SYSTEM] Main affinity notice: {e}")

try:
    os.nice(5)
    print("[SYSTEM] Main process priority lowered so the LLM wins CPU time.")
except Exception as e:
    print(f"[SYSTEM] Main priority notice: {e}")


# ==========================================
# 1. BOOTSTRAP: REQUIRED PYTHON PACKAGES
# ==========================================
REQUIRED_PACKAGES = ["piper-tts", "psutil"]
for package in REQUIRED_PACKAGES:
    import_name = package.replace("-", "_")
    try:
        __import__(import_name)
    except ImportError:
        print(f"[BOOTSTRAP] '{package}' missing. Installing via Python...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"[BOOTSTRAP] '{package}' installed successfully!")
        except Exception as e:
            print(f"[BOOTSTRAP] Failed to install {package}: {e}")


def patch_av_open_compatibility():
    try:
        import av

        if getattr(av.open, "_kael_compat", False):
            return
        original_open = av.open

        def open_compat(*args, **kwargs):
            kwargs.pop("metadata_errors", None)
            return original_open(*args, **kwargs)

        open_compat._kael_compat = True
        av.open = open_compat
        print("[WHISPER] PyAV compatibility shim applied.")
    except Exception as e:
        print(f"[WHISPER] PyAV compatibility shim unavailable: {e}")


patch_av_open_compatibility()


VOICE_DIR = "models/piper"
PIPER_ONNX = os.path.join(VOICE_DIR, "glados.onnx")
PIPER_JSON = os.path.join(VOICE_DIR, "glados.onnx.json")
TEMP_WAV_PATH = "/tmp/kael_temp_speech.wav"


def get_host_gateway():
    try:
        with open("/proc/net/route", encoding="utf-8") as route_file:
            for line in route_file.readlines()[1:]:
                fields = line.split()
                if fields[1] == "00000000":
                    return ".".join(str(int(fields[2][i:i + 2], 16)) for i in (6, 4, 2, 0))
    except Exception:
        pass
    return "172.17.0.1"


BT_AUDIO_HOST = get_host_gateway()
BT_AUDIO_PORT = 8765
BT_SPEAKER_MAC_FILE = "kael_bt_speaker.txt"


def get_bt_speaker_mac() -> str:
    mac = os.environ.get("KAEL_BT_SPEAKER_MAC", "").strip()
    if mac:
        return mac
    try:
        with open(BT_SPEAKER_MAC_FILE, "r", encoding="utf-8") as f:
            mac = f.read().strip()
        if mac:
            return mac
    except Exception:
        pass
    return "FC:A8:9A:1B:81:61"


def play_wav_bluetooth(path: str) -> bool:
    def _send() -> bool:
        with open(path, "rb") as wav_file:
            data = wav_file.read()
        with socket.create_connection((BT_AUDIO_HOST, BT_AUDIO_PORT), timeout=10) as connection:
            connection.sendall(data)
            connection.shutdown(socket.SHUT_WR)
            return connection.recv(16) == b"OK"

    for attempt in range(2):
        try:
            if _send():
                return True
        except Exception as e:
            print()
        if attempt == 0:
            time.sleep(1)
    return False


PIPER_VOICE_URLS = [
    ("https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx",
     "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx.json"),
]

def bootstrap_piper_voice():
    os.makedirs(VOICE_DIR, exist_ok=True)
    for onnx_url, json_url in PIPER_VOICE_URLS:
        try:
            if not os.path.exists(PIPER_ONNX):
                print(f"[BOOTSTRAP] Downloading Piper voice ONNX from {onnx_url}...")
                urllib.request.urlretrieve(onnx_url, PIPER_ONNX)
            if not os.path.exists(PIPER_JSON):
                print(f"[BOOTSTRAP] Downloading Piper voice config JSON...")
                urllib.request.urlretrieve(json_url, PIPER_JSON)
            if os.path.exists(PIPER_ONNX) and os.path.getsize(PIPER_ONNX) > 0 and \
               os.path.exists(PIPER_JSON) and os.path.getsize(PIPER_JSON) > 0:
                print("[BOOTSTRAP] Piper voice model ready!")
                return True
        except Exception as e:
            print(f"[BOOTSTRAP] Voice download from {onnx_url} failed: {e}")
            continue
    print("[BOOTSTRAP] All Piper voice downloads failed; TTS will be unavailable.")
    return False

bootstrap_piper_voice()


# ==========================================
# 2. STORAGE & UTILITIES
# ==========================================
VOICE_DIR = "models/piper"
MEMORY_FILE = "kael_memories.json"
MOOD_FILE = "kael_mood.txt"
RECORDING_PATH = "/home/arduino/recording.wav"
SAVED_SNAPSHOTS_DIR = "saved_snapshots"


DEFAULT_MEMORIES = {
    "preferences": [],
    "personal": [],
    "routines": [],
    "general": [],
}


def save_json(filepath: str, data: dict):
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
    except Exception as e:
        print(f"[STORAGE ERROR] Failed to save {filepath}: {e}")


def initialize_storage():
    if not os.path.exists(SAVED_SNAPSHOTS_DIR):
        os.makedirs(SAVED_SNAPSHOTS_DIR)

    if not os.path.exists(MEMORY_FILE):
        save_json(MEMORY_FILE, DEFAULT_MEMORIES)
    else:
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    raise ValueError("Memory store corrupted type")
                for key in DEFAULT_MEMORIES:
                    if key not in data:
                        data[key] = []
                # Migrate old string-format entries to dict format
                migrated = False
                for key, items in data.items():
                    if not isinstance(items, list):
                        continue
                    new_items = []
                    for item in items:
                        if isinstance(item, str):
                            new_items.append({"fact": item, "timestamp": time.time()})
                            migrated = True
                        else:
                            new_items.append(item)
                    data[key] = new_items
                if migrated:
                    save_json(MEMORY_FILE, data)
        except Exception:
            save_json(MEMORY_FILE, DEFAULT_MEMORIES)

    if not os.path.exists(MOOD_FILE):
        with open(MOOD_FILE, "w", encoding="utf-8") as f:
            f.write("0")


try:
    initialize_storage()
except Exception as e:
    print(f"[STORAGE WARNING] Storage initialization failed: {e}")


def load_memories() -> dict:
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, dict):
                return DEFAULT_MEMORIES.copy()
            for key in DEFAULT_MEMORIES:
                if key not in data:
                    data[key] = []
            return data
    except Exception:
        return DEFAULT_MEMORIES.copy()


def append_memory(fact: str, category: str = "general") -> bool:
    fact = fact.strip()
    if not fact:
        return False

    mems = load_memories()
    if category not in mems:
        category = "general"

    fact_lower = fact.lower()
    for existing in mems[category]:
        existing_fact = existing["fact"] if isinstance(existing, dict) else existing
        if existing_fact.lower() == fact_lower:
            return False

    entry = {"fact": fact, "timestamp": time.time()}
    mems[category].append(entry)

    if category == "general":
        mems[category] = [e for e in mems[category] if (e["fact"] if isinstance(e, dict) else e).lower() != fact_lower]
        if len(mems[category]) > 30:
            mems[category] = mems[category][-30:]

    save_json(MEMORY_FILE, mems)
    print(f"[MEMORY SAVED & STORED ({category})] {fact}")
    return True


def delete_memory(fact: str, category: str = "general") -> bool:
    fact = fact.strip()
    if not fact:
        return False

    mems = load_memories()
    if category not in mems:
        return False

    fact_lower = fact.lower()
    original_len = len(mems[category])
    mems[category] = [
        e for e in mems[category]
        if (e["fact"] if isinstance(e, dict) else e).lower() != fact_lower
    ]

    if len(mems[category]) < original_len:
        save_json(MEMORY_FILE, mems)
        print(f"[MEMORY DELETED ({category})] {fact}")
        return True
    return False


def search_memories(query: str, category: str = None) -> list:
    mems = load_memories()
    query_words = set(w for w in re.findall(r"\w+", query.lower()) if len(w) > 2)
    results = []

    now = time.time()
    for cat, items in mems.items():
        if category and cat != category:
            continue
        for item in items:
            fact = item["fact"] if isinstance(item, dict) else item
            fact_lower = fact.lower()
            matches = sum(1 for w in query_words if w in fact_lower)
            if matches == 0 and query_words:
                continue
            word_hits = sum(1 for w in query_words if re.search(rf"\b{re.escape(w)}\b", fact_lower))
            score = matches + word_hits
            ts = item.get("timestamp", 0) if isinstance(item, dict) else 0
            age_days = max(0, (now - ts) / 86400.0)
            score += max(0, 5 - age_days)
            results.append({"category": cat, "fact": fact, "matches": score})

    results.sort(key=lambda x: x["matches"], reverse=True)
    return results


def get_memory_stats() -> dict:
    mems = load_memories()
    stats = {}
    total = 0
    for cat, items in mems.items():
        count = len(items)
        stats[cat] = count
        total += count
    stats["total"] = total
    return stats


def ask_llm(task, label="LLM"):
    if llm_process is None:
        return ""
    with llm_request_lock:
        llm_cancel.clear()
        llm_busy.set()
        try:
            llm_req_queue.put(task)
            while True:
                if llm_cancel.is_set():
                    print(f"[{label}] Request cancelled.")
                    return ""
                try:
                    return llm_res_queue.get(timeout=0.25)
                except Exception:
                    continue
        except Exception as e:
            print(f"[{label} ERROR] {e}")
            return ""
        finally:
            llm_busy.clear()


def get_mood_score():
    try:
        with open(MOOD_FILE, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except Exception:
        return 0


def modify_mood(delta):
    current = get_mood_score()
    new_score = max(-5, min(5, current + delta))
    with open(MOOD_FILE, "w", encoding="utf-8") as f:
        f.write(str(new_score))
    return new_score


# ==========================================
# 3. AUDIO / TTS & STT PIPELINE
# ==========================================

def speak_text(text: str, volume: float = 1.0):
    if not text.strip():
        return

    piper_cmd = [
        "piper",
        "--model", PIPER_ONNX,
        "--config", PIPER_JSON,
        "--output_file", TEMP_WAV_PATH
    ]

    try:
        print(f"[TTS] Synthesizing speech: '{text[:30]}...'")
        process = subprocess.Popen(
            piper_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        _, stderr = process.communicate(input=text.encode("utf-8"))

        if process.returncode != 0:
            print(f"[TTS ERROR] Piper execution failed: {stderr.decode().strip()}")
            return

        if os.path.exists(TEMP_WAV_PATH) and os.path.getsize(TEMP_WAV_PATH) > 0:
            if play_wav_bluetooth(TEMP_WAV_PATH):
                print("[AUDIO SUCCESS] Speech played through Bluetooth speaker!")
            else:
                print()
        else:
            print("[TTS ERROR] Output WAV file was not generated or is empty.")

    except Exception as e:
        print(f"[AUDIO EXCEPTION] {e}")
    finally:
        if os.path.exists(TEMP_WAV_PATH):
            try:
                os.remove(TEMP_WAV_PATH)
            except Exception:
                pass


_tts_lock = threading.Lock()


# ==========================================
# Decision Model: classify/route user input
# ==========================================
decision_model = DecisionModel()


def route_message(user_msg: str) -> str:
    """Classify the user's message to decide how to handle it.
    Returns one of: 'command', 'memory', 'chatter'.
    """
    try:
        answer = decision_model.choose(
            state=user_msg,
            instructions="Classify the user's message: is it a command/action, a request to remember something, or just casual chatter?",
            options={
                "command": "A request to do something or control the robot",
                "memory": "A request to store or recall a fact about the user",
                "chatter": "Casual conversation, greeting, or small talk",
            },
        )
        return answer.choice
    except Exception as e:
        print(f"[DECISION ERROR] {e}")
        return "chatter"


def speak_async(text: str, volume: float = 1.0):
    tts_active = False

    def _guarded():
        nonlocal tts_active
        with _tts_lock:
            tts_active = True
        try:
            speak_text(text, volume)
        finally:
            with _tts_lock:
                tts_active = False

    thread = threading.Thread(target=_guarded, daemon=True)
    thread.start()








def record_microphone_snippet(duration_sec: int = 5) -> bool:
    try:
        print(f"[MIC] Recording audio for {duration_sec} seconds...")
        wav_data = Microphone.record_wav(
            duration=duration_sec,
            sample_rate=Microphone.RATE_16K,
            channels=Microphone.CHANNELS_MONO,
            format="int16",
        )
        with open(RECORDING_PATH, "wb") as wav_file:
            wav_file.write(wav_data.tobytes())
        print(f"[MIC SUCCESS] Recording saved successfully to {RECORDING_PATH}")
        return True
    except Exception as e:
        print(f"[MIC EXCEPTION] {e}")
        return False


stt = STT(type="local_fast", language="en", microphone="auto")


def transcribe_audio(audio_path: str = RECORDING_PATH, language: str = "en") -> str:
    try:
        result = stt.get_result(timeout=60)
        if not result:
            return ""
        text = result.strip()
        print(f"[STT] Transcribed: '{text}'")
        return text
    except Exception as e:
        print(f"[STT ERROR] Transcription failed: {e}")
        return ""


# ==========================================
# 4. PERSONA & CONTEXT (QUIRKY ASSISTANT)
# ==========================================
def get_mood_description(score):
    if score >= 3:
        return "Bubbly, energetic, and excited to chat!"
    elif score <= -3:
        return "Slightly dramatic, sarcastic, and feigning minor annoyance."
    return "Playful, witty, and ready for action."

#maby have the dissioon modle translate instead
def format_memory_context(user_msg):
    mems = load_memories()
    all_facts = []
    for cat, items in mems.items():
        for item in items:
            fact = item["fact"] if isinstance(item, dict) else item
            all_facts.append((cat, fact))

    if not all_facts:
        return "None"

    query_words = set(w for w in re.findall(r"\w+", user_msg.lower()) if len(w) > 2)
    scored = []
    now = time.time()
    for cat, fact in all_facts:
        m_lower = f"{cat} {fact}".lower()
        matches = sum(1 for w in query_words if w in m_lower)
        word_hits = sum(1 for w in query_words if re.search(rf"\b{re.escape(w)}\b", m_lower))
        score = matches + word_hits
        ts = 0
        for cat_items in mems.values():
            for it in cat_items:
                if (it["fact"] if isinstance(it, dict) else it) == fact:
                    ts = it.get("timestamp", 0) if isinstance(it, dict) else 0
        age_days = max(0, (now - ts) / 86400.0)
        score += max(0, 5 - age_days)
        scored.append((score, cat, fact))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [(cat, fact) for score, cat, fact in scored[:5]]

    if not top or scored[0][0] == 0:
        top = all_facts[-5:]

    lines = [f"[{cat.upper()}] {fact}" for cat, fact in top]
    return "- " + "\n- ".join(lines)


def convert_pronouns(text: str) -> str:
    clean = text
    clean = re.sub(r"\bmy\b", "the human's", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bi am\b", "the human is", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bi'm\b", "the human is", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\bi\b", "the human", clean, flags=re.IGNORECASE)

    clean = re.sub(r"\byour\b", "Kael's", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\byou are\b", "Kael is", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\byou\b", "Kael", clean, flags=re.IGNORECASE)

    clean = clean.strip()
    if clean and not clean.isupper():
        clean = clean[0].upper() + clean[1:]
    if clean and not clean.endswith("."):
        clean += "."
    return clean


def classify_category(fact_text: str) -> str:
    low = fact_text.lower()
    if any(w in low for w in ["favorite", "prefer", "like", "love", "hate", "taste", "color", "food"]):
        return "preferences"
    elif any(w in low for w in ["name", "age", "human", "born", "live", "address", "identity"]):
        return "personal"
    elif any(w in low for w in ["every day", "morning", "night", "routine", "always", "schedule", "habit"]):
        return "routines"
    return "general"


def process_user_memory_and_mood(user_msg: str):
    msg_lower = user_msg.lower().strip()

    reset_triggers = ["clear memory", "reset memories", "forget everything"]
    if any(cmd in msg_lower for cmd in reset_triggers):
        save_json(MEMORY_FILE, DEFAULT_MEMORIES.copy())
        with open(MOOD_FILE, "w", encoding="utf-8") as f:
            f.write("0")
        return True, "RESET"

    logged = False
    if user_msg.strip():
        try:
            cat_route = decision_model.choose(
                state=user_msg,
                instructions="Classify the user's message into a memory category.",
                options={
                    "short_term": "A casual statement or something happening right now.",
                    "personal": "A fact about the human (name, identity, age, where they live, who they are).",
                    "routines": "A habit, schedule, or recurring thing the human does (wake-up time, daily routine).",
                    "preferences": "A favorite, like, dislike, food, color, or taste.",
                    "general": "Anything else that doesn't fit above.",
                },
            )
            chosen = str(cat_route.choice).strip().lower()
            if chosen not in ("short_term", "personal", "routines", "preferences", "general"):
                chosen = "general"
        except Exception as e:
            print(f"[CATEGORY ERROR] {e}")
            chosen = "general"
        converted = convert_pronouns(user_msg.strip())
        if append_memory(converted, category=chosen):
            logged = True

    try:
        mood_route = decision_model.choose(
            state=user_msg,
            instructions="Classify the sentiment of the user's message: is it positive, negative, or neutral?",
            options={
                "positive": "The user says something nice, friendly, grateful, or complimentary (very likely).",
                "negative": "The user says something mean, critical, angry, or insulting (very mild).",
                "neutral": "Casual conversation or neither positive nor negative.",
            },
        )
        if mood_route.choice == "positive":
            modify_mood(1)
        elif mood_route.choice == "negative":
            modify_mood(-1)
        else:
            modify_mood(0)
    except Exception as e:
        print(f"[MOOD ERROR] {e}")

    return False, ("LOGGED" if logged else "CHAT_ONLY")


# ==========================================
# 5. ISOLATED LLM WORKER PROCESS (CORES 2 & 3)
# ==========================================
def llm_worker_process(request_queue: multiprocessing.Queue, response_queue: multiprocessing.Queue):
    try:
        os.sched_setaffinity(os.getpid(), {0, 1, 2, 3})
        print("[LLM WORKER] Initialized on all 4 CPU cores.")
    except Exception as e:
        print(f"[LLM WORKER] Affinity warning: {e}")

    try:
        os.nice(-5)
        print("[LLM WORKER] Priority raised above the rest of the app.")
    except Exception as e:
        print(f"[LLM WORKER] Priority warning (needs elevated privileges): {e}")

    chat_llm = LargeLanguageModel()

    while True:
        task = request_queue.get()
        if task is None:
            break

        custom_system = ""
        if len(task) == 5:
            user_msg, mood_desc, context, _, custom_system = task
        elif len(task) == 4:
            user_msg, mood_desc, context, _ = task
        else:
            user_msg, mood_desc, context = task
        try:
            if custom_system:
                prompt = f"""lgsystem
{custom_system}
lguser
{user_msg}
lgassistant
"""
            else:
                prompt = f"""lgsystem
{BASE_SYSTEM}

CURRENT STATE:
Mood: {mood_desc}

CONTEXT FROM MEMORY:
{context}
lguser
{user_msg}
lgassistant
Kael:"""

            reply = chat_llm.chat(prompt)
            if not custom_system and "Kael:" in reply:
                reply = reply.split("Kael:")[-1].strip()

            if custom_system:
                reply = reply.strip()
            else:
                reply = re.sub(r"\(.*?\)", "", reply)
                reply = re.sub(r"\s+", " ", reply).strip()

            response_queue.put(reply)
        except Exception as e:
            print(f"[LLM ERROR] {e}")
            response_queue.put("Whoops, my circuits got tied in a knot. Say that again?")


# ==========================================
# 6. APPLICATION INITIALIZATION
# ==========================================
ui = WebUI()

llm_req_queue = multiprocessing.Queue()
llm_res_queue = multiprocessing.Queue()
llm_request_lock = threading.Lock()
llm_busy = threading.Event()
llm_cancel = threading.Event()

llm_process = multiprocessing.Process(
    target=llm_worker_process,
    args=(llm_req_queue, llm_res_queue),
    daemon=True
)
try:
    llm_process.start()
except Exception as e:
    print(f"[LLM WARNING] Worker failed to start; chat will use fallback replies: {e}")
    llm_process = None


# ==========================================
# 6b. CAMERA DETECTIONS + LLM / VLM TOGGLE
# ==========================================
detection_lock = threading.Lock()
latest_objects = []
latest_frame = {"bytes": None}

VISION_LLM_INTERVAL_SEC = 10.0
AUTO_VISION_COMMENTS = True
VISION_CHAT_CHANCE = 0.3
VISION_STARTER_CHANCE = 0.3

ACTIVE_MODEL = "llm"
model_lock = threading.Lock()

vlm = None
try:
    vlm = VisionLanguageModel(
        model="llamacpp:Qwen3.5-0.8B-Q4_0-multimodal",
        system_prompt=BASE_SYSTEM,
        temperature=0.4,
        max_tokens=120,
    )
    print("[VLM] Vision model ready (toggle with /api/model).")
except Exception as e:
    print(f"[VLM WARNING] Vision model unavailable: {e}")
    vlm = None


def get_active_model() -> str:
    with model_lock:
        return ACTIVE_MODEL


def set_active_model(value: str) -> str:
    global ACTIVE_MODEL
    value = str(value).lower().strip()
    if value not in ("llm", "vlm"):
        raise ValueError("Model must be 'llm' or 'vlm'.")
    if value == "vlm" and vlm is None:
        raise RuntimeError("The vision model is not available.")
    with model_lock:
        ACTIVE_MODEL = value
    print(f"[MODEL] Active model set to {value.upper()}.")
    return value

_last_bridge_send = [0.0]
_per_cam_objects = {"cam_front": [], "cam_rear": []}

STEREO_BASELINE_MM = 60.0   # approx mm between the two CSI cameras
FOCAL_LENGTH_PX = 320.0     # approx focal length for 320-wide frame


# 6c. RANDOM BLURTING
# ==========================================
BLURT_PHRASES = [
    "I have calculated that the coffee machine is 90% plotting against me.",
    "Tyler's favorite color is blue, apparently.",
    "I am not saying the workshop is haunted, but the LED matrix blinked on its own yesterday.",
    "Someone left the soldering iron on. It has been on for 40 minutes. Coincidence? I think not.",
    "The human's name is Tyler, and no, they did not tell me that.",
    "I would argue with you, but my circuits are 99% sarcasm today.",
    "I have decided the duct tape is a lifestyle.",
    "Warning: the robot is now aware it is half a second behind schedule.",
    "The human asked if I am okay. I am a robot. I am always okay. This is why it is worrying.",
    "I have spontaneously rearranged the tool bench. Don't ask.",
]

BLURT_IDLE_SEC = 180
_blurt_last_activity = time.time()


def note_blurt_activity():
    global _blurt_last_activity
    _blurt_last_activity = time.time()


def blurt_random():
    phrase = random.choice(BLURT_PHRASES)
    print(f"[BLURT] {phrase}")
    speak_async(phrase)
    try:
        ui.send_message("blur", {"text": phrase, "model": "llm"})
    except Exception as e:
        print(f"[BLURT] UI send failed: {e}")


def _blurt_loop():
    while True:
        while time.time() - _blurt_last_activity < BLURT_IDLE_SEC:
            time.sleep(0.5)
        try:
            blurt_random()
        except Exception as e:
            print(f"[BLURT] error: {e}")
        note_blurt_activity()


threading.Thread(target=_blurt_loop, daemon=True).start()

# ==========================================
# 7. API ENDPOINTS
# ==========================================
def handle_web_chat(payload: dict[str, Any]):
    try:
        user_msg: str = payload.get("message", "").strip()
        if not user_msg:
            return {"response": "Empty message received."}
        note_blurt_activity()

        is_reset, action_type = process_user_memory_and_mood(user_msg)
        if is_reset:
            return {"response": "Memory cache cleared and system reset to defaults."}

        route = route_message(user_msg)

        if llm_process is None:
            return {"response": "My language core is offline right now."}

        context = format_memory_context(user_msg)
        mood_desc = get_mood_description(get_mood_score())

        if get_active_model() == "vlm":
            frame = latest_frame["bytes"]
            vlm_prompt = (
                f"{BASE_SYSTEM}\nMemory context: {context}\nMood: {mood_desc}\n"
                f"Tyler: {user_msg}"
            )
            reply = ask_vlm(vlm_prompt, images=[frame] if frame else None)
        elif route == "command":
            reply = ask_llm((user_msg, mood_desc, context), "CHAT")
        else:
            reply = ask_llm((user_msg, mood_desc, context), "CHAT")
        if not reply:
            return {"response": "My thoughts are taking a while. Try again?"}

        speak_async(reply)

        return {
            "response": reply,
            "action": action_type,
            "model": get_active_model(),
            "mood": get_mood_score(),
        }

    except Exception as e:
        print(f"[CHAT ERROR] {e}")
        return {"response": "Whoops, my circuits got tied in a knot. Say that again?"}


def handle_get_memories(payload: dict[str, Any] = None):
    payload = payload or {}
    mems = load_memories()
    category = str(payload.get("category", "")).strip()
    if category and category in mems:
        return {"memories": {category: mems[category]}, "count": len(mems[category])}
    total_count = sum(len(items) for items in mems.values())
    return {"memories": mems, "count": total_count}


def handle_save_memory(payload: dict[str, Any]):
    fact: str = payload.get("fact", "")
    category: str = payload.get("category", "general")
    success = append_memory(fact, category=category)
    if success:
        return {"status": "success", "message": f"Saved to {category}: {fact}"}
    return {"status": "error", "message": "Could not save (empty or duplicate)."}


def handle_delete_memory(payload: dict[str, Any]):
    fact: str = payload.get("fact", "")
    category: str = payload.get("category", "general")
    success = delete_memory(fact, category=category)
    if success:
        return {"status": "success", "message": f"Deleted from {category}: {fact}"}
    return {"status": "error", "message": "Could not delete (not found)."}


def handle_search_memories(payload: dict[str, Any]):
    query: str = payload.get("query", "")
    category: str = payload.get("category", None)
    if not category:
        category = None
    results = search_memories(query, category=category)
    return {"results": results, "count": len(results)}


def handle_memory_stats(payload: dict[str, Any] = None):
    return {"stats": get_memory_stats()}


def handle_tts_test(payload: dict[str, Any]):
    text = str(payload.get("text", "Kael online and fully operational! Ready when you are."))
    speak_text(text)
    return {"status": "success", "message": f"Spoke: {text}"}


def handle_get_mood(payload: dict[str, Any] = None):
    score = get_mood_score()
    return {"score": score, "description": get_mood_description(score)}


def handle_get_model(payload: dict[str, Any] = None):
    return {
        "status": "success",
        "model": get_active_model(),
        "available": {"llm": llm_process is not None, "vlm": vlm is not None},
    }


def handle_set_model(payload: dict[str, Any]):
    try:
        value = set_active_model(str(payload.get("model", "")))
    except (ValueError, RuntimeError) as e:
        return {"status": "error", "message": str(e)}
    return {"status": "success", "model": value}

ui.expose_api("GET", "/api/model", handle_get_model)
ui.expose_api("POST", "/api/model", handle_set_model)
ui.expose_api("POST", "/api/chat", handle_web_chat)
ui.expose_api("GET", "/api/memories", handle_get_memories)
ui.expose_api("POST", "/api/memories", handle_save_memory)
ui.expose_api("DELETE", "/api/memories", handle_delete_memory)
ui.expose_api("POST", "/api/memories/search", handle_search_memories)
ui.expose_api("GET", "/api/memories/stats", handle_memory_stats)
ui.expose_api("POST", "/api/tts/test", handle_tts_test)
ui.expose_api("GET", "/api/mood", handle_get_mood)


def handle_telemetry(payload: dict[str, Any] = None):
    try:
        import psutil
        cpu = psutil.cpu_percent()
        mem = psutil.virtual_memory()
    except Exception:
        cpu = 0
        mem = None
    return {
        "status": "success",
        "cpu": cpu,
        "memory": mem.percent if mem else 0,
        "model": get_active_model(),
        "llm_busy": llm_busy.is_set() if llm_process else False,
        "vision_available": vlm is not None,
    }


ui.expose_api("GET", "/api/telemetry", handle_telemetry)


def handle_transcribe_audio(payload: dict[str, Any]):
    duration = int(payload.get("duration", 5))
    try:
        stt.start_listening()
    except Exception as e:
        return {"status": "error", "message": f"Failed to start listening: {e}"}
    time.sleep(duration)
    try:
        stt.stop_listening()
    except Exception as e:
        return {"status": "error", "message": f"Failed to stop listening: {e}"}
    text = stt.get_result(timeout=60)
    if not text:
        return {"status": "error", "message": "Transcription returned empty."}
    return {"status": "success", "text": text}


ui.expose_api("POST", "/api/transcribe", handle_transcribe_audio)


def handle_llm_status(payload: dict[str, Any] = None):
    return {"status": "success", "busy": llm_busy.is_set()}


def handle_llm_cancel(payload: dict[str, Any] = None):
    llm_cancel.set()
    return {"status": "success", "message": "LLM request cancelled."}


ui.expose_api("GET", "/api/llm/status", handle_llm_status)
ui.expose_api("POST", "/api/llm/cancel", handle_llm_cancel)

def _on_vision_comment(sid, data):
    return {"text": data.get("text", ""), "model": data.get("model", "llm")}

ui.on_message("vision_comment", _on_vision_comment)
if __name__ == "__main__":
    print("[KAEL BOOT] Systems online. Transmitting startup greeting...")
    speak_async("Kael online and fully operational! Ready when you are.")

    App.run()