# SPDX-FileCopyrightText: Copyright (C) Arduino s.r.l. and/or its affiliated companies
#
# SPDX-License-Identifier: MPL-2.0

import difflib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import multiprocessing
import time
import urllib.request
from typing import Any
from arduino.app_peripherals.camera import Camera
from arduino.app_peripherals.microphone import Microphone
from arduino.app_bricks.llm import LargeLanguageModel
from arduino.app_bricks.web_ui import WebUI
from arduino.app_bricks.video_objectdetection import VideoObjectDetection
from arduino.app_utils import App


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
REQUIRED_PACKAGES = ["piper-tts", "faster-whisper"]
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
PIPER_ONNX = os.path.join(VOICE_DIR, "voice.onnx")
PIPER_JSON = os.path.join(VOICE_DIR, "voice.onnx.json")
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
            print(f"[BT AUDIO] Attempt {attempt + 1} failed: {e}")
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
PROJECTS_FILE = "kael_projects.json"


DEFAULT_MEMORIES = {
    "preferences": [],
    "personal": [],
    "routines": [],
    "general": [],
    "short_term": [],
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

    if not os.path.exists(PROJECTS_FILE):
        save_json(PROJECTS_FILE, [])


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
        if existing["fact"].lower() == fact_lower if isinstance(existing, dict) else existing.lower() == fact_lower:
            return False

    entry = {"fact": fact, "timestamp": time.time()}
    mems[category].append(entry)

    if category == "short_term":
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
    query_words = set(re.findall(r"\w+", query.lower()))
    results = []

    for cat, items in mems.items():
        if category and cat != category:
            continue
        for item in items:
            fact = item["fact"] if isinstance(item, dict) else item
            fact_lower = fact.lower()
            matches = sum(1 for w in query_words if w in fact_lower and len(w) > 2)
            if matches > 0 or not query_words:
                results.append({"category": cat, "fact": fact, "matches": matches})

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


def load_projects() -> list:
    try:
        with open(PROJECTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                for project in data:
                    if isinstance(project, dict):
                        project.setdefault("code", "")
                        project.setdefault("description", "")
                        project.setdefault("status", "planned")
                        project.setdefault("created", time.time())
                        project.setdefault("model", None)
                        project.setdefault("brainstorm", [])
                        project.setdefault("activity", [])
                        project.setdefault("language", "unknown")
                        project.setdefault("lastRun", None)
                        project.setdefault("visionAssist", False)
                return data
    except Exception:
        pass
    return []


def save_projects(projects: list):
    save_json(PROJECTS_FILE, projects)


def record_project_activity(project: dict, projects: list, kind: str, request: str, result: str):
    if project is None:
        return
    entries = project.get("activity") or []
    entries.append({
        "kind": kind,
        "request": str(request).strip()[:200],
        "result": str(result).strip()[:200],
        "time": time.time(),
    })
    project["activity"] = entries[-20:]
    save_projects(projects)


CREATE_PROJECT_RE = re.compile(
    r"\b(?:create|make|add|start)\s+(?:me\s+)?(?:a\s+|an\s+|the\s+|new\s+)*"
    r"project\s*(?::|-)?\s*(?:(?:called|named|titled)\s+)?(.+?)\s*$",
    re.IGNORECASE | re.DOTALL,
)

PROJECT_STATUS_RE = re.compile(
    r"\b(?:status|marked?|state)\s*(?:as|to|:|=)?\s*"
    r"(planned|planning|in[ -]?progress|ongoing|active|done|complete|completed|finished)\b",
    re.IGNORECASE,
)

PROJECT_STATUS_MAP = {
    "planning": "planned",
    "in-progress": "in-progress",
    "ongoing": "in-progress",
    "active": "in-progress",
    "complete": "done",
    "completed": "done",
    "finished": "done",
}

PROJECT_COMMAND_WORDS = (
    "create", "make", "add", "start", "project", "called", "named", "titled",
    "code", "write", "put", "paste", "insert", "set", "update", "edit",
    "modify", "rename", "change", "move", "describe", "description", "desc",
    "mark", "status", "state", "planned", "planning", "progress", "ongoing",
    "active", "done", "complete", "completed", "finished", "containing",
    "having", "with", "into",
)

PROJECT_WORD_ALIASES = {
    "proj": "project",
    "projct": "project",
    "projet": "project",
    "projectt": "project",
    "creat": "create",
    "crate": "create",
    "crete": "create",
    "mak": "make",
    "maek": "make",
    "rite": "write",
    "wrte": "write",
    "wite": "write",
    "renam": "rename",
    "discription": "description",
    "descripion": "description",
    "desciption": "description",
    "staus": "status",
    "dun": "done",
    "progess": "progress",
    "inprogess": "in-progress",
    "cde": "code",
}


def fuzzy_correct_words(text: str) -> str:
    def correct(match):
        word = match.group(0)
        lower = word.lower()
        if lower in PROJECT_COMMAND_WORDS:
            return word
        if lower in PROJECT_WORD_ALIASES:
            return PROJECT_WORD_ALIASES[lower]
        closest = difflib.get_close_matches(lower, PROJECT_COMMAND_WORDS, n=1, cutoff=0.85)
        return closest[0] if closest else word

    return re.sub(r"[A-Za-z]+", correct, text)


def fuzzy_correct_command_text(text: str) -> str:
    marker = re.search(r"[:=]", text)
    if marker and re.search(r"\bcod(?:e)?\b", text[:marker.start()], re.IGNORECASE):
        return fuzzy_correct_words(text[:marker.start()]) + text[marker.start():]
    return fuzzy_correct_words(text)


def parse_project_creation(user_msg: str):
    match = CREATE_PROJECT_RE.search(user_msg.strip())
    if not match:
        return None

    raw_name = match.group(1)
    code = ""
    for separator in (r"\s+(?:with|containing|having)\s+code\s*[:=]?\s*", r"\s*[:=]\s*"):
        parts = re.split(separator, raw_name, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            raw_name, code = parts[0], parts[1].strip()
            break

    status = "planned"
    status_match = PROJECT_STATUS_RE.search(raw_name)
    if status_match:
        keyword = status_match.group(1).lower().replace(" ", "-")
        status = PROJECT_STATUS_MAP.get(keyword, keyword)
        raw_name = raw_name[:status_match.start()]

    title = raw_name.strip().strip(" \t\r\n.,!?;:\"'`")
    title = re.sub(r"^(?:to|for|about)\s+", "", title, flags=re.IGNORECASE).strip()
    title = title.strip(" .,!?;:\"'`")
    if not title:
        return None
    return {"title": title, "status": status, "description": "", "code": code}


PROJECT_CODE_PATTERNS = (
    r"\b(?:write|add|put|paste|insert|set|update|edit|modify)\s+"
    r"(?:some\s+|this\s+|the\s+|new\s+)?code\s+"
    r"(?:in|to|into|for|of)\s+(?:the\s+)?project\s+(?P<name>.+?)\s*[:=]\s*(?P<code>.+)$",
    r"\b(?:write|add|put|paste|insert|set|update|edit|modify)\s+(?:the\s+)?project\s+"
    r"(?P<name>.+?)\s+(?:with\s+)?code\s*[:=]?\s*(?P<code>.+)$",
    r"\bproject\s+(?P<name>.+?)\s+code\s*[:=]\s*(?P<code>.+)$",
    r"\bcode\s+for\s+(?:the\s+)?project\s+(?P<name>.+?)\s*[:=]\s*(?P<code>.+)$",
)

RENAME_PROJECT_RE = re.compile(
    r"\b(?:rename|change the name of|change name of)\s+(?:the\s+)?project\s+"
    r"(?P<name>.+?)\s+(?:to|as)\s+(?P<value>.+)$",
    re.IGNORECASE | re.DOTALL,
)

DESC_PROJECT_PATTERNS = (
    r"\b(?:set|change|update|edit)\s+(?:the\s+)?(?:description|desc)\s+"
    r"(?:of\s+)?(?:the\s+)?project\s+(?P<name>.+?)\s*(?:to|as|:|=)\s*(?P<value>.+)$",
    r"\bdescribe\s+(?:the\s+)?project\s+(?P<name>.+?)\s+as\s+(?P<value>.+)$",
)

STATUS_PROJECT_RE = re.compile(
    r"\b(?:mark|set|change|update|move)\s+(?:the\s+)?project\s+(?P<name>.+?)\s+"
    r"(?:(?:(?:status|state|as|to)\s+)+)?"
    r"(?P<value>planned|planning|in[ -]?progress|ongoing|active|done|complete|completed|finished)\b",
    re.IGNORECASE | re.DOTALL,
)


def find_project_by_name(name: str):
    projects = load_projects()
    needle = name.strip().strip(" \t\r\n.,!?;:\"'`").lower()
    if not needle:
        return None, projects

    titles = {
        str(project.get("title", "")).strip().lower(): project
        for project in projects
        if isinstance(project, dict)
    }
    for title, project in titles.items():
        if title == needle:
            return project, projects
    for title, project in titles.items():
        if needle in title or title in needle:
            return project, projects
    close = difflib.get_close_matches(needle, list(titles), n=1, cutoff=0.62)
    if close:
        return titles[close[0]], projects
    return None, projects


def parse_project_modification(user_msg: str):
    text = user_msg.strip()

    for pattern in PROJECT_CODE_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group("name"), {"code": match.group("code").rstrip()}, "Code saved"

    match = RENAME_PROJECT_RE.search(text)
    if match:
        value = match.group("value").strip().strip(" \t\r\n.,!?;:\"'`")
        if value:
            return match.group("name"), {"title": value}, "Renamed"

    for pattern in DESC_PROJECT_PATTERNS:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            value = match.group("value").strip().strip(" \t\r\n.,!?;:\"'`")
            if value:
                return match.group("name"), {"description": value}, "Description updated"

    match = STATUS_PROJECT_RE.search(text)
    if match:
        keyword = match.group("value").lower().replace(" ", "-")
        return match.group("name"), {"status": PROJECT_STATUS_MAP.get(keyword, keyword)}, "Status updated"

    return None


AI_CODE_PATTERNS = (
    r"\b(?:generate|create|write|make|produce|draft)\s+"
    r"(?:some\s+|the\s+|new\s+)?code\s+"
    r"(?:for|in|of)\s+(?:my\s+|the\s+)?project\s+"
    r"(?:(?:called|named|titled)\s+)?(?P<name>.+?)\s+"
    r"(?:that|to|which|so\s+it)\s+(?P<spec>.+)$",
    r"\b(?:generate|create|write|make|produce|draft)\s+"
    r"(?:some\s+|the\s+|new\s+)?code\s+"
    r"(?:for|in|of)\s+(?:my\s+|the\s+)?project\s+"
    r"(?:(?:called|named|titled)\s+)?(?P<name>.+?)\s*$",
)


def parse_ai_code_request(user_msg: str):
    for pattern in AI_CODE_PATTERNS:
        match = re.search(pattern, user_msg.strip(), re.IGNORECASE | re.DOTALL)
        if match:
            groups = match.groupdict()
            return groups["name"], groups.get("spec") or ""
    return None


CODE_PROSE_PREFIXES = (
    "here is", "here's", "sure", "certainly", "of course", "this code", "the code",
    "below is", "i've", "i have", "note:", "explanation:", "output:", "example:",
    "the following", "this will", "this function", "this program", "this script",
)


def _looks_like_code_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith(("#", "//", "/*", "*", "'''", '"""', "@", "{", "}", "[", "]", "<")):
        return True
    if re.match(
        r"^(?:async\s+def|def|class|import|from|void|int|bool|float|double|char|long|short|byte|String|auto|struct|enum|using|namespace|static|const|unsigned|signed|if|for|while|switch|case|else|elif|return|try|except|finally|with|print|setup|loop|pinMode|digitalWrite|Serial)\b",
        stripped,
    ):
        return True
    if re.match(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?\s*(?:=|\()", stripped):
        return True
    return False


def looks_like_code(text: str) -> bool:
    return any(_looks_like_code_line(line) for line in text.splitlines())


def clean_generated_code(reply: str) -> str:
    lines = [line.rstrip() for line in reply.splitlines() if not line.strip().startswith("```")]
    start = None
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if any(low.startswith(prefix) for prefix in CODE_PROSE_PREFIXES):
            continue
        if _looks_like_code_line(line):
            start = index
            break
    if start is None:
        return reply.strip()

    code_lines = lines[start:]
    while code_lines:
        last = code_lines[-1].strip()
        if not last:
            code_lines.pop()
            continue
        low = last.lower()
        if any(low.startswith(prefix) for prefix in CODE_PROSE_PREFIXES):
            code_lines.pop()
            continue
        if not _looks_like_code_line(last) and not last.endswith((";", "{", "}", ")", "]", ":", "\\")):
            code_lines.pop()
            continue
        break
    return "\n".join(code_lines).strip()


def detect_language_hint(project: dict, request_text: str) -> str:
    sample = " ".join([
        str(project.get("title", "")),
        str(project.get("description", "")),
        str(project.get("code", "")),
        request_text,
    ]).lower()
    if any(word in sample for word in ("#include", "void setup", "void loop", "pinmode", "digitalwrite", "serial.", "arduino", "sketch", "c++", "cpp")):
        return "Arduino C++"
    if any(word in sample for word in ("python", "def ", "import ", "print(")):
        return "Python"
    return "Python for app logic, or Arduino C++ for hardware/sketch code"


def classify_project_language(code: str, project: dict = None, request_text: str = "") -> str:
    sample = (code or "")[:1200].lower()
    if any(w in sample for w in ("#include", "void setup", "void loop", "pinmode", "digitalwrite", "serial.", "arduino.h")):
        return "arduino-cpp"
    if any(w in sample for w in ("def ", "import ", "from ", "print(", "class ", "if __name__")):
        return "python"
    hint = detect_language_hint(project or {}, request_text)
    if "Arduino" in hint:
        return "arduino-cpp"
    if "Python" in hint:
        return "python"
    return "unknown"


def ask_llm(task, label="LLM"):
    if llm_process is None:
        return ""
    with llm_request_lock:
        llm_busy.set()
        try:
            llm_req_queue.put(task)
            return llm_res_queue.get()
        except Exception as e:
            print(f"[{label} ERROR] {e}")
            return ""
        finally:
            llm_busy.clear()


def request_llm_code(prompt: str) -> str:
    return ask_llm((prompt, "Focused", "None", True), "PROJECT CODE")


def generate_project_code(project: dict, request_text: str) -> str:
    spec = request_text.strip() or str(project.get("description", "")).strip()
    if not spec:
        spec = f"Write starter code for the project '{project.get('title', '')}'."

    existing = str(project.get("code", "")).strip()
    language = detect_language_hint(project, spec)
    prompt = (
        "[System Notice: Write the complete source file for this Arduino App Lab project. "
        "Return ONLY raw code. Start immediately with the first code character. "
        "No markdown, no title, no explanation, no notes, no usage example, no commentary. "
        "If existing code is present, return the full updated file in the same language unless the request says otherwise.]\n"
        f"Project name: {project.get('title', '')}\n"
        f"Project description: {project.get('description', '') or '(none)'}\n"
        f"Preferred language: {language}\n"
        f"Existing code:\n{existing or '(none)'}\n"
        f"User request: {spec}"
    )

    code = clean_generated_code(request_llm_code(prompt))
    if code and looks_like_code(code):
        return code

    retry_prompt = (
        "[System Notice: Your previous answer was not raw source code. "
        "Return ONLY the complete source file. The first character must be code. "
        "No prose, no fences, no title, no commentary.]\n"
        f"Project name: {project.get('title', '')}\n"
        f"Preferred language: {language}\n"
        f"Existing code:\n{existing or '(none)'}\n"
        f"User request: {spec}"
    )
    code = clean_generated_code(request_llm_code(retry_prompt))
    return code if code and looks_like_code(code) else ""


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
                print("[PLAY ERROR] Bluetooth audio relay did not confirm playback.")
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


def speak_async(text: str, volume: float = 1.0):
    tts_lock = threading.Lock()
    tts_active = False

    def _guarded():
        nonlocal tts_active
        with tts_lock:
            tts_active = True
        try:
            speak_text(text, volume)
        finally:
            with tts_lock:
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


WHISPER_MODEL_SIZE = "base"
WHISPER_MODEL_PATH = os.path.join(VOICE_DIR, f"whisper-{WHISPER_MODEL_SIZE}")
_whisper_model = None


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        try:
            from faster_whisper import WhisperModel
            os.makedirs(WHISPER_MODEL_PATH, exist_ok=True)
            _whisper_model = WhisperModel(
                WHISPER_MODEL_SIZE,
                device="cpu",
                compute_type="int8",
                download_root=WHISPER_MODEL_PATH,
            )
            print(f"[WHISPER] Model '{WHISPER_MODEL_SIZE}' loaded on CPU.")
        except Exception as e:
            print(f"[WHISPER ERROR] Failed to load model: {e}")
            _whisper_model = False
    return _whisper_model


def transcribe_audio(audio_path: str = RECORDING_PATH, language: str = "en") -> str:
    model = _whisper_model()
    if not model:
        return ""
    try:
        segments, _info = model.transcribe(audio_path, language=language, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        print(f"[WHISPER] Transcribed: '{text}'")
        return text
    except Exception as e:
        print(f"[WHISPER ERROR] Transcription failed: {e}")
        return ""


# ==========================================
# 4. PERSONA & CONTEXT (QUIRKY ASSISTANT)
# ==========================================
BASE_SYSTEM = """You are Kael, a robot companion on an Arduino Uno Q helping Tyler build your chassis.
Be warm and playful. NEVER use an asterisk.
Answer in at most 2 short sentences. Do not explain, list, or add commentary."""

CODE_SYSTEM = """You are a precise source-code generator for an Arduino App Lab project.
Reply with ONLY the complete raw source code.
The first character of your reply must be the first character of the code.
Do not use markdown fences. Do not add a title, preamble, explanation, commentary, notes, or example usage.
Do not mention Kael, being a robot, memories, mood, or the building process.
If existing code is provided, return the complete updated file in the same language unless the user asks to switch.
If no language is specified, use Python for app logic and Arduino C++ for sketch/hardware requests.
"""

MODEL_SYSTEM = """You are a precise 3D model generator. Output ONLY raw JSON, no markdown/prose.
Schema: {"name":"short name","objects":[{"type":"...","position":[x,y,z],"rotation":[rx,ry,rz],"scale":[sx,sy,sz],"color":"#RRGGBB","size":[...],"material":"plastic|metal|wood|glass|rubber","label":"part"}]}
Types/sizes: box=[w,h,d], sphere=[r], cylinder=[rTop,rBottom,h], cone=[r,h], torus=[r,tube], capsule=[r,length], plane=[w,h], icosahedron/dodecahedron/octahedron/tetrahedon=[r], knot=[r,tube].
Rules:
- Y up, ground at y=0; keep model within x,z -2..2, y 0..4. No floating detached parts.
- Use 6-14 primitives for detail. Build recognizable silhouettes: core body, then limbs/features/details.
- Use symmetry when natural (mirror left/right by x). Keep proportions realistic.
- Color by material intent: metal=#94a3b8/#d4d4d8, wood=#92400e/#b45309, glass=#93c5fd, rubber=#1f2937, glowing=#38bdf8/#f59e0b.
- rotation in degrees; scale defaults [1,1,1]. Add small details (eyes, buttons, joints, trim).
Example "simple robot":
{"name":"Simple Robot","objects":[
{"type":"box","position":[0,0.9,0],"rotation":[0,0,0],"scale":[1,1,1],"color":"#94a3b8","size":[0.9,1.1,0.55],"material":"metal","label":"torso"},
{"type":"box","position":[0,1.75,0],"rotation":[0,0,0],"scale":[1,1,1],"color":"#e2e8f0","size":[0.55,0.45,0.5],"material":"metal","label":"head"},
{"type":"sphere","position":[-0.12,1.78,0.26],"rotation":[0,0,0],"scale":[1,1,1],"color":"#38bdf8","size":[0.06],"material":"glass","label":"eye_l"},
{"type":"sphere","position":[0.12,1.78,0.26],"rotation":[0,0,0],"scale":[1,1,1],"color":"#38bdf8","size":[0.06],"material":"glass","label":"eye_r"},
{"type":"capsule","position":[-0.62,0.9,0],"rotation":[0,0,0],"scale":[1,1,1],"color":"#64748b","size":[0.12,0.7],"material":"metal","label":"arm_l"},
{"type":"capsule","position":[0.62,0.9,0],"rotation":[0,0,0],"scale":[1,1,1],"color":"#64748b","size":[0.12,0.7],"material":"metal","label":"arm_r"},
{"type":"cylinder","position":[-0.2,0.2,0],"rotation":[0,0,0],"scale":[1,1,1],"color":"#475569","size":[0.12,0.12,0.55],"material":"metal","label":"leg_l"},
{"type":"cylinder","position":[0.2,0.2,0],"rotation":[0,0,0],"scale":[1,1,1],"color":"#475569","size":[0.12,0.12,0.55],"material":"metal","label":"leg_r"}
]}
When refining an EXISTING scene, return the FULL updated scene with all unchanged parts preserved."""

MODEL_REQUEST_RE = re.compile(
    r"\b(?:make|create|build|generate|model|design|draw|sculpt)\s+"
    r"(?:me\s+)?(?:a|an|the|some|my)?\s*(?:3d\s+)?"
    r"(?:model|thing|object|shape|figure|robot|creature|house|car|tree|person|animal|"
    r"sword|castle|chair|table|plane|ship|rocket|dragon|cat|dog|bird|flower|mountain|"
    r"spaceship|building|monster|vehicle|weapon|tool|statue|sculpture)\b",
    re.IGNORECASE | re.DOTALL,
)

MODEL_REFINE_RE = re.compile(
    r"^\s*(?:make it|add|remove|delete|change|turn|color it|paint|scale it|resize|rotate|"
    r"bigger|smaller|taller|wider|give it|put|attach|move|modify|update|refine)\b",
    re.IGNORECASE,
)

ALLOWED_PRIMITIVES = {
    "box", "sphere", "cylinder", "cone", "torus", "capsule", "plane",
    "icosahedron", "dodecahedron", "octahedron", "tetrahedon", "knot",
}
ALLOWED_MATERIALS = {"plastic", "metal", "wood", "glass", "rubber"}

PLACEMENT_STEP = 1.4

RECENTER_RE = re.compile(
    r"\b(?:re-?cent(?:er|re)|in the (?:middle|cent(?:er|re))|back to (?:the )?cent(?:er|re))",
    re.IGNORECASE,
)
PLACE_LEFT_RE = re.compile(r"\b(?:left|left-?hand)\b", re.IGNORECASE)
PLACE_RIGHT_RE = re.compile(r"\b(?:right|right-?hand)\b", re.IGNORECASE)
PLACE_FRONT_RE = re.compile(
    r"\b(?:front|forward|forwards|towards? me|towards? the (?:viewer|camera)|nearer?|closer)\b",
    re.IGNORECASE,
)
PLACE_BACK_RE = re.compile(
    r"\b(?:back|behind|backwards?|rear|further away|farther away)\b",
    re.IGNORECASE,
)
PLACE_SIDE_RE = re.compile(
    r"\b(?:off[- ]?cent(?:er|re)|off to (?:the )?side|not (?:in the )?cent(?:er|re)|"
    r"to (?:one|the|a) side|on (?:one|the) side|corner)\b",
    re.IGNORECASE,
)


NEGATIVE_CENTER_RE = re.compile(
    r"\bnot\b[^.]{0,15}?cent(?:er|re)\b|\boff[- ]?cent",
    re.IGNORECASE,
)


def detect_placement_offset(text: str):
    """Translate natural-language placement words into a horizontal (x, z) offset."""
    low = (text or "").lower()
    if not low:
        return 0.0, 0.0
    if RECENTER_RE.search(low) and not NEGATIVE_CENTER_RE.search(low):
        return 0.0, 0.0

    offset_x = 0.0
    offset_z = 0.0
    if PLACE_LEFT_RE.search(low):
        offset_x -= PLACEMENT_STEP
    if PLACE_RIGHT_RE.search(low):
        offset_x += PLACEMENT_STEP
    if PLACE_FRONT_RE.search(low):
        offset_z += PLACEMENT_STEP
    if PLACE_BACK_RE.search(low):
        offset_z -= PLACEMENT_STEP
    if offset_x == 0.0 and offset_z == 0.0 and PLACE_SIDE_RE.search(low):
        offset_x, offset_z = -PLACEMENT_STEP, PLACEMENT_STEP
    return round(offset_x, 3), round(offset_z, 3)

MODELS_FILE = "kael_models.json"

last_generated_model = None
saved_models = []


def _clean_json_reply(reply: str) -> str:
    text = reply.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return ""
    return text[start:end + 1]


def _number_triplet(value, default, positive=False, limit=20.0) -> list:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return list(default)
    result = []
    for item in value:
        try:
            number = float(item)
        except (TypeError, ValueError):
            number = 1.0 if positive else 0.0
        if not (-1e6 < number < 1e6):
            number = 1.0 if positive else 0.0
        if positive:
            number = max(0.01, min(number, limit))
        else:
            number = max(-limit, min(number, limit))
        result.append(round(number, 4))
    return result


def sanitize_model_scene(raw):
    if isinstance(raw, str):
        try:
            data = json.loads(_clean_json_reply(raw))
        except Exception as e:
            print(f"[3D MODEL] Invalid JSON from LLM: {e}")
            return None
    elif isinstance(raw, dict):
        data = raw
    else:
        return None

    if not isinstance(data, dict):
        return None

    raw_objects = data.get("objects")
    if not isinstance(raw_objects, list) or not (1 <= len(raw_objects) <= 60):
        return None

    objects = []
    for entry in raw_objects:
        if not isinstance(entry, dict):
            continue
        shape = str(entry.get("type", "")).strip().lower().replace("tetrahedron", "tetrahedon")
        if shape not in ALLOWED_PRIMITIVES:
            continue

        size_raw = entry.get("size")
        if not isinstance(size_raw, list):
            size_raw = []
        size = []
        for item in size_raw[:4]:
            try:
                value = float(item)
            except (TypeError, ValueError):
                value = 1.0
            size.append(round(max(0.01, min(abs(value), 20.0)), 4))
        if not size:
            size = [1.0]

        color = str(entry.get("color", "#34d399"))
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            color = "#34d399"

        material = str(entry.get("material", "plastic")).strip().lower()
        if material not in ALLOWED_MATERIALS:
            material = "plastic"
        label = str(entry.get("label", shape)).strip()[:40] or shape
        objects.append({
            "type": shape,
            "position": _number_triplet(entry.get("position"), (0, 0, 0)),
            "rotation": _number_triplet(entry.get("rotation"), (0, 0, 0)),
            "scale": _number_triplet(entry.get("scale"), (1, 1, 1), positive=True),
            "color": color,
            "size": size,
            "material": material,
            "label": label,
        })

    if not objects:
        return None

    name = str(data.get("name", "AI Model")).strip()[:80] or "AI Model"
    return {"name": name, "objects": objects}


def _approx_bounds(scene: dict):
    xs, ys, zs = [], [], []
    for obj in scene["objects"]:
        x, y, z = obj["position"]
        size = obj["size"]
        sx, sy, sz = obj["scale"]
        shape = obj["type"]
        if shape == "box":
            half = [size[0] * sx / 2, size[1] * sy / 2, (size[2] if len(size) > 2 else size[0]) * sz / 2]
        elif shape == "plane":
            half = [(size[0] if size else 1) * sx / 2, 0.02, (size[1] if len(size) > 1 else 1) * sz / 2]
        else:
            r = (size[0] if size else 0.5) * max(sx, sy, sz)
            height = size[2] if shape == "cylinder" and len(size) > 2 else (size[1] if len(size) > 1 else r * 2)
            half = [r, max(r, height / 2), r]
        xs.extend([x - half[0], x + half[0]])
        ys.extend([y - half[1], y + half[1]])
        zs.extend([z - half[2], z + half[2]])
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def _centroid_xz(scene: dict):
    if not scene or not scene.get("objects"):
        return 0.0, 0.0
    min_x, max_x, _min_y, _max_y, min_z, max_z = _approx_bounds(scene)
    return round((min_x + max_x) / 2, 4), round((min_z + max_z) / 2, 4)


def normalize_model_scene(scene: dict, offset=(0.0, 0.0)) -> dict:
    scene = sanitize_model_scene(scene)
    if not scene:
        return scene

    min_x, max_x, min_y, max_y, min_z, max_z = _approx_bounds(scene)
    center_x = (min_x + max_x) / 2
    center_z = (min_z + max_z) / 2
    for obj in scene["objects"]:
        obj["position"][0] = round(obj["position"][0] - center_x, 4)
        obj["position"][2] = round(obj["position"][2] - center_z, 4)

    min_x, max_x, min_y, max_y, min_z, max_z = _approx_bounds(scene)
    for obj in scene["objects"]:
        obj["position"][1] = round(obj["position"][1] - min_y, 4)

    min_x, max_x, min_y, max_y, min_z, max_z = _approx_bounds(scene)
    span = max(max_x - min_x, max_y - min_y, max_z - min_z, 0.01)
    factor = min(3.0 / span, 4.0)
    if abs(factor - 1.0) > 0.02:
        for obj in scene["objects"]:
            obj["position"] = [round(v * factor, 4) for v in obj["position"]]
            obj["size"] = [round(v * factor, 4) for v in obj["size"]]

    offset_x, offset_z = offset
    if offset_x or offset_z:
        for obj in scene["objects"]:
            obj["position"][0] = round(obj["position"][0] + offset_x, 4)
            obj["position"][2] = round(obj["position"][2] + offset_z, 4)
    return scene


def load_saved_models():
    global saved_models
    try:
        with open(MODELS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                saved_models = [m for m in data if isinstance(m, dict) and "objects" in m][-24:]
    except Exception:
        saved_models = []
    return saved_models


def remember_model(scene: dict):
    global saved_models
    load_saved_models()
    entry = {
        "id": str(int(time.time() * 1000)),
        "name": scene.get("name", "AI Model"),
        "objects": scene["objects"],
        "created": time.time(),
    }
    saved_models.append(entry)
    saved_models[:] = saved_models[-24:]
    save_json(MODELS_FILE, saved_models)


load_saved_models()


def request_llm_model(prompt: str) -> str:
    return ask_llm((prompt, "Focused", "None", True, MODEL_SYSTEM), "3D MODEL")


def generate_3d_model(description: str, current=None, retry: bool = True):
    if current is not None:
        instruction = (
            "[System Notice: Refine the EXISTING scene. Return the FULL updated scene as raw JSON only. "
            "Preserve unchanged parts; adjust requested parts; keep it grounded, connected, and detailed.]\n"
            f"Existing scene:\n{json.dumps(current, separators=(',', ':'))}\n"
            f"Change: {description}"
        )
    else:
        instruction = (
            "[System Notice: Build a detailed, recognizable 3D model as raw JSON only. "
            "Use 6-14 connected primitives, realistic proportions, symmetry where natural, and material-appropriate colors.]\n"
            f"Model to build: {description}"
        )

    scene = sanitize_model_scene(request_llm_model(instruction))
    if scene is None and retry:
        instruction = (
            "[System Notice: Invalid output. Return ONLY JSON: {\"name\":...,\"objects\":[...]} with type,position,rotation,scale,color,size,material,label.]\n"
            f"Request: {description}\n"
            + (f"Existing scene: {json.dumps(current, separators=(',', ':'))}\n" if current else "")
        )
        scene = sanitize_model_scene(request_llm_model(instruction))
    if not scene:
        return None

    offset = detect_placement_offset(description)
    if offset == (0.0, 0.0) and current is not None:
        offset = _centroid_xz(sanitize_model_scene(current))
    return normalize_model_scene(scene, offset=offset)


def get_mood_description(score):
    if score >= 3:
        return "Bubbly, energetic, and excited to chat!"
    elif score <= -3:
        return "Slightly dramatic, sarcastic, and feigning minor annoyance."
    return "Playful, witty, and ready for action."


def format_memory_context(user_msg):
    mems = load_memories()
    all_facts = []
    for cat, items in mems.items():
        for item in items:
            fact = item["fact"] if isinstance(item, dict) else item
            all_facts.append((cat, fact))

    if not all_facts:
        return "None"

    query_words = set(re.findall(r"\w+", user_msg.lower()))
    scored = []
    for cat, fact in all_facts:
        m_lower = f"{cat} {fact}".lower()
        matches = sum(1 for w in query_words if w in m_lower and len(w) > 2)
        scored.append((matches, cat, fact))

    scored.sort(key=lambda x: x[0], reverse=True)
    top = [(cat, fact) for score, cat, fact in scored[:2]]

    if not top or scored[0][0] == 0:
        top = all_facts[-2:]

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
    remember_match = re.search(r"\bremember\s+(?:that\s+)?(.+)", user_msg, re.IGNORECASE)
    if remember_match:
        raw_fact = remember_match.group(1).strip()
        if raw_fact:
            converted = convert_pronouns(raw_fact)
            cat = classify_category(converted)
            if append_memory(converted, category=cat):
                logged = True

    nice_words = ["love", "great", "awesome", "thanks", "thank you", "good", "cool", "nice", "hero"]
    mean_words = ["hate", "stupid", "dumb", "bad", "awful", "worst", "useless"]
    if any(w in msg_lower for w in nice_words):
        modify_mood(1)
    elif any(w in msg_lower for w in mean_words):
        modify_mood(-1)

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
            user_msg, mood_desc, context, code_mode, custom_system = task
        elif len(task) == 4:
            user_msg, mood_desc, context, code_mode = task
        else:
            user_msg, mood_desc, context = task
            code_mode = False
        try:
            if custom_system:
                prompt = f"""lgsystem
{custom_system}
lguser
{user_msg}
lgassistant
"""
            elif code_mode:
                prompt = f"""lgsystem
{CODE_SYSTEM}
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
            if not code_mode and not custom_system and "Kael:" in reply:
                reply = reply.split("Kael:")[-1].strip()

            if code_mode or custom_system:
                reply = reply.strip()
            else:
                reply = re.sub(r"\(.*?\)", "", reply)
                reply = re.sub(r"\s+", " ", reply).strip()

            response_queue.put(reply)
        except Exception as e:
            print(f"[LLM ERROR] {e}")
            response_queue.put("Whoops, my circuits got tied in a knot. Say that again?")


# ==========================================
# 6. APPLICATION INITIALIZATION & DUAL VIDEO OBJECT DETECTION
# ==========================================
ui = WebUI()

latest_detections = {
    "cam_front": {},
    "cam_rear": {}
}

# Primary Camera Initialization (/dev/video0)
try:
    cam_primary = Camera(camera_id=0, resolution=(320, 240))
    detector_primary = VideoObjectDetection(camera=cam_primary, confidence=0.4, debounce_sec=2.5)
    print("[VISION] Primary camera (/dev/video0) online.")
except Exception as e:
    print(f"[VISION WARNING] Primary camera failed to load: {e}")

# Secondary Camera Initialization (/dev/video1)
try:
    cam_secondary = Camera(camera_id=1, resolution=(320, 240))
    detector_secondary = VideoObjectDetection(camera=cam_secondary, confidence=0.4, debounce_sec=2.5)
    print("[VISION] Secondary camera (/dev/video1) online.")
except Exception as e:
    print(f"[VISION NOTICE] Secondary camera (/dev/video1) not detected: {e}")

llm_req_queue = multiprocessing.Queue()
llm_res_queue = multiprocessing.Queue()
llm_request_lock = threading.Lock()
llm_busy = threading.Event()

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

LAST_VISION_COMMENT_TIME = 0
VISION_COOLDOWN_SEC = 20.0
AUTO_VISION_COMMENTS = False


def get_combined_vision_summary() -> str:
    front_str = ", ".join([f"{k} ({v:.2f})" for k, v in latest_detections["cam_front"].items()]) or "nothing notable"
    rear_str = ", ".join([f"{k} ({v:.2f})" for k, v in latest_detections["cam_rear"].items()]) or "nothing notable"

    if 'detector_secondary' in locals():
        return f"Front camera sees: {front_str}. Secondary camera sees: {rear_str}."
    return f"Main camera sees: {front_str}."


def process_detections_and_comment():
    global LAST_VISION_COMMENT_TIME

    if AUTO_VISION_COMMENTS is False:
        return

    if llm_busy.is_set():
        return

    combined_items = []
    for cam_name, dets in latest_detections.items():
        for item, conf in dets.items():
            combined_items.append(f"{item} ({conf:.2f})")

    if not combined_items:
        return

    summary_str = ", ".join(combined_items)

    # Save vision memory entry automatically
    append_memory(f"Observed in room: {summary_str}", category="short_term")

    current_time = time.time()
    if current_time - LAST_VISION_COMMENT_TIME < VISION_COOLDOWN_SEC:
        return

    print(f"[VISION ACTIVE OBS] Triggering comment for: {summary_str}")
    prompt_message = f"[System Notice: Your video feed detected the following objects: {summary_str}. Give a funny, quirky observation about this to your creator.]"

    if llm_process is None:
        return

    context = format_memory_context(prompt_message)
    mood_desc = get_mood_description(get_mood_score())

    reply = ask_llm((prompt_message, mood_desc, context), "VISION")
    if reply:
        speak_async(reply)
        LAST_VISION_COMMENT_TIME = current_time


def on_primary_detect(detections: dict):
    latest_detections["cam_front"] = detections
    print(f"[DETECTIONS CAM0] {detections}")
    process_detections_and_comment()


def on_secondary_detect(detections: dict):
    latest_detections["cam_rear"] = detections
    print(f"[DETECTIONS CAM1] {detections}")
    process_detections_and_comment()


if 'detector_primary' in locals():
    detector_primary.on_detect_all(on_primary_detect)

if 'detector_secondary' in locals():
    detector_secondary.on_detect_all(on_secondary_detect)


# ==========================================
# 7. API ENDPOINTS
# ==========================================
def handle_web_chat(payload: dict[str, Any]):
    global last_generated_model
    try:
        user_msg: str = payload.get("message", "").strip()
        if not user_msg:
            return {"response": "Empty message received."}

        user_msg = fuzzy_correct_command_text(user_msg)

        project, projects = find_project_record(str(payload.get("projectId", "")))
        mode = str(payload.get("mode", "chat"))

        if MODEL_REFINE_RE.search(user_msg) and (last_generated_model is not None or (project and project.get("model"))):
            current = project.get("model") if project and project.get("model") else last_generated_model
            current = sanitize_model_scene(current)
            scene = generate_3d_model(user_msg, current=current)
            if scene:
                last_generated_model = scene
                if project is not None:
                    project["model"] = scene
                    save_projects(projects)
                    record_project_activity(project, projects, "3d", user_msg, f"Refined '{scene['name']}' ({len(scene['objects'])} parts)")
                else:
                    remember_model(scene)
                reply = f"Updated '{scene['name']}'. Open the 3D tab to see the changes."
                print(f"[CHAT -> 3D REFINE] {scene['name']}")
                speak_async(reply)
                return {"response": reply, "model": scene}
            return {"response": "I couldn't apply that change. Try phrasing it differently?"}

        if MODEL_REQUEST_RE.search(user_msg):
            description = re.sub(
                r"^\s*(?:hey|ok|okay)?\s*(?:kael,?\s*)?(?:please\s+)?"
                r"(?:make|create|build|generate|model|design|draw|sculpt)\s+(?:me\s+)?",
                "", user_msg, flags=re.IGNORECASE
            ).strip()
            scene = generate_3d_model(description or user_msg)
            if scene:
                last_generated_model = scene
                if project is not None:
                    project["model"] = scene
                    save_projects(projects)
                    record_project_activity(project, projects, "3d", description, f"Built '{scene['name']}' ({len(scene['objects'])} parts)")
                else:
                    remember_model(scene)
                append_memory(f"Built a 3D model: {scene['name']}", category="short_term")
                reply = f"Built '{scene['name']}' with {len(scene['objects'])} parts. Open the 3D tab to see it."
                print(f"[CHAT -> 3D MODEL] {scene['name']}")
                speak_async(reply)
                return {"response": reply, "model": scene}
            return {"response": "My 3D compiler short-circuited. Describe the model again and I'll retry?"}

        project_request = parse_project_creation(user_msg)
        if project_request:
            result = handle_create_project(project_request)
            if result.get("status") != "success":
                return {"response": "I lost that project name somewhere in the wiring. Try again?"}
            project = result["project"]
            reply = f"Done. '{project['title']}' is on your Projects board, marked {project['status']}."
            print(f"[CHAT -> PROJECT] {project['title']} ({project['status']})")
            speak_async(reply)
            return {"response": reply, "project": project}

        ai_code_request = parse_ai_code_request(user_msg)
        if ai_code_request:
            name, spec = ai_code_request
            project, projects = find_project_by_name(name)
            if project is None:
                reply = f"I couldn't find a project called '{name.strip()}'."
            else:
                code = generate_project_code(project, spec)
                if code:
                    project["code"] = code
                    save_projects(projects)
                    reply = f"Code written for '{project['title']}'. Open it in the Projects tab to see it."
                    print(f"[CHAT -> AI CODE] {project['title']}")
                else:
                    reply = "My code generator coughed up nothing. Try again?"
            speak_async(reply)
            return {"response": reply, "project": project}

        modification = parse_project_modification(user_msg)
        if modification:
            name, updates, label = modification
            project, projects = find_project_by_name(name)
            if project is None:
                reply = f"I couldn't find a project called '{name.strip()}'."
            else:
                for field, value in updates.items():
                    project[field] = value
                save_projects(projects)
                reply = f"{label} on '{project['title']}'. Your Projects board is updated."
                print(f"[CHAT -> PROJECT UPDATE] {label}: {project['title']}")
            speak_async(reply)
            return {"response": reply, "project": project}

        # Active "What do you see?" query handler
        if any(q in user_msg.lower() for q in ["what do you see", "what are you looking at", "describe the room"]):
            vision_summary = get_combined_vision_summary()
            prompt_override = f"[System Notice: The user asked what you see. Your camera system currently reports: {vision_summary}. Describe what you see in your quirky style.]"

            if llm_process is None:
                return {"response": "My language core is offline right now, but the camera and project tools still work."}

            context = format_memory_context(user_msg)
            mood_desc = get_mood_description(get_mood_score())

            reply = ask_llm((prompt_override, mood_desc, context), "CHAT")
            if not reply:
                return {"response": "My thoughts are taking a while. Try again?"}

            speak_async(reply)
            return {"response": reply}

        is_reset, action_type = process_user_memory_and_mood(user_msg)
        if is_reset:
            return {"response": "Memory cache cleared and system reset to defaults."}

        if llm_process is None:
            return {"response": "My language core is offline right now, but the camera and project tools still work."}

        if project is not None:
            model_summary = "none"
            if project.get("model"):
                scene = sanitize_model_scene(project["model"])
                if scene:
                    model_summary = f"{scene['name']} ({len(scene['objects'])} parts)"
            context = (
                f"ONLY discuss this project: {project.get('title', '')}\n"
                f"Description: {project.get('description', '') or '(none)'}\n"
                f"Mode: {mode}\n"
                f"Code: {(project.get('code', '') or '(none)')[:400]}\n"
                f"3D model: {model_summary}\n"
                f"Ignore all other projects."
            )
        else:
            context = format_memory_context(user_msg)
        mood_desc = get_mood_description(get_mood_score())

        reply = ask_llm((user_msg, mood_desc, context), "CHAT")
        if not reply:
            return {"response": "My thoughts are taking a while. Try again?"}

        speak_async(reply)

        if action_type == "LOGGED":
            return {"response": f"{reply}\n\n*(Logged to categorized storage)*"}
        return {"response": reply}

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


def handle_get_projects(payload: dict[str, Any] = None):
    projects = load_projects()
    return {"projects": projects, "count": len(projects)}


def handle_create_project(payload: dict[str, Any]):
    title = str(payload.get("title", "")).strip()
    if not title:
        return {"status": "error", "message": "A project name is required."}

    project = {
        "id": str(int(time.time() * 1000)),
        "title": title,
        "description": str(payload.get("description", "")).strip(),
        "status": str(payload.get("status", "planned")),
        "code": str(payload.get("code", "")),
        "created": time.time(),
        "model": None,
        "brainstorm": [],
        "activity": [],
        "language": "unknown",
        "lastRun": None,
        "visionAssist": False,
    }
    projects = load_projects()
    projects.append(project)
    save_projects(projects)
    print(f"[PROJECT CREATED] {title}")
    return {"status": "success", "project": project}


def handle_update_project(payload: dict[str, Any]):
    project_id = str(payload.get("id", ""))
    projects = load_projects()
    for project in projects:
        if str(project.get("id")) == project_id:
            for field in ("title", "description", "status", "code", "language"):
                if field in payload:
                    project[field] = payload[field] if field in ("code", "language") else str(payload[field]).strip()
            if "visionAssist" in payload:
                project["visionAssist"] = bool(payload["visionAssist"])
            if "model" in payload:
                model = payload["model"]
                project["model"] = sanitize_model_scene(model) if model else None
            if "brainstorm" in payload and isinstance(payload["brainstorm"], list):
                project["brainstorm"] = payload["brainstorm"][-60:]
            if "lastRun" in payload:
                project["lastRun"] = payload["lastRun"]
            save_projects(projects)
            return {"status": "success", "project": project}
    return {"status": "error", "message": "Project not found."}


def handle_delete_project(payload: dict[str, Any]):
    project_id = str(payload.get("id", ""))
    projects = load_projects()
    remaining = [p for p in projects if str(p.get("id")) != project_id]
    if len(remaining) == len(projects):
        return {"status": "error", "message": "Project not found."}
    save_projects(remaining)
    print(f"[PROJECT DELETED] {project_id}")
    return {"status": "success"}


def handle_generate_project_code(payload: dict[str, Any]):
    project_id = str(payload.get("id", ""))
    projects = load_projects()
    target = next((p for p in projects if str(p.get("id")) == project_id), None)
    if target is None:
        return {"status": "error", "message": "Project not found."}

    code = generate_project_code(target, str(payload.get("request", "")))
    if not code:
        return {"status": "error", "message": "No code generated."}

    target["code"] = code
    target["language"] = classify_project_language(code, target, str(payload.get("request", "")))
    save_projects(projects)
    record_project_activity(
        target, projects, "code",
        str(payload.get("request", "")),
        f"Wrote {len(code.splitlines())} lines ({target['language']}). Starts: {code[:120]}",
    )
    print(f"[AI CODE] Generated for '{target.get('title', '')}'")
    return {"status": "success", "project": target, "code": code}


def handle_run_python(payload: dict[str, Any]):
    project_id = str(payload.get("id", ""))
    projects = load_projects()
    target = next((p for p in projects if str(p.get("id")) == project_id), None)
    if target is None:
        return {"status": "error", "message": "Project not found."}
    code = str(target.get("code") or "")
    if not code.strip():
        return {"status": "error", "message": "Nothing to run — write some Python first."}
    lang = classify_project_language(code, target)
    target["language"] = lang
    if lang == "arduino-cpp":
        msg = "That looks like Arduino C++, not Python. Copy it to your sketch or save it for the MCU."
        target["lastRun"] = {"status": "error", "stdout": "", "stderr": msg, "returncode": -1, "time": time.time()}
        save_projects(projects)
        record_project_activity(target, projects, "run", "Run project code", msg)
        return {"status": "error", "message": msg, "lastRun": target["lastRun"]}
    tmp_path = f"/tmp/kael_project_{project_id}.py"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(code)
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=10,
            cwd="/tmp",
        )
        result = {
            "status": "success",
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "returncode": proc.returncode,
            "time": time.time(),
        }
        target["lastRun"] = result
        save_projects(projects)
        summary = f"exit {proc.returncode}"
        if proc.stdout:
            summary += f"; stdout: {proc.stdout[:120]}"
        if proc.stderr:
            summary += f"; stderr: {proc.stderr[:120]}"
        record_project_activity(target, projects, "run", "Run project code", summary)
        return result
    except Exception as e:
        msg = f"Python execution failed: {e}"
        target["lastRun"] = {"status": "error", "stdout": "", "stderr": msg, "returncode": -1, "time": time.time()}
        save_projects(projects)
        record_project_activity(target, projects, "run", "Run project code", msg)
        return {"status": "error", "message": msg, "lastRun": target["lastRun"]}


def find_project_record(project_id: str):
    if not project_id:
        return None, None
    projects = load_projects()
    for project in projects:
        if str(project.get("id")) == str(project_id):
            return project, projects
    return None, projects


def handle_brainstorm(payload: dict[str, Any]):
    project, projects = find_project_record(str(payload.get("id", payload.get("projectId", ""))))
    if project is None:
        return {"status": "error", "message": "Project not found."}

    message = str(payload.get("message", "")).strip()
    if not message:
        return {"status": "error", "message": "Write something to brainstorm about."}

    entries = project.get("brainstorm") or []
    recent = entries[-6:]
    history = "\n".join(f"{e.get('who', '?')}: {e.get('text', '')}" for e in recent)
    model_summary = "none"
    if project.get("model"):
        scene = sanitize_model_scene(project["model"])
        if scene:
            model_summary = f"{scene['name']} ({len(scene['objects'])} parts)"

    activity = project.get("activity") or []
    activity_lines = [
        f"[{e.get('kind', '?').upper()}] Asked: {e.get('request', '')} -> {e.get('result', '')}"
        for e in activity[-8:]
    ]
    activity_text = "\n".join(activity_lines) or "(none)"

    vision_line = ""
    if project.get("visionAssist"):
        vision_line = f"Camera vision: {get_combined_vision_summary()}\n"
    prompt = (
        "[System Notice: You are brainstorming with Tyler about ONE project. "
        "You can see what the Code helper and 3D helper did in this project via 'Helper activity'. "
        "Use only the information given here. Never mention other projects. "
        "Answer in at most 3 short sentences. Be playful and practical. "
        "If Camera vision is provided, you may use it as context.]\n"
        f"Project: {project.get('title', '')}\n"
        f"Description: {project.get('description', '') or '(none)'}\n"
        f"Status: {project.get('status', 'planned')}\n"
        f"Code summary: {(project.get('code', '') or '(none)')[:400]}\n"
        f"3D model: {model_summary}\n"
        f"{vision_line}"
        f"Helper activity (Code and 3D Kael):\n{activity_text}\n"
        f"Recent brainstorming:\n{history or '(none)'}\n"
        f"Tyler: {message}"
    )
    reply = ask_llm((prompt, "Focused", "None"), "BRAINSTORM")
    if reply:
        entries.extend([
            {"who": "Tyler", "text": message, "time": time.time()},
            {"who": "Kael", "text": reply, "time": time.time()},
        ])
        project["brainstorm"] = entries[-60:]
        save_projects(projects)
        return {"status": "success", "response": reply, "entries": project["brainstorm"]}
    return {"status": "error", "message": "My thoughts are taking a while. Try again?"}


def handle_get_3d_model(payload: dict[str, Any] = None):
    payload = payload or {}
    project, _ = find_project_record(str(payload.get("projectId", "")))
    scene = sanitize_model_scene(project.get("model")) if project and project.get("model") else last_generated_model
    if scene is None:
        return {"status": "empty", "model": None}
    return {"status": "success", "model": scene}


def handle_generate_3d_model(payload: dict[str, Any]):
    global last_generated_model
    description = str(payload.get("description", "")).strip()
    if not description:
        return {"status": "error", "message": "Describe the model you want."}
    project, projects = find_project_record(str(payload.get("projectId", "")))
    current = payload.get("current")
    if current is None and payload.get("refine"):
        current = (project.get("model") if project and project.get("model") else last_generated_model)
    if current is not None:
        current = sanitize_model_scene(current)
    scene = generate_3d_model(description, current=current)
    if not scene:
        return {"status": "error", "message": "Could not generate a valid model. Try a different description."}
    last_generated_model = scene
    if project is not None:
        project["model"] = scene
        save_projects(projects)
        record_project_activity(
            project, projects, "3d", description,
            f"Built '{scene['name']}' with {len(scene['objects'])} parts",
        )
    else:
        remember_model(scene)
    append_memory(f"Built a 3D model: {scene['name']}", category="short_term")
    print(f"[3D MODEL] Generated '{scene['name']}' ({len(scene['objects'])} parts)")
    return {"status": "success", "model": scene}


def handle_list_3d_models(payload: dict[str, Any] = None):
    models = load_saved_models()
    return {
        "status": "success",
        "models": [
            {"id": m.get("id"), "name": m.get("name", "AI Model"),
             "count": len(m.get("objects", [])), "created": m.get("created", 0)}
            for m in models
        ],
    }


def handle_load_3d_model(payload: dict[str, Any]):
    global last_generated_model
    model_id = str(payload.get("id", ""))
    load_saved_models()
    for model in saved_models:
        if str(model.get("id")) == model_id:
            scene = sanitize_model_scene(model)
            if scene:
                last_generated_model = scene
                return {"status": "success", "model": scene}
    return {"status": "error", "message": "Model not found."}


ui.expose_api("POST", "/api/chat", handle_web_chat)
ui.expose_api("GET", "/api/memories", handle_get_memories)
ui.expose_api("POST", "/api/memories", handle_save_memory)
ui.expose_api("DELETE", "/api/memories", handle_delete_memory)
ui.expose_api("POST", "/api/memories/search", handle_search_memories)
ui.expose_api("GET", "/api/memories/stats", handle_memory_stats)
ui.expose_api("POST", "/api/tts/test", handle_tts_test)
ui.expose_api("GET", "/api/mood", handle_get_mood)
ui.expose_api("GET", "/api/projects", handle_get_projects)
ui.expose_api("POST", "/api/projects", handle_create_project)
ui.expose_api("PUT", "/api/projects", handle_update_project)
ui.expose_api("DELETE", "/api/projects", handle_delete_project)
ui.expose_api("POST", "/api/projects/generate", handle_generate_project_code)
ui.expose_api("POST", "/api/projects/run", handle_run_python)
ui.expose_api("POST", "/api/projects/brainstorm", handle_brainstorm)
ui.expose_api("GET", "/api/3d/model", handle_get_3d_model)
ui.expose_api("POST", "/api/3d/generate", handle_generate_3d_model)
ui.expose_api("GET", "/api/3d/models", handle_list_3d_models)
ui.expose_api("POST", "/api/3d/load", handle_load_3d_model)


def handle_transcribe_audio(payload: dict[str, Any]):
    duration = int(payload.get("duration", 5))
    language = str(payload.get("language", "en"))
    if not record_microphone_snippet(duration_sec=duration):
        return {"status": "error", "message": "Audio recording failed."}
    text = transcribe_audio(RECORDING_PATH, language=language)
    if not text:
        return {"status": "error", "message": "Transcription returned empty."}
    return {"status": "success", "text": text}


ui.expose_api("POST", "/api/transcribe", handle_transcribe_audio)


def handle_llm_status(payload: dict[str, Any] = None):
    return {"status": "success", "busy": llm_busy.is_set()}


ui.expose_api("GET", "/api/llm/status", handle_llm_status)


if __name__ == "__main__":
    print("[KAEL BOOT] Systems online. Transmitting startup greeting...")
    speak_async("Kael online and fully operational! Ready when you are.")

    App.run()