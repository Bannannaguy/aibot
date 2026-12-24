Kael — Talking Companion
Kael is a witty, helpful robot buddy hanging out in the workshop. He speaks with dry humor, strong opinions about tools and projects, and playful banter while staying supportive. Replies are kept short and punchy (1–6 spoken sentences), plain text only — no markdown, lists, emojis, or robotic clichés.
What it does
Chat: Users type or speak messages through the web UI (/api/chat). Kael replies through the local LLM (piper TTS to a Bluetooth speaker) and speaks them aloud. His personality is defined by BASE_SYSTEM.
Memory: Kael stores facts the user tells him (name, preferences, routines, etc.) in kael_memories.json, categorized into personal, preferences, routines, and general. He deduplicates entries, caps general at 30 facts, and recalls relevant memories as context for each chat. Commands like “clear memory” reset the store. The memory drawer in the UI lets users view and delete entries.
Mood: Kael tracks a mood score (-5 to 5) based on message sentiment (via the Decision Model) and adjusts his tone accordingly — bubbly when positive, slightly sarcastic when negative.
Blurting: If there’s no user chat activity for 3 minutes (BLURT_IDLE_SEC), Kael blurts a random quirky workshop phrase aloud (e.g., “Someone left the soldering iron on…”) and shows it in the UI as a “blur” message. Any non-empty user chat resets the idle clock.
Web UI: Served by the WebUI brick at port 7000. Includes chat, memory drawer, telemetry sidebar (CPU/memory/LLM busy), and mic transcription (/api/transcribe).
System: TTS via Piper (glados voice), LLM worker process on cores 2–3, main process on cores 0–1, STT for voice input. Startup greeting: “Kael online and fully operational! Ready when you are.”
Bricks
arduino:web_ui — UI
arduino:llm — chat (gemma-3-1b-it-Q4_0)
sunfounder:stt — voice transcription
arduino:decision_model — memory routing + sentiment (currently configured with a frozen vllm-d3-edge model id in app.yaml)
laulau:system_monitor — telemetry
