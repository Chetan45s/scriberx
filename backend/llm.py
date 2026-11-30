"""
Optional LLM refinement using a LOCAL Ollama server (no API keys, nothing leaves the machine).

Enabled automatically when Ollama is reachable at OLLAMA_URL (default http://localhost:11434)
and OLLAMA_MODEL (default "llama3.2") is pulled. Otherwise the rule-based extractor is used alone.
The LLM may only ADD missing items / fill empty fields; rule-based items with evidence are kept.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
_cache = {"t": 0.0, "ok": False}

PROMPT = """You are a medical scribe. From the doctor-patient consultation transcript below, extract a JSON object with keys:
chief_complaints: [{{symptom, duration}}], diagnosis: [{{diagnosis, type}}] (type = Primary|Provisional),
prescription: [{{drug, dose, form, frequency, timing, duration, notes}}], investigations: [{{test}}],
advice: [{{advice}}], follow_up: {{when}}.
Only include facts explicitly stated in the transcript. Respond with JSON only.

TRANSCRIPT:
{transcript}
"""


def available() -> bool:
    if os.getenv("DISABLE_LLM") == "1":
        return False
    if time.time() - _cache["t"] < 30:
        return _cache["ok"]
    ok = False
    try:
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=1) as r:
            tags = json.loads(r.read())
            ok = any(m.get("name", "").startswith(OLLAMA_MODEL) for m in tags.get("models", []))
    except Exception:
        ok = False
    _cache.update(t=time.time(), ok=ok)
    return ok


def status() -> dict:
    return {"provider": "ollama", "model": OLLAMA_MODEL, "available": available()}


def _chat(transcript: str) -> dict:
    body = json.dumps({"model": OLLAMA_MODEL, "prompt": PROMPT.format(transcript=transcript[:12000]),
                       "format": "json", "stream": False, "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(json.loads(r.read())["response"])


def refine(transcript: str, note: dict) -> dict:
    data = _chat(transcript)
    keys = {"chief_complaints": "symptom", "diagnosis": "diagnosis", "prescription": "drug",
            "investigations": "test", "advice": "advice"}
    for section, key in keys.items():
        have = {str(i.get(key, "")).lower() for i in note.get(section, [])}
        for item in data.get(section, []) or []:
            if isinstance(item, dict) and item.get(key) and str(item[key]).lower() not in have:
                item["evidence"] = "Suggested by local LLM — please verify"
                item["source"] = "llm"
                if section == "prescription":
                    for f in ("dose", "form", "frequency", "timing", "duration", "notes"):
                        item.setdefault(f, "")
                if section == "diagnosis":
                    item.setdefault("type", "Provisional")
                if section == "chief_complaints":
                    item.setdefault("duration", "")
                note[section].append(item)
    if not note["follow_up"]["when"] and isinstance(data.get("follow_up"), dict) and data["follow_up"].get("when"):
        note["follow_up"] = {"when": data["follow_up"]["when"], "evidence": "Suggested by local LLM — please verify"}
    note["engine"] = f"rules + {OLLAMA_MODEL}"
    return note
