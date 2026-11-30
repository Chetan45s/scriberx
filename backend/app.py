"""
ScribeRx backend - FastAPI.

  POST /api/transcribe   audio chunk/file -> Whisper transcript (+ English translation)
  POST /api/extract      transcript -> structured clinical note
  GET  /api/templates    specialty checklists
  GET  /api/samples      demo consultations
  POST /api/visits       save a doctor-verified visit (temporary SQLite, auto-purged)
  GET  /api/visits       list saved visits
  DELETE /api/visits     wipe demo data
  GET  /api/health       status (model, device, LLM availability)

No API keys required: Whisper runs locally via faster-whisper (open weights,
auto-downloaded on first use), extraction runs locally via rules (+ optional
local Ollama).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import db
import extractor
import llm

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT.parent / "frontend"

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
MEDICAL_PROMPT = ("Doctor and patient consultation in a neurology clinic. Headache, migraine, vertigo, seizures, "
                  "numbness, tingling, MRI brain, EEG, propranolol, naproxen, domperidone, paracetamol, sumatriptan, levetiracetam, "
                  "amitriptyline, topiramate, flunarizine, pregabalin, blood pressure 120 by 80.")

@asynccontextmanager
async def lifespan(_app):
    # Load Whisper in the background so the UI is served immediately.
    if os.getenv("SKIP_WARMUP") != "1":
        threading.Thread(target=get_model, daemon=True).start()
    yield


app = FastAPI(title="ScribeRx", version="1.0.0", lifespan=lifespan)

_model = None
_model_lock = threading.Lock()
_model_info: dict = {"name": WHISPER_MODEL, "loaded": False, "device": None}


def get_model():
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel
            device = WHISPER_DEVICE
            if device == "auto":
                try:
                    import ctranslate2
                    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
                except Exception:
                    device = "cpu"
            compute = "float16" if device == "cuda" else "int8"
            t0 = time.time()
            _model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute,
                                  cpu_threads=int(os.getenv("WHISPER_THREADS", os.cpu_count() or 4)))
            _model_info.update(loaded=True, device=device, load_seconds=round(time.time() - t0, 1))
        return _model


def _run(path: str, language: str | None, task: str, prompt: str):
    model = get_model()
    segments, info = model.transcribe(
        path, language=language, task=task, beam_size=1, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 400}, initial_prompt=prompt or None,
        condition_on_previous_text=False,
    )
    segs = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
    return segs, info


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), language: str = Form("auto"),
                     translate: bool = Form(True), prompt: str = Form(""),
                     prev_text: str = Form(""), prev_speaker: str = Form("unknown")):
    data = await file.read()
    if len(data) < 800:
        return {"text": "", "english": "", "language": None, "segments": []}
    suffix = Path(file.filename or "audio.webm").suffix or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        t0 = time.time()
        lang = None if language in ("", "auto") else language
        context = (MEDICAL_PROMPT + " " + prompt[-200:]).strip()
        segs, info = await run_in_threadpool(_run, path, lang, "transcribe", context)
        detected = info.language
        text = " ".join(s["text"] for s in segs).strip()
        english, en_segs = text, segs
        if translate and detected != "en" and text:
            en_segs, _ = await run_in_threadpool(_run, path, detected, "translate", "")
            english = " ".join(s["text"] for s in en_segs).strip()
        # Build display lines: sentence-level for English, segment-level when translated
        if detected == "en":
            pairs = [(s, s) for s in extractor.sentence_split(english)]
        elif len(segs) == len(en_segs):
            pairs = [(a["text"], b["text"]) for a, b in zip(segs, en_segs)]
        else:
            pairs = [(text, english)]
        speakers = extractor.assign_speakers([p[1] for p in pairs], prev_text, prev_speaker)
        lines = [{"text": o, "english": e, "speaker": sp} for (o, e), sp in zip(pairs, speakers) if e.strip()]
        return {
            "text": text, "english": english, "language": detected,
            "language_probability": round(info.language_probability, 2),
            "segments": segs, "english_segments": en_segs, "lines": lines,
            "duration": round(info.duration, 2), "seconds": round(time.time() - t0, 2),
        }
    except Exception as e:  # corrupt/empty chunk etc.
        raise HTTPException(status_code=422, detail=f"Could not transcribe audio: {e}")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


class ExtractRequest(BaseModel):
    transcript: str
    use_llm: bool = True


@app.post("/api/extract")
def extract(req: ExtractRequest):
    note = extractor.extract(req.transcript)
    if req.use_llm and llm.available():
        try:
            note = llm.refine(req.transcript, note)
        except Exception as e:  # never fail the doctor because the optional LLM hiccupped
            note["llm_error"] = str(e)
    return note


@app.get("/api/templates")
def templates():
    return json.loads((ROOT / "templates.json").read_text(encoding="utf-8"))


@app.get("/api/samples")
def samples():
    out = []
    for f in sorted((ROOT / "samples").glob("*.txt")):
        out.append({"id": f.stem, "title": f.stem.replace("_", " ").title(), "transcript": f.read_text(encoding="utf-8")})
    return out


@app.get("/api/samples/audio")
def sample_audio():
    """Two-voice synthetic neurology consultation for demoing the real Whisper pipeline without a mic."""
    return FileResponse(ROOT / "samples" / "demo_neurology_consultation.ogg", media_type="audio/ogg")


@app.post("/api/visits")
def save_visit(visit: dict):
    return db.save_visit(visit)


@app.get("/api/visits")
def list_visits():
    return db.list_visits()


@app.get("/api/visits/{vid}")
def get_visit(vid: str):
    v = db.get_visit(vid)
    if v is None:
        raise HTTPException(404, "Visit not found")
    return v


@app.delete("/api/visits")
def clear_visits():
    """Wipe all demo data."""
    return {"deleted": db.clear()}


@app.get("/api/health")
def health():
    return {"status": "ok", "whisper": _model_info, "llm": llm.status(),
            "storage": {"engine": "sqlite", "ttl_hours": db.TTL_HOURS}}




app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "3000"))
    print(f"\n  ScribeRx running at http://localhost:{port}  (Whisper model: {WHISPER_MODEL})\n")
    uvicorn.run(app, host="0.0.0.0", port=port)
