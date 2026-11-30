# 🩺 ScribeRx — AI scribe for long consultations

**Doctors in neurology, physiotherapy, psychiatry and other long-consultation specialties spend a large part of every visit writing instead of listening.** ScribeRx records the doctor–patient conversation, transcribes it live with **Whisper** (any language), and turns it into a **pre-filled clinical note and prescription** that the doctor checks, edits and confirms in a few clicks.

> ✅ Runs with **zero API keys**. Whisper runs locally (open weights via `faster-whisper`), extraction runs locally.
> ✅ One command: `docker compose up` → open **http://localhost:3000**

![Clinical note auto-filled from a consultation](docs/screenshot-note.png)

## How it works

```
 🎙 Mic (browser) ──10s audio chunks──▶  Whisper (local)  ──▶ transcript + English translation
                                           │                        │
                                           │              speaker labels (turn-taking heuristic)
                                           ▼                        ▼
             Checklist ticks live ◀── transcript ──▶ Clinical extractor (local) ──▶ structured note
                                                                                       │
                          Doctor reviews each section (every field shows the exact sentence it came from)
                                                                                       ▼
                                                                   Confirm ▶ Prescription (print / PDF)
```

1. **Start appointment**: the browser records the conversation in short chunks.
2. **Live transcript**: each chunk is transcribed by Whisper. Non-English speech (Hindi, Marathi, Tamil, …) is auto-detected and **translated to English** by Whisper, and the original is shown next to it.
3. **Specialty checklist** (Neurology headache, Seizure, General, plus your own questions) ticks itself as topics are covered, so nothing gets missed.
4. **Auto-filled note**: chief complaints with duration, HPI, pertinent negatives, past/family/social history, allergies, current meds, vitals, exam findings, diagnosis, **Rx (drug, dose, frequency, duration, food timing)**, investigations, advice, follow-up.
5. **Doctor verifies**: hover ⓘ on any field to see the sentence it was extracted from. Edit, add or remove rows, tick ✓ *Verified* per section.
6. **Confirm & create Rx**: a printable prescription. The visit is saved to a temporary local DB.

## Quick start

### Docker (recommended)
```bash
git clone https://github.com/Chetan45s/scriberx && cd scriberx
docker compose up --build
# open http://localhost:3000
```
The Whisper `base` model is baked into the image at build time, so it works offline and needs no keys.

### Without Docker
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
cd backend && python app.py                           # http://localhost:3000 (set PORT to change)
```

### Try it in 30 seconds (no microphone needed)
- **▶ Simulate consultation** streams a sample neurology (migraine) consultation into the app as if it were live.
- **🔊 Transcribe demo audio** sends a bundled 3-minute two-voice recording through the **real Whisper pipeline**.
- **⬆ Upload audio** transcribes any recording (mp3/wav/m4a/webm/ogg).
- Or press **Start appointment** and talk. Click a speaker tag to correct Doctor/Patient, or pin the speaker with the Auto/Doctor/Patient toggle.

> Microphone access needs `http://localhost` or HTTPS (browser rule).

## Configuration (all optional, see `.env.example`)

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `3000` | Web port |
| `WHISPER_MODEL` | `base` | `tiny` / `base` / `small` / `medium` / `large-v3`. `small` gives better multilingual accuracy but needs more CPU/RAM |
| `WHISPER_DEVICE` | `cpu` | `cuda` for NVIDIA GPUs |
| `OLLAMA_URL`, `OLLAMA_MODEL` | `localhost:11434`, `llama3.2` | **Optional** local LLM refinement. Used only if Ollama is running; nothing is sent to the cloud |
| `VISIT_TTL_HOURS` | `24` | Demo visits are auto-deleted after this |
| `DB_PATH` | `backend/data/scriberx.db` | SQLite file, or `:memory:` |

No `.env` file is needed to start.

## Design choices

- **Privacy first**: audio never leaves the machine. Whisper and the extractor run locally. Demo data lives in a **temporary SQLite DB** that auto-purges and is wiped when the container is recreated (no Docker volume). `DELETE /api/visits` clears it instantly.
- **Doctor stays in control**: AI output is a *draft*. Every extracted item keeps its source sentence (evidence). The Rx button stays disabled until every section is verified, and once the doctor edits the form, live auto-fill pauses so their edits are never overwritten.
- **Robust to speech-to-text errors**: fuzzy matching fixes misheard drug names (`neproxen` → Naproxen, `domperidun` → Domperidone). Number words are normalised ("two weeks" → 2 weeks). Negations are scoped ("No fever but headache…").
- **Works without any LLM**: clinical extraction uses curated lexicons (symptoms, conditions, ~60 drugs + Indian brand names, investigations, diagnoses), negation detection and dosage/frequency parsing (OD/BD/TDS/SOS, 1-0-1). A local LLM (Ollama) can *add* missed items, which are marked "please verify".

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/transcribe` | multipart `file`, `language` (`auto`/ISO), `translate` → transcript, English translation, speaker-tagged lines |
| `POST` | `/api/extract` | `{transcript}` → structured note with evidence |
| `GET` | `/api/templates` | Specialty checklists |
| `GET/POST/DELETE` | `/api/visits` | Temporary visit storage (SQLite) |
| `GET` | `/api/health` | Model / storage status |

## Project structure
```
backend/
  app.py          FastAPI server + Whisper (faster-whisper) transcription
  extractor.py    Transcript → clinical note (lexicons, negation, Rx parsing, diarization heuristic)
  llm.py          Optional local Ollama refinement
  db.py           Temporary SQLite storage with auto-purge
  templates.json  Specialty checklists
  samples/        Sample consultation transcript + demo audio
  tests/          pytest suite
frontend/         Vanilla HTML/CSS/JS single-page app (no build step)
Dockerfile, docker-compose.yml, .env.example
```

## Tests
```bash
cd backend && python -m pytest -q
```

## Limitations & roadmap
- Speaker labels come from conversational heuristics. Next: real diarization (pyannote) and a doctor voice profile.
- Rule-based extraction is tuned for neurology/general medicine. Next: specialty packs, medical NER models, SNOMED/ICD-10 coding.
- EMR/ABDM integration, e-signature, and a multilingual patient-friendly summary.

> ⚠️ Prototype for a hackathon. Not a medical device. All output must be reviewed by a licensed clinician.

![Prescription](docs/screenshot-rx.png)
