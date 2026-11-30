"""
Temporary local storage for demo visits - SQLite (Python stdlib, no server, no keys).

Data is ephemeral by design: rows older than VISIT_TTL_HOURS (default 24h) are purged
automatically, and the Docker setup keeps no volume, so restarting the container wipes
everything. Set DB_PATH=":memory:" to keep data only in RAM.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path

DB_PATH = os.getenv("DB_PATH", str(Path(__file__).resolve().parent / "data" / "scriberx.db"))
TTL_HOURS = float(os.getenv("VISIT_TTL_HOURS", "24"))

_lock = threading.Lock()
if DB_PATH != ":memory:":
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
_conn.row_factory = sqlite3.Row
_conn.execute("""CREATE TABLE IF NOT EXISTS visits (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    patient_name TEXT, patient_age TEXT, patient_gender TEXT,
    diagnosis TEXT, status TEXT, template TEXT,
    payload TEXT NOT NULL)""")
_conn.commit()


def _purge() -> None:
    if TTL_HOURS > 0:
        _conn.execute("DELETE FROM visits WHERE created_at < ?", (time.time() - TTL_HOURS * 3600,))


def save_visit(visit: dict) -> dict:
    vid = visit.get("id") or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    now = time.time()
    visit["id"] = vid
    visit["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    note = visit.get("note") or {}
    p = note.get("patient") or {}
    dx = ", ".join(d.get("diagnosis", "") for d in note.get("diagnosis", []) if d.get("diagnosis"))
    with _lock:
        _purge()
        _conn.execute(
            "INSERT OR REPLACE INTO visits (id, created_at, patient_name, patient_age, patient_gender, diagnosis, status, template, payload)"
            " VALUES (?,?,?,?,?,?,?,?,?)",
            (vid, now, p.get("name", ""), p.get("age", ""), p.get("gender", ""), dx,
             visit.get("status", "draft"), visit.get("template", ""), json.dumps(visit, ensure_ascii=False)))
        _conn.commit()
    return {"id": vid, "saved_at": visit["saved_at"]}


def list_visits(limit: int = 50) -> list[dict]:
    with _lock:
        _purge()
        rows = _conn.execute("SELECT id, created_at, patient_name, patient_age, patient_gender, diagnosis, status "
                             "FROM visits ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [{**dict(r), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["created_at"]))} for r in rows]


def get_visit(vid: str) -> dict | None:
    with _lock:
        row = _conn.execute("SELECT payload FROM visits WHERE id = ?", (vid,)).fetchone()
    return json.loads(row["payload"]) if row else None


def clear() -> int:
    with _lock:
        n = _conn.execute("DELETE FROM visits").rowcount
        _conn.commit()
    return n
