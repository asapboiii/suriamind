"""The agent's long-term memory: an SQLite log of cycles, decisions and alerts."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime

from suriamind.config import get_paths

SCHEMA = """CREATE TABLE IF NOT EXISTS log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    message TEXT NOT NULL)"""


def _connect() -> sqlite3.Connection:
    path = get_paths().memory_db
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    return conn


def log_event(kind: str, message: str) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("INSERT INTO log (timestamp, type, message) VALUES (?,?,?)",
                     (datetime.now().isoformat(timespec="seconds"), kind, message))


def recent(limit: int = 10, kind: str | None = None) -> list[dict]:
    """Newest events first; pass `kind` to get only one type (e.g. "telegram")."""
    with closing(_connect()) as conn:
        if kind:
            rows = conn.execute("SELECT timestamp, type, message FROM log WHERE type = ? "
                                "ORDER BY id DESC LIMIT ?", (kind, limit)).fetchall()
        else:
            rows = conn.execute("SELECT timestamp, type, message FROM log "
                                "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"timestamp": t, "type": k, "message": m} for t, k, m in rows]
