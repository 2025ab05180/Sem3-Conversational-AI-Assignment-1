"""SQLite persistence for dialogue sessions, turn logs and mock applications.

SQLite was picked because it ships with Python, needs no server on
Prayogshala, and survives a restart of the API process (sessions and
application records are still there for the "check status" use case).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    state_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_no INTEGER NOT NULL,
    user_text TEXT,
    bot_text TEXT,
    intent TEXT,
    latency_ms REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS applications (
    app_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    card_id TEXT NOT NULL,
    status TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Storage:
    def __init__(self, path: Union[str, Path]):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # sessions
    def load_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return json.loads(row["state_json"]) if row else None

    def save_session(self, session_id: str, state: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions(session_id, state_json, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(session_id) DO UPDATE SET state_json = excluded.state_json, updated_at = excluded.updated_at",
                (session_id, json.dumps(state), utc_now()))
            self._conn.commit()

    # turn log
    def log_turn(self, session_id: str, turn_no: int, user_text: str, bot_text: str, intent: str,
                 latency_ms: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO turns(session_id, turn_no, user_text, bot_text, intent, latency_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, turn_no, user_text, bot_text, intent, latency_ms, utc_now()))
            self._conn.commit()

    def get_turns(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT turn_no, user_text, bot_text, intent, latency_ms, created_at FROM turns "
                                      "WHERE session_id = ? ORDER BY id", (session_id,)).fetchall()
        return [dict(r) for r in rows]

    # applications (the mock issuer's "database")
    def insert_application(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO applications(app_id, session_id, card_id, status, payload_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (record["app_id"], record["session_id"], record["card_id"], record["status"], json.dumps(record),
                 record["created_at"]))
            self._conn.commit()

    def get_application(self, app_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM applications WHERE app_id = ?",
                                     (app_id.upper(),)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def find_application(self, session_id: str, card_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT payload_json FROM applications WHERE session_id = ? AND card_id = ? "
                                     "ORDER BY created_at DESC LIMIT 1", (session_id, card_id)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def count_applications(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
