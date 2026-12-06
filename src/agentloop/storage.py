"""SQLite index for run history and long-term notes.

The JSONL journal is the detailed audit trail; SQLite is the queryable index
and the memory store. Notes are searched with FTS5 when the SQLite build has
it, and with a LIKE fallback otherwise. Retrieval is lexical, not embedding
based; the interface leaves room for an embedding backend later.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentloop.utils import utc_now_iso

_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task TEXT NOT NULL,
    model TEXT,
    status TEXT NOT NULL,
    answer TEXT,
    steps INTEGER,
    cost_usd REAL,
    started_at TEXT,
    finished_at TEXT,
    journal_path TEXT,
    summary_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_started_at ON runs (started_at DESC);

CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    task TEXT,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    text, content='notes', content_rowid='id'
);
"""

_WORD = re.compile(r"[A-Za-z0-9_]{2,}")


@dataclass(frozen=True, slots=True)
class StoredRun:
    run_id: str
    task: str
    model: str | None
    status: str
    answer: str | None
    steps: int | None
    cost_usd: float | None
    started_at: str | None
    finished_at: str | None
    journal_path: str | None


class MemoryStore:
    """One SQLite file for run history and notes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_BASE_SCHEMA)
        try:
            self._db.executescript(_FTS_SCHEMA)
            self._fts = True
        except sqlite3.OperationalError:
            # Some SQLite builds omit FTS5. Search falls back to LIKE.
            self._fts = False

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # -- runs ---------------------------------------------------------------

    def record_run(
        self,
        *,
        run_id: str,
        task: str,
        status: str,
        summary: Mapping[str, Any],
        journal_path: Path | None = None,
        answer: str | None = None,
        model: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> None:
        self._db.execute(
            """
            INSERT INTO runs (
                run_id, task, model, status, answer, steps, cost_usd,
                started_at, finished_at, journal_path, summary_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status=excluded.status,
                answer=excluded.answer,
                steps=excluded.steps,
                cost_usd=excluded.cost_usd,
                finished_at=excluded.finished_at,
                journal_path=excluded.journal_path,
                summary_json=excluded.summary_json
            """,
            (
                run_id,
                task,
                model,
                status,
                answer,
                summary.get("steps"),
                summary.get("cost_usd"),
                started_at,
                finished_at or utc_now_iso(),
                str(journal_path) if journal_path else None,
                json.dumps(dict(summary), ensure_ascii=False, default=str),
            ),
        )
        self._db.commit()

    def recent_runs(self, limit: int = 20) -> list[StoredRun]:
        rows = self._db.execute(
            """
            SELECT run_id, task, model, status, answer, steps, cost_usd,
                   started_at, finished_at, journal_path
            FROM runs ORDER BY started_at DESC, rowid DESC LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [StoredRun(**dict(row)) for row in rows]

    def count_runs(self) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM runs").fetchone()
        return int(row[0])

    # -- memory -------------------------------------------------------------

    def add_note(
        self,
        text: str,
        *,
        run_id: str | None = None,
        task: str | None = None,
    ) -> int:
        note = " ".join(text.split())
        if not note:
            raise ValueError("note must not be empty")
        cursor = self._db.execute(
            "INSERT INTO notes (run_id, task, text, created_at) VALUES (?, ?, ?, ?)",
            (run_id, task, note, utc_now_iso()),
        )
        if self._fts:
            self._db.execute(
                "INSERT INTO notes_fts (rowid, text) VALUES (?, ?)",
                (cursor.lastrowid, note),
            )
        self._db.commit()
        return int(cursor.lastrowid or 0)

    def search_notes(self, query: str, limit: int = 5) -> list[str]:
        words = _WORD.findall(query.lower())
        if not words:
            return []
        if self._fts:
            expression = " OR ".join(dict.fromkeys(words))
            try:
                rows = self._db.execute(
                    """
                    SELECT notes.text
                    FROM notes_fts JOIN notes ON notes.id = notes_fts.rowid
                    WHERE notes_fts MATCH ?
                    ORDER BY bm25(notes_fts)
                    LIMIT ?
                    """,
                    (expression, limit),
                ).fetchall()
                return [str(row[0]) for row in rows]
            except sqlite3.OperationalError:
                self._fts = False
        like = " OR ".join("text LIKE ?" for _ in dict.fromkeys(words))
        params = [f"%{word}%" for word in dict.fromkeys(words)]
        rows = self._db.execute(
            f"SELECT text FROM notes WHERE {like} ORDER BY id DESC LIMIT ?",
            (*params, limit),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def list_notes(self, limit: int = 20) -> list[str]:
        rows = self._db.execute(
            "SELECT text FROM notes ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [str(row[0]) for row in rows]

    def count_notes(self) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM notes").fetchone()
        return int(row[0])
