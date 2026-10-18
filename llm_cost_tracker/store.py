"""SQLite-backed call log.

One wide append-only table. The connection is shared and guarded by a lock, WAL is
enabled for file databases, and writes use a busy timeout, so concurrent request
threads queue instead of raising `database is locked` inside an LLM call path.
Older databases (v0.1.0 schema) are migrated in place by adding the new columns.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                 TEXT NOT NULL,
    provider           TEXT NOT NULL,
    model              TEXT NOT NULL,
    input_tokens       INTEGER NOT NULL,
    output_tokens      INTEGER NOT NULL,
    cost_usd           REAL,
    latency_ms         INTEGER NOT NULL,
    tags_json          TEXT NOT NULL DEFAULT '{}',
    error              TEXT,
    cache_read_tokens  INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    price_version      TEXT,
    streamed           INTEGER NOT NULL DEFAULT 0,
    cost_usd_prev      REAL
);
CREATE INDEX IF NOT EXISTS idx_llm_calls_ts ON llm_calls(ts);
CREATE INDEX IF NOT EXISTS idx_llm_calls_model ON llm_calls(model);
"""

#: Columns added after 0.1.0, with the DDL used to add them to an old database.
_MIGRATIONS = {
    "cache_read_tokens": "INTEGER NOT NULL DEFAULT 0",
    "cache_write_tokens": "INTEGER NOT NULL DEFAULT 0",
    "price_version": "TEXT",
    "streamed": "INTEGER NOT NULL DEFAULT 0",
    "cost_usd_prev": "REAL",          # cost before the last `reprice`, for audit
}


@dataclass
class Call:
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    latency_ms: int
    tags: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    ts: datetime = field(default_factory=lambda: datetime.now(UTC))
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    price_version: str | None = None
    streamed: bool = False


def _clean_tags(value: Any) -> Any:
    """Make tags JSON-safe without losing the call: keys become strings (mixed-type keys cannot
    be sorted), and NaN / infinity, which are not valid JSON, become strings."""
    if isinstance(value, dict):
        return {str(k): _clean_tags(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_clean_tags(v) for v in value]
    if isinstance(value, float) and value != value or value in (float("inf"), float("-inf")):
        return str(value)
    return value


class Store:
    """Append-only call log. Safe to share between threads."""

    def __init__(self, path: str | Path = "llm_calls.db") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                # NORMAL + WAL survives an application crash; only an OS crash or power loss can
                # drop the last few rows. Fine for a cost log, and avoids an fsync per call.
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        have = {r[1] for r in self._conn.execute("PRAGMA table_info(llm_calls)")}
        for col, ddl in _MIGRATIONS.items():
            if col not in have:
                try:
                    self._conn.execute(f"ALTER TABLE llm_calls ADD COLUMN {col} {ddl}")
                except sqlite3.OperationalError as e:
                    # Another process opening the same old database added it first.
                    if "duplicate column" not in str(e):
                        raise

    def log_call(self, call: Call) -> None:
        # Tags are serialised HERE, at log time, so a later mutation of the caller's
        # dict can never change a row that has already been written.
        tags_json = json.dumps(_clean_tags(call.tags), sort_keys=True, default=str,
                               allow_nan=False)
        with self._lock:
            self._conn.execute(
                "INSERT INTO llm_calls (ts, provider, model, input_tokens, output_tokens, "
                "cost_usd, latency_ms, tags_json, error, cache_read_tokens, cache_write_tokens, "
                "price_version, streamed) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    iso(call.ts), call.provider, call.model,
                    call.input_tokens, call.output_tokens, call.cost_usd, call.latency_ms,
                    tags_json, call.error, call.cache_read_tokens, call.cache_write_tokens,
                    call.price_version, 1 if call.streamed else 0,
                ),
            )
            self._conn.commit()

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            cols = [c[0] for c in cur.description] if cur.description else []
            return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]

    def execute(self, sql: str, params: tuple | list = ()) -> int:
        """Run a write statement (used by `reprice`). Returns the affected row count."""
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.rowcount

    def executemany(self, sql: str, rows: list[tuple]) -> int:
        """Run one write statement for many rows in a single transaction (all or nothing)."""
        with self._lock:
            try:
                cur = self._conn.executemany(sql, rows)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            return cur.rowcount

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


_default: Store | None = None
_default_lock = threading.Lock()


def iso(dt: datetime) -> str:
    """The one timestamp format used in the `ts` column: UTC, fixed microsecond width,
    so string comparison in SQL is chronological comparison."""
    return dt.astimezone(UTC).isoformat(timespec="microseconds")


def default_db_path() -> str:
    """`$LLM_COST_DB` if set, else ./llm_calls.db."""
    return os.environ.get("LLM_COST_DB") or "llm_calls.db"


def default_store() -> Store:
    """Process-wide default store, created on first use at `default_db_path()`."""
    global _default
    with _default_lock:
        if _default is None:
            _default = Store(default_db_path())
        return _default
