"""SQLite store: schema migration, concurrency, serialisation."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime, timedelta, timezone

import pytest

from llm_cost_tracker.store import Call, Store, default_db_path, iso


def call(**kw):
    base = dict(provider="anthropic", model="m", input_tokens=1, output_tokens=2,
                cost_usd=0.5, latency_ms=3)
    base.update(kw)
    return Call(**base)


def test_roundtrip_all_fields(store):
    ts = datetime(2026, 3, 4, 5, 6, 7, 123456, tzinfo=UTC)
    store.log_call(call(tags={"a": 1}, error="e", ts=ts, cache_read_tokens=7,
                        cache_write_tokens=8, price_version="v9", streamed=True))
    (r,) = store.query("SELECT * FROM llm_calls")
    assert r["ts"] == "2026-03-04T05:06:07.123456+00:00"
    assert json.loads(r["tags_json"]) == {"a": 1}
    assert (r["error"], r["cache_read_tokens"], r["cache_write_tokens"]) == ("e", 7, 8)
    assert (r["price_version"], r["streamed"]) == ("v9", 1)


def test_timestamps_are_normalised_to_utc_with_fixed_width():
    plus2 = timezone(timedelta(hours=2))
    assert iso(datetime(2026, 1, 1, 2, 0, tzinfo=plus2)) == "2026-01-01T00:00:00.000000+00:00"
    assert iso(datetime(2026, 1, 1, tzinfo=UTC)) == "2026-01-01T00:00:00.000000+00:00"


def test_string_order_of_ts_is_chronological_even_across_subsecond_values(store):
    base = datetime(2026, 1, 1, tzinfo=UTC)
    for us in (0, 1, 999_999):
        store.log_call(call(ts=base + timedelta(microseconds=us)))
    store.log_call(call(ts=base + timedelta(seconds=1)))
    ts = [r["ts"] for r in store.query("SELECT ts FROM llm_calls ORDER BY ts")]
    assert ts == sorted(ts) and len(set(ts)) == 4


def test_tags_are_serialised_at_log_time(store):
    tags = {"a": 1}
    c = call(tags=tags)
    store.log_call(c)
    tags["a"] = 2
    assert json.loads(store.query("SELECT tags_json FROM llm_calls")[0]["tags_json"]) == {"a": 1}


def test_query_returns_dicts_and_accepts_params(store):
    store.log_call(call(model="x"))
    store.log_call(call(model="y"))
    assert store.query("SELECT model FROM llm_calls WHERE model = ?", ("y",)) == [{"model": "y"}]
    assert store.query("DELETE FROM llm_calls WHERE 1 = 0") == []


def test_in_memory_store_works():
    with Store(":memory:") as s:
        s.log_call(call())
        assert s.query("SELECT COUNT(*) n FROM llm_calls") == [{"n": 1}]


def test_file_store_uses_wal(tmp_path):
    with Store(tmp_path / "w.db") as s:
        assert s.query("PRAGMA journal_mode") == [{"journal_mode": "wal"}]


def test_reopening_a_database_keeps_rows(tmp_path):
    path = tmp_path / "r.db"
    with Store(path) as s:
        s.log_call(call())
    with Store(path) as s:
        assert s.query("SELECT COUNT(*) n FROM llm_calls")[0]["n"] == 1


def test_a_v010_database_is_migrated_in_place(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE llm_calls (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, provider TEXT NOT NULL,
            model TEXT NOT NULL, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
            cost_usd REAL, latency_ms INTEGER NOT NULL, tags_json TEXT NOT NULL DEFAULT '{}',
            error TEXT);
        INSERT INTO llm_calls (ts, provider, model, input_tokens, output_tokens, cost_usd,
                               latency_ms) VALUES ('2026-01-01T00:00:00+00:00','openai','gpt-4o',
                               5, 6, 0.01, 7);
    """)
    conn.commit()
    conn.close()
    with Store(path) as s:
        (old,) = s.query("SELECT * FROM llm_calls")
        assert old["price_version"] is None and old["cache_read_tokens"] == 0
        assert old["streamed"] == 0 and old["input_tokens"] == 5
        s.log_call(call(price_version="v2"))
        assert s.query("SELECT COUNT(*) n FROM llm_calls")[0]["n"] == 2


def test_migration_is_idempotent(tmp_path):
    path = tmp_path / "i.db"
    Store(path).close()
    Store(path).close()      # second open must not try to re-add columns


def test_many_threads_writing_at_once_all_succeed(tmp_path):
    """The shared connection used to be unguarded: concurrent writers could raise
    `database is locked` inside the caller's LLM request."""
    with Store(tmp_path / "c.db") as s:
        errors = []

        def worker(k):
            try:
                for i in range(50):
                    s.log_call(call(model=f"m{k}", input_tokens=i))
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == []
        assert s.query("SELECT COUNT(*) n FROM llm_calls")[0]["n"] == 400
        per_model = s.query("SELECT model, COUNT(*) n FROM llm_calls GROUP BY model")
        assert {r["n"] for r in per_model} == {50}


def test_two_store_objects_on_one_file_can_write_concurrently(tmp_path):
    a, b = Store(tmp_path / "x.db"), Store(tmp_path / "x.db")
    errors = []

    def worker(s):
        try:
            for _ in range(40):
                s.log_call(call())
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=worker, args=(s,)) for s in (a, b)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []
    assert a.query("SELECT COUNT(*) n FROM llm_calls")[0]["n"] == 80
    a.close()
    b.close()


def test_executemany_is_all_or_nothing(store):
    store.log_call(call(cost_usd=1.0))
    with pytest.raises(sqlite3.Error):
        store.executemany("UPDATE llm_calls SET cost_usd = ? WHERE id = ?",
                          [(2.0, 1), (3.0,)])           # second row has too few parameters
    assert store.query("SELECT cost_usd FROM llm_calls")[0]["cost_usd"] == 1.0


def test_execute_returns_affected_rows(store):
    store.log_call(call())
    store.log_call(call())
    assert store.execute("UPDATE llm_calls SET cost_usd = 9") == 2


def test_default_db_path_prefers_the_environment(monkeypatch):
    monkeypatch.delenv("LLM_COST_DB", raising=False)
    assert default_db_path() == "llm_calls.db"
    monkeypatch.setenv("LLM_COST_DB", "/tmp/x.db")
    assert default_db_path() == "/tmp/x.db"
    monkeypatch.setenv("LLM_COST_DB", "")
    assert default_db_path() == "llm_calls.db"


def test_file_store_trades_fsync_per_call_for_speed_under_wal(tmp_path):
    with Store(tmp_path / "s.db") as s:
        assert s.query("PRAGMA synchronous") == [{"synchronous": 1}]     # 1 = NORMAL
