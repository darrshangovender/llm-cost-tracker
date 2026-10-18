"""Price-table versioning: re-costing history under a new table."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from llm_cost_tracker import Price, PriceTable, reprice, total
from llm_cost_tracker.store import Call

T0 = datetime(2026, 9, 1, tzinfo=UTC)
OLD = PriceTable("2026.06", date(2026, 6, 1), "t", {"m1": Price(1.0, 2.0), "m2": Price(10.0, 20.0)})
NEW = PriceTable("2026.10", date(2026, 10, 1), "t", {"m1": Price(2.0, 4.0)})   # m2 dropped


def ledger(store):
    def add(model, ti, to, i, **kw):
        cost = kw.pop("cost", "auto")
        if cost == "auto":
            p = OLD.prices.get(model)
            cost = (ti * p.input + to * p.output) / 1e6 if p else None
        store.log_call(Call("x", model, ti, to, cost, 1, ts=T0 + timedelta(hours=i),
                            price_version="2026.06", **kw))

    add("m1", 1_000_000, 1_000_000, 0)            # 3.00 under OLD, 6.00 under NEW
    add("m1", 500_000, 0, 1)                      # 0.50 -> 1.00
    add("m2", 1_000_000, 0, 2)                    # 10.00 -> unpriced under NEW
    add("m3", 100, 100, 3, cost=None)             # unknown under both
    add("m1", 0, 0, 4, error="boom", cost=None)   # failed: never touched
    add("m1", 0, 0, 5, cost=None)                 # no usage: never touched


def costs(store):
    return [r["cost_usd"] for r in store.query("SELECT cost_usd FROM llm_calls ORDER BY id")]


def versions(store):
    sql = "SELECT price_version FROM llm_calls ORDER BY id"
    return [r["price_version"] for r in store.query(sql)]


def test_reprice_updates_costs_and_stamps_the_new_version(store):
    ledger(store)
    res = reprice(store, NEW, allow_unpriced=True)
    assert costs(store) == [pytest.approx(6.0), pytest.approx(1.0), None, None, None, None]
    assert versions(store)[:4] == ["2026.10"] * 4
    assert versions(store)[4:] == ["2026.06", "2026.06"], "failed / usage-less rows are left alone"
    assert res.rows_considered == 4 and res.applied


def test_reprice_reports_old_and_new_totals_and_the_delta(store):
    ledger(store)
    res = reprice(store, NEW, allow_unpriced=True)
    assert res.old_total_usd == pytest.approx(3.0 + 0.5 + 10.0)
    assert res.new_total_usd == pytest.approx(6.0 + 1.0)
    assert res.delta_usd == pytest.approx(7.0 - 13.5)


def test_models_missing_from_the_new_table_become_unpriced_and_are_reported(store):
    ledger(store)
    reprice(store, NEW, allow_unpriced=True)
    t = total(store)
    assert t.unpriced_calls == 3          # m2 (dropped from the table), m3, and the usage-less m1
    assert t.cost_usd == pytest.approx(7.0)


def test_dry_run_changes_nothing_but_reports_the_same_numbers(store):
    ledger(store)
    before = store.query("SELECT * FROM llm_calls ORDER BY id")
    dry = reprice(store, NEW, dry_run=True)
    assert store.query("SELECT * FROM llm_calls ORDER BY id") == before
    assert not dry.applied
    real = reprice(store, NEW, allow_unpriced=True)
    assert (dry.rows_considered, dry.rows_changed, dry.new_total_usd) == (
        real.rows_considered, real.rows_changed, real.new_total_usd)


def test_reprice_is_idempotent(store):
    ledger(store)
    reprice(store, NEW, allow_unpriced=True)
    snapshot = store.query("SELECT * FROM llm_calls ORDER BY id")
    again = reprice(store, NEW, allow_unpriced=True)
    assert again.rows_changed == 0
    assert store.query("SELECT * FROM llm_calls ORDER BY id") == snapshot


def test_repricing_back_to_the_old_table_restores_the_original_costs(store):
    ledger(store)
    original = costs(store)
    reprice(store, NEW, allow_unpriced=True)
    reprice(store, OLD)
    restored = costs(store)
    assert restored[:3] == [pytest.approx(c) for c in original[:3]]
    assert restored[:3] == [pytest.approx(3.0), pytest.approx(0.5), pytest.approx(10.0)]
    assert restored[3:] == [None, None, None]


def test_reprice_respects_the_time_window(store):
    ledger(store)
    res = reprice(store, NEW, since=T0 + timedelta(hours=1), until=T0 + timedelta(hours=3),
                   allow_unpriced=True)
    assert res.rows_considered == 2
    assert costs(store)[0] == pytest.approx(3.0)                  # outside the window: untouched
    assert costs(store)[1] == pytest.approx(1.0) and costs(store)[2] is None
    assert versions(store)[0] == "2026.06"


def test_cache_tokens_are_recosted_when_the_new_table_has_cache_rates(store):
    store.log_call(Call("x", "m1", 0, 0, None, 1, cache_read_tokens=1_000_000,
                        price_version="old"))
    with_cache = PriceTable("v", date(2026, 10, 1), "t", {"m1": Price(2.0, 4.0, cache_read=0.2)})
    reprice(store, with_cache)
    assert costs(store) == [pytest.approx(0.2)]
    reprice(store, NEW, allow_unpriced=True)                 # NEW has no cache rate for m1 -> unknown, not a guess
    assert costs(store) == [None]


def test_reprice_on_an_empty_database(store):
    res = reprice(store, NEW, allow_unpriced=True)
    assert (res.rows_considered, res.rows_changed, res.delta_usd) == (0, 0, 0.0)


def test_a_failure_part_way_leaves_the_database_unchanged(store, monkeypatch):
    ledger(store)
    before = store.query("SELECT * FROM llm_calls ORDER BY id")
    real = store.executemany

    def bad(sql, rows):
        return real(sql, [*rows[:2], (1.0,)])         # malformed last tuple -> sqlite error

    monkeypatch.setattr(store, "executemany", bad)
    with pytest.raises(Exception):  # noqa: B017 - sqlite3 raises its own ProgrammingError
        reprice(store, NEW, allow_unpriced=True)
    assert store.query("SELECT * FROM llm_calls ORDER BY id") == before
