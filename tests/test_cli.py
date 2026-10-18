"""CLI: argument handling, output and the reports behind it."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from llm_cost_tracker.cli import main, parse_since
from llm_cost_tracker.store import Call, Store

# ---- parse_since (original tests kept) --------------------------------------------------------

def test_aware_timestamp_is_converted_not_relabelled():
    """`.replace(tzinfo=utc)` reinterpreted an offset-aware timestamp as UTC
    instead of converting it, silently shifting the reporting window by the
    offset — two hours of calls dropped out of the report."""
    got = parse_since("2026-08-14T00:00:00+02:00")
    assert got.isoformat() == "2026-08-13T22:00:00+00:00"


def test_naive_timestamp_is_treated_as_utc():
    got = parse_since("2026-08-14T00:00:00")
    assert got.tzinfo is UTC
    assert got.isoformat() == "2026-08-14T00:00:00+00:00"


def test_date_only_is_midnight_utc():
    assert parse_since("2026-08-14").isoformat() == "2026-08-14T00:00:00+00:00"


def test_top_query_binds_the_json_path_instead_of_interpolating_it():
    """`--by` was f-stringed into the SQL. A crafted value closed the
    json_extract call and appended attacker-chosen SQL."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE llm_calls (ts TEXT, cost_usd REAL, tags_json TEXT)")
    conn.execute(
        "INSERT INTO llm_calls VALUES ('2026-01-01', 1.0, '{\"team\": \"search\"}')"
    )
    sql = (
        "SELECT json_extract(tags_json, ?) AS key, COUNT(*) AS calls "
        "FROM llm_calls WHERE ts >= ? AND key IS NOT NULL GROUP BY key"
    )
    rows = conn.execute(sql, ("$.team", "2020-01-01")).fetchall()
    assert rows == [("search", 1)]
    payload = "x') AS key, 1 AS calls FROM llm_calls --"
    assert conn.execute(sql, (f"$.{payload}", "2020-01-01")).fetchall() == []
    conn.close()


# ---- parse_since, more -------------------------------------------------------------------------

@pytest.mark.parametrize("text,delta", [
    ("24h", timedelta(hours=24)), ("7d", timedelta(days=7)), ("2w", timedelta(weeks=2)),
    ("3d ago", timedelta(days=3)), (" 5h ", timedelta(hours=5)),
])
def test_relative_windows(text, delta):
    got = parse_since(text)
    assert abs((datetime.now(UTC) - delta) - got) < timedelta(seconds=5)


@pytest.mark.parametrize("bad", ["", "yesterday", "7x", "2026-13-45", "h24", "1.5d"])
def test_unparseable_windows_raise_a_helpful_error(bad):
    with pytest.raises(argparse.ArgumentTypeError, match="cannot parse"):
        parse_since(bad)


# ---- fixtures ----------------------------------------------------------------------------------

T0 = datetime(2026, 9, 1, tzinfo=UTC)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "cli.db"
    with Store(path) as s:
        rows = [
            ("claude-sonnet-4-5", 1_000_000, 0, {"feature": "chat", "user_id": "u1"}, None),
            ("claude-sonnet-4-5", 0, 1_000_000, {"feature": "chat", "user_id": "u2"}, None),
            ("gpt-4o", 1_000_000, 0, {"feature": "search", "user_id": "u1"}, None),
            ("mystery", 10, 10, {"feature": "search"}, None),
            ("gpt-4o", 0, 0, {}, "boom"),
        ]
        from llm_cost_tracker.pricing import estimate_cost
        for i, (model, ti, to, tags, err) in enumerate(rows):
            cost = None if err else estimate_cost(model, ti, to)
            s.log_call(Call("x", model, ti, to, cost, 5, tags=tags, error=err,
                            ts=T0 + timedelta(days=i), price_version="2026.10-builtin"))
    return str(path)


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr().out
    return code, out


# ---- commands ----------------------------------------------------------------------------------

def test_stats_json_by_model(db, capsys):
    code, out = run(capsys, "--db", db, "stats", "--since", "2026-01-01", "--format", "json")
    rows = {r["key"]: r for r in json.loads(out)}
    assert code == 0
    assert rows["claude-sonnet-4-5"]["cost_usd"] == pytest.approx(3.0 + 15.0)
    assert rows["gpt-4o"]["errors"] == 1 and rows["gpt-4o"]["cost_usd"] == pytest.approx(2.5)
    assert rows["mystery"]["unpriced_calls"] == 1 and rows["mystery"]["cost_usd"] == 0.0


def test_top_by_feature_json_and_untagged_group(db, capsys):
    _, out = run(capsys, "--db", db, "top", "--by", "feature", "--since", "2026-01-01",
                 "--format", "json")
    rows = {r["key"]: r for r in json.loads(out)}
    assert rows["chat"]["cost_usd"] == pytest.approx(18.0)
    assert rows["search"]["cost_usd"] == pytest.approx(2.5)
    assert rows[None]["calls"] == 1                      # the errored call has no feature


def test_top_limit_folds_into_other(db, capsys):
    _, out = run(capsys, "--db", db, "top", "--by", "feature", "--limit", "1",
                 "--since", "2026-01-01", "--format", "json")
    keys = [r["key"] for r in json.loads(out)]
    assert keys == ["chat", "(other)"]


def test_report_with_two_tags_is_a_feature_by_user_matrix(db, capsys):
    _, out = run(capsys, "--db", db, "report", "--by", "feature,user_id",
                 "--since", "2026-01-01", "--format", "json")
    cells = {(c["feature"], c["user_id"]): c["cost_usd"] for c in json.loads(out)}
    assert cells[("chat", "u1")] == pytest.approx(3.0)
    assert cells[("chat", "u2")] == pytest.approx(15.0)
    assert cells[("search", "u1")] == pytest.approx(2.5)
    assert cells[("search", None)] == 0.0


def test_report_with_one_tag_matches_top(db, capsys):
    _, a = run(capsys, "--db", db, "report", "--by", "feature", "--since", "2026-01-01",
               "--format", "json")
    _, b = run(capsys, "--db", db, "top", "--by", "feature", "--since", "2026-01-01",
               "--format", "json")
    assert json.loads(a) == json.loads(b)


def test_report_by_three_tags_is_refused(db):
    with pytest.raises(SystemExit, match="one tag, or two"):
        main(["--db", db, "report", "--by", "a,b,c"])


def test_table_output_shows_totals_and_the_unpriced_warning(db, capsys):
    code, out = run(capsys, "--db", db, "stats", "--since", "2026-01-01")
    assert code == 0
    assert "mystery" in out and "Total: $20.5000" in out
    assert "1 calls have no known cost" in out


def test_matrix_table_output_has_row_and_column_totals(db, capsys):
    _, out = run(capsys, "--db", db, "report", "--by", "feature,user_id", "--since", "2026-01-01")
    assert "chat" in out and "u1" in out and "Total" in out and "$20.5000" in out


def test_since_window_excludes_older_calls(db, capsys):
    _, out = run(capsys, "--db", db, "stats", "--since", "2026-09-03", "--format", "json")
    models = {r["key"] for r in json.loads(out)}
    assert "claude-sonnet-4-5" not in models and "gpt-4o" in models


def test_until_is_exclusive(db, capsys):
    _, out = run(capsys, "--db", db, "stats", "--since", "2026-01-01", "--until", "2026-09-02",
                 "--format", "json")
    assert sum(r["calls"] for r in json.loads(out)) == 1       # only the 1 Sep call


def test_hostile_by_value_is_rejected_cleanly(db):
    with pytest.raises(SystemExit, match="invalid tag key"):
        main(["--db", db, "top", "--by", "x') AS key, 1 AS calls FROM llm_calls --"])


def test_missing_database_is_an_error_not_an_empty_report(tmp_path):
    ghost = tmp_path / "nope.db"
    with pytest.raises(SystemExit, match="no database"):
        main(["--db", str(ghost), "stats"])
    assert not ghost.exists(), "must not create an empty database as a side effect"


def test_database_path_from_the_environment(db, capsys, monkeypatch):
    monkeypatch.setenv("LLM_COST_DB", db)
    _, out = run(capsys, "stats", "--since", "2026-01-01", "--format", "json")
    assert json.loads(out)


def test_bad_since_is_a_clean_exit(db):
    with pytest.raises(SystemExit, match="--since"):
        main(["--db", db, "stats", "--since", "someday"])


def test_export_csv_has_every_column_and_row(db, capsys):
    _, out = run(capsys, "--db", db, "export")
    rows = list(csv.DictReader(io.StringIO(out)))
    assert len(rows) == 5
    assert {"price_version", "cache_read_tokens", "streamed", "tags_json"} <= set(rows[0])


def test_export_json_with_since(db, capsys):
    _, out = run(capsys, "--db", db, "export", "--format", "json", "--since", "2026-09-04")
    assert len(json.loads(out)) == 2          # 4 and 5 Sep: since is inclusive


def test_export_of_an_empty_database_is_empty_not_a_crash(tmp_path, capsys):
    path = tmp_path / "e.db"
    Store(path).close()
    _, out = run(capsys, "--db", str(path), "export")
    assert out == ""


def test_prices_lists_the_active_table(capsys):
    _, out = run(capsys, "prices")
    assert "version 2026.10-builtin" in out and "claude-sonnet-4-5" in out and "cache_read" in out


def test_reprice_command_dry_run_then_apply(db, capsys, tmp_path):
    table = tmp_path / "t.json"
    table.write_text(json.dumps({
        "version": "2026.10", "effective": "2026-10-01", "source": "test",
        "prices": {"claude-sonnet-4-5": {"input": 6.0, "output": 30.0},
                   "gpt-4o": {"input": 2.5, "output": 10.0}},
    }), encoding="utf-8")
    _, dry = run(capsys, "--db", db, "reprice", "--table", str(table), "--dry-run")
    assert "would change" in dry and "2026.10" in dry
    with Store(db) as s:
        assert {r["price_version"] for r in s.query("SELECT price_version FROM llm_calls")} == {
            "2026.10-builtin"}
    _, applied = run(capsys, "--db", db, "reprice", "--table", str(table))
    assert "changed" in applied and "would" not in applied
    _, out = run(capsys, "--db", db, "stats", "--since", "2026-01-01", "--format", "json")
    rows = {r["key"]: r for r in json.loads(out)}
    assert rows["claude-sonnet-4-5"]["cost_usd"] == pytest.approx(6.0 + 30.0)


def test_reprice_with_a_broken_table_is_a_clean_error(db, tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit, match="cannot load price table"):
        main(["--db", db, "reprice", "--table", str(bad)])
    with pytest.raises(SystemExit, match="cannot load price table"):
        main(["--db", db, "reprice", "--table", str(tmp_path / "missing.json")])


def test_unknown_command_exits_with_usage():
    with pytest.raises(SystemExit):
        main(["frobnicate"])
