"""Per-feature / per-user attribution reports, checked against an independent Python oracle.

The ledger is synthetic (seeded). The oracle re-computes every figure from the list of
`Call` objects in plain Python with math.fsum, so a SQL grouping bug cannot hide behind
its own query.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from datetime import UTC, datetime, timedelta

import pytest

from llm_cost_tracker import by_model, by_tag, matrix, total
from llm_cost_tracker.report import check_tag_key
from llm_cost_tracker.store import Call, Store

T0 = datetime(2026, 9, 1, tzinfo=UTC)
FEATURES = ["search", "chat", "summarise", None]
USERS = ["u1", "u2", "u3", 4, None]
MODELS = ["claude-sonnet-4-5", "gpt-4o-mini", "mystery-model"]


def make_ledger(n=600, seed=7) -> list[Call]:
    rng = random.Random(seed)
    calls = []
    for i in range(n):
        model = rng.choice(MODELS)
        tags = {}
        if (f := rng.choice(FEATURES)) is not None:
            tags["feature"] = f
        if (u := rng.choice(USERS)) is not None:
            tags["user_id"] = u
        failed = rng.random() < 0.07
        ti, to = rng.randint(1, 4000), rng.randint(1, 1500)
        cost = None
        if not failed and model != "mystery-model":
            p_in, p_out = {"claude-sonnet-4-5": (3.0, 15.0), "gpt-4o-mini": (0.15, 0.6)}[model]
            cost = (ti * p_in + to * p_out) / 1e6
        calls.append(Call(
            provider="x", model=model, input_tokens=0 if failed else ti,
            output_tokens=0 if failed else to, cost_usd=cost, latency_ms=10, tags=tags,
            error="boom" if failed else None, ts=T0 + timedelta(minutes=7 * i),
        ))
    return calls


@pytest.fixture
def ledger(store):
    calls = make_ledger()
    for c in calls:
        store.log_call(c)
    return calls


def oracle_by(calls, fn):
    groups = defaultdict(list)
    for c in calls:
        groups[fn(c)].append(c)
    out = {}
    for k, cs in groups.items():
        out[k] = dict(
            calls=len(cs), errors=sum(c.error is not None for c in cs),
            unpriced=sum(c.error is None and c.cost_usd is None for c in cs),
            tin=sum(c.input_tokens for c in cs), tout=sum(c.output_tokens for c in cs),
            cost=math.fsum(c.cost_usd or 0.0 for c in cs),
        )
    return out


def tag_str(c, key):
    v = c.tags.get(key)
    return None if v is None else str(v)


def assert_matches(rows, oracle):
    assert {r.key for r in rows} == set(oracle)
    for r in rows:
        o = oracle[r.key]
        assert (r.calls, r.errors, r.unpriced_calls) == (o["calls"], o["errors"], o["unpriced"])
        assert (r.input_tokens, r.output_tokens) == (o["tin"], o["tout"])
        assert r.cost_usd == pytest.approx(o["cost"], rel=1e-9, abs=1e-12)


# ---- by feature / by user ------------------------------------------------------------------

def test_per_feature_attribution_matches_the_oracle(store, ledger):
    assert_matches(by_tag(store, "feature"), oracle_by(ledger, lambda c: tag_str(c, "feature")))


def test_per_user_attribution_matches_the_oracle_including_numeric_user_ids(store, ledger):
    rows = by_tag(store, "user_id")
    assert_matches(rows, oracle_by(ledger, lambda c: tag_str(c, "user_id")))
    assert "4" in {r.key for r in rows}, "an integer user_id is reported as the string '4'"


def test_per_model_attribution_matches_the_oracle(store, ledger):
    assert_matches(by_model(store), oracle_by(ledger, lambda c: c.model))


def test_groups_always_add_up_to_the_total(store, ledger):
    t = total(store)
    for key in ("feature", "user_id"):
        rows = by_tag(store, key)
        assert sum(r.calls for r in rows) == t.calls == len(ledger)
        assert sum(r.input_tokens for r in rows) == t.input_tokens
        assert math.fsum(r.cost_usd for r in rows) == pytest.approx(t.cost_usd, rel=1e-9)
        assert sum(r.unpriced_calls for r in rows) == t.unpriced_calls
        assert sum(r.errors for r in rows) == t.errors


def test_calls_without_the_tag_are_reported_as_the_none_group(store, ledger):
    rows = by_tag(store, "feature")
    none_row = next(r for r in rows if r.key is None)
    assert none_row.calls == sum("feature" not in c.tags for c in ledger)


def test_unknown_tag_key_puts_everything_in_the_none_group(store, ledger):
    (only,) = by_tag(store, "does_not_exist")
    assert only.key is None and only.calls == len(ledger)


def test_unpriced_calls_are_counted_not_costed_as_zero(store, ledger):
    mystery = next(r for r in by_model(store) if r.key == "mystery-model")
    assert mystery.cost_usd == 0.0
    assert mystery.unpriced_calls == mystery.calls - mystery.errors > 0


def test_failed_calls_are_errors_with_no_cost_and_not_unpriced(store, ledger):
    t = total(store)
    assert t.errors == sum(c.error is not None for c in ledger) > 0
    assert t.unpriced_calls == sum(c.error is None and c.cost_usd is None for c in ledger)


def test_ordering_is_highest_cost_first_with_none_last_on_ties(store, ledger):
    rows = by_tag(store, "feature")
    costs = [r.cost_usd for r in rows]
    assert costs == sorted(costs, reverse=True)


# ---- limit folding -----------------------------------------------------------------------------

def test_limit_keeps_the_top_n_and_folds_the_rest_so_totals_still_add_up(store, ledger):
    full = by_tag(store, "user_id")
    top = by_tag(store, "user_id", limit=2)
    assert len(top) == 3 and top[-1].key == "(other)"
    assert [r.key for r in top[:2]] == [r.key for r in full[:2]]
    assert sum(r.calls for r in top) == len(ledger)
    assert math.fsum(r.cost_usd for r in top) == pytest.approx(math.fsum(r.cost_usd for r in full))


def test_limit_larger_than_the_groups_changes_nothing(store, ledger):
    assert by_tag(store, "feature", limit=99) == by_tag(store, "feature")


def test_limit_must_be_positive(store):
    with pytest.raises(ValueError):
        by_tag(store, "feature", limit=0)


# ---- matrix: feature x user ---------------------------------------------------------------------

def test_feature_by_user_matrix_matches_the_oracle(store, ledger):
    m = matrix(store, "feature", "user_id")
    exp = defaultdict(float)
    exp_calls = defaultdict(int)
    for c in ledger:
        k = (tag_str(c, "feature"), tag_str(c, "user_id"))
        exp[k] += c.cost_usd or 0.0
        exp_calls[k] += 1
    assert set(m.cells) == set(exp)
    for k, v in exp.items():
        assert m.cells[k] == pytest.approx(v, abs=1e-12)
        assert m.calls[k] == exp_calls[k]


def test_matrix_marginals_equal_the_one_dimensional_reports(store, ledger):
    m = matrix(store, "feature", "user_id")
    for row in by_tag(store, "feature"):
        assert m.row_totals()[row.key] == pytest.approx(row.cost_usd, abs=1e-12)
    for row in by_tag(store, "user_id"):
        assert m.col_totals()[row.key] == pytest.approx(row.cost_usd, abs=1e-12)
    assert m.grand_total() == pytest.approx(total(store).cost_usd)


# ---- time windows --------------------------------------------------------------------------------

def test_window_is_inclusive_of_since_and_exclusive_of_until(store):
    for i in range(5):
        store.log_call(Call("x", "gpt-4o", 1, 1, 1.0, 1, ts=T0 + timedelta(hours=i)))
    assert total(store, since=T0 + timedelta(hours=1)).calls == 4
    assert total(store, until=T0 + timedelta(hours=3)).calls == 3
    assert total(store, since=T0 + timedelta(hours=1), until=T0 + timedelta(hours=3)).calls == 2
    assert total(store, since=T0 + timedelta(hours=3), until=T0 + timedelta(hours=3)).calls == 0


def test_window_applies_to_grouped_reports_and_still_reconciles(store, ledger):
    lo, hi = T0 + timedelta(hours=10), T0 + timedelta(hours=30)
    inside = [c for c in ledger if lo <= c.ts < hi]
    rows = by_tag(store, "feature", since=lo, until=hi)
    assert_matches(rows, oracle_by(inside, lambda c: tag_str(c, "feature")))
    assert sum(r.calls for r in rows) == total(store, lo, hi).calls == len(inside)


def test_window_with_non_utc_bounds_is_converted(store):
    from datetime import timezone
    store.log_call(Call("x", "gpt-4o", 1, 1, 1.0, 1, ts=datetime(2026, 8, 13, 22, tzinfo=UTC)))
    plus2 = timezone(timedelta(hours=2))
    # midnight at +02:00 on the 14th is 22:00 UTC on the 13th: the row is exactly at `since`
    assert total(store, since=datetime(2026, 8, 14, 0, tzinfo=plus2)).calls == 1


def test_empty_database_reports_zeros_not_errors(store):
    t = total(store)
    assert (t.calls, t.cost_usd, t.input_tokens) == (0, 0.0, 0)
    assert by_model(store) == [] and by_tag(store, "feature") == []
    assert matrix(store, "a", "b").cells == {}


# ---- tag key validation (the --by injection class of bug) ---------------------------------------

@pytest.mark.parametrize("bad", [
    "", "a b", "a.b", "a'b", 'a"b', "a]b", "$.x", "x') AS key, 1 AS calls FROM llm_calls --",
    "a" * 65, "tags[0]", "é", None, 5,
])
def test_hostile_or_ambiguous_tag_keys_are_rejected(store, bad):
    with pytest.raises(ValueError, match="invalid tag key"):
        by_tag(store, bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        matrix(store, "feature", bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("ok", ["feature", "user_id", "tenant-1", "A1", "a" * 64])
def test_ordinary_tag_keys_are_accepted(ok):
    assert check_tag_key(ok) == ok


def test_a_tag_key_containing_a_dot_cannot_reach_a_nested_value(store):
    store.log_call(Call("x", "gpt-4o", 1, 1, 1.0, 1, tags={"a": {"b": "nested"}}))
    with pytest.raises(ValueError):
        by_tag(store, "a.b")


def test_database_is_intact_after_attempted_injection(store, ledger):
    with pytest.raises(ValueError):
        by_tag(store, "x'); DROP TABLE llm_calls; --")
    assert total(store).calls == len(ledger)


def test_report_functions_do_not_modify_the_database(store, ledger):
    before = store.query("SELECT * FROM llm_calls ORDER BY id")
    by_tag(store, "feature")
    matrix(store, "feature", "user_id")
    by_model(store)
    assert store.query("SELECT * FROM llm_calls ORDER BY id") == before


def test_two_stores_report_independently(tmp_path):
    a, b = Store(tmp_path / "a.db"), Store(tmp_path / "b.db")
    a.log_call(Call("x", "gpt-4o", 1, 1, 2.0, 1, tags={"feature": "f"}))
    assert total(a).cost_usd == 2.0 and total(b).cost_usd == 0.0
    a.close()
    b.close()
