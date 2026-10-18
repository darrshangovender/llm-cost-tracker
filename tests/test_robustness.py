"""Regression tests for defects found by independent review against the real SDK shapes."""

from __future__ import annotations

import asyncio
import copy
import csv
import io
import json
import warnings
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS

import pytest

from llm_cost_tracker import by_tag, matrix, set_price, tagged, total, track
from llm_cost_tracker import wrapper as wrapper_mod
from llm_cost_tracker.cli import main
from llm_cost_tracker.pricing import PriceTable, estimate_cost, price_for
from llm_cost_tracker.store import Call, Store
from tests.conftest import (
    FakeAnthropic,
    FakeAsyncAnthropic,
    FakeAsyncDefAnthropic,
    FakeAsyncOpenAI,
    FakeAsyncStream,
    FakeOpenAI,
    FakeStream,
    a_delta,
    a_response,
    a_start,
    a_stop,
    a_text,
    o_chunk,
    o_response,
)

T0 = datetime(2026, 9, 1, tzinfo=UTC)


def rows(store):
    return store.query("SELECT * FROM llm_calls ORDER BY id")


# ---- async detection: the real SDKs' create() is a plain def returning a coroutine ------------

@pytest.mark.parametrize("fake_cls", [FakeAsyncAnthropic, FakeAsyncDefAnthropic])
def test_async_success_is_logged_with_real_usage_after_the_await(store, fake_cls):
    """With `iscoroutinefunction` detection a real AsyncAnthropic row was written BEFORE the
    call finished, with zero tokens, no cost and no error, and `stream=True` raised."""
    client = track(fake_cls(a_response(10, 20)), store=store)

    async def go():
        coro = client.messages.create(model="claude-sonnet-4-5", messages=[])
        assert rows(store) == [], "nothing may be logged until the coroutine is awaited"
        return await coro

    asyncio.run(go())
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"], r["error"]) == (10, 20, None)
    assert r["cost_usd"] == pytest.approx((10 * 3 + 20 * 15) / 1e6)


@pytest.mark.parametrize("fake_cls", [FakeAsyncAnthropic, FakeAsyncDefAnthropic])
def test_async_failure_is_logged_as_an_error_when_awaited(store, fake_cls):
    client = track(fake_cls(raises=TimeoutError("upstream")), store=store)
    with pytest.raises(TimeoutError):
        asyncio.run(client.messages.create(model="claude-sonnet-4-5", messages=[]))
    (r,) = rows(store)
    assert r["error"] == "upstream" and r["cost_usd"] is None


def test_async_stream_call_can_be_awaited_to_get_a_stream(store):
    stream = FakeAsyncStream([a_start(25), a_delta(40), a_stop()])
    client = track(FakeAsyncAnthropic(stream=stream), store=store)

    async def go():
        s = await client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
        async with s:
            return [e async for e in s]

    assert len(asyncio.run(go())) == 3
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"], r["streamed"]) == (25, 40, 1)
    assert r["cost_usd"] == pytest.approx((25 * 3 + 40 * 15) / 1e6)
    assert stream.closed


def test_async_openai_with_the_real_shape(store):
    client = track(FakeAsyncOpenAI(o_response(5, 6)), store=store)
    asyncio.run(client.chat.completions.create(model="gpt-4o", messages=[]))
    assert rows(store)[0]["output_tokens"] == 6


# ---- cancellation and BaseException ------------------------------------------------------------

def test_a_cancelled_call_is_logged_and_the_cancellation_propagates(store):
    class SlowAsync:
        def __init__(self):
            async def _run(kw):
                await asyncio.sleep(5)

            self.messages = NS(create=lambda **kw: _run(kw))

    SlowAsync.__name__ = "SlowAsyncAnthropic"
    client = track(SlowAsync(), store=store)

    async def go():
        await asyncio.wait_for(client.messages.create(model="claude-sonnet-4-5", messages=[]),
                               timeout=0.05)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(go())
    (r,) = rows(store)
    assert r["error"] in ("CancelledError", "TimeoutError") and r["cost_usd"] is None


def test_keyboard_interrupt_during_a_call_is_logged_then_reraised(store):
    client = track(FakeAnthropic(raises=KeyboardInterrupt()), store=store)
    with pytest.raises(KeyboardInterrupt):
        client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert rows(store)[0]["error"] == "KeyboardInterrupt"


def test_a_stream_cancelled_mid_iteration_is_logged(store):
    class Hanging:
        def __aiter__(self):
            async def gen():
                yield a_start(25)
                await asyncio.sleep(5)
            return gen()

    client = track(FakeAsyncAnthropic(stream=Hanging()), store=store)

    async def go():
        s = await client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)

        async def consume():
            async for _ in s:
                pass

        await asyncio.wait_for(consume(), timeout=0.05)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(go())
    (r,) = rows(store)
    assert r["error"] and r["cost_usd"] is None and r["input_tokens"] == 25


# ---- streams that did not finish are not priced as if they had -----------------------------------

def test_a_stream_that_ends_without_message_stop_has_unknown_cost(store):
    stream = FakeStream([a_start(25), a_text(), a_delta(7)])        # truncated: no message_stop
    client = track(FakeAnthropic(stream=stream), store=store)
    list(client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True))
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"]) == (25, 7)
    assert r["cost_usd"] is None and r["error"] is None


def test_a_complete_stream_is_priced(store):
    stream = FakeStream([a_start(25), a_delta(40), a_stop()])
    client = track(FakeAnthropic(stream=stream), store=store)
    list(client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True))
    assert rows(store)[0]["cost_usd"] == pytest.approx((25 * 3 + 40 * 15) / 1e6)


def test_breaking_out_of_a_with_block_early_does_not_record_a_cost(store):
    stream = FakeStream([a_start(25), a_text(), a_delta(5), a_text(), a_delta(40), a_stop()])
    client = track(FakeAnthropic(stream=stream), store=store)
    with client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True) as s:
        for event in s:
            if event.type == "content_block_delta":
                break
    assert rows(store)[0]["cost_usd"] is None


# ---- provider details ---------------------------------------------------------------------------------

def test_openai_cached_prompt_tokens_are_billed_at_the_cached_rate(store):
    usage = NS(prompt_tokens=1000, completion_tokens=100,
               prompt_tokens_details=NS(cached_tokens=600))
    client = track(FakeOpenAI(NS(usage=usage, choices=[])), store=store)
    client.chat.completions.create(model="gpt-4o", messages=[])
    (r,) = rows(store)
    assert (r["input_tokens"], r["cache_read_tokens"], r["output_tokens"]) == (400, 600, 100)
    assert r["cost_usd"] == pytest.approx((400 * 2.5 + 600 * 1.25 + 100 * 10) / 1e6)


def test_openai_stream_usage_chunk_with_cached_tokens(store):
    usage = NS(prompt_tokens=100, completion_tokens=10, prompt_tokens_details=NS(cached_tokens=40))
    stream = FakeStream([o_chunk(), o_chunk(usage)])
    client = track(FakeOpenAI(stream=stream), store=store)
    list(client.chat.completions.create(model="gpt-4o", messages=[], stream=True))
    assert rows(store)[0]["cache_read_tokens"] == 40


def test_cached_tokens_cannot_exceed_the_prompt_tokens(store):
    usage = NS(prompt_tokens=10, completion_tokens=1, prompt_tokens_details=NS(cached_tokens=99))
    track(FakeOpenAI(NS(usage=usage, choices=[])), store=store).chat.completions.create(
        model="gpt-4o", messages=[])
    r = rows(store)[0]
    assert r["input_tokens"] == 0 and r["cache_read_tokens"] == 10


@pytest.mark.parametrize("dated,base", [
    ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
    ("gpt-4o-2024-08-06", "gpt-4o"),
    ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
])
def test_dated_snapshot_ids_are_priced_as_the_undated_model(dated, base):
    assert price_for(dated) == price_for(base) is not None
    assert estimate_cost(dated, 1_000, 1_000) == pytest.approx(estimate_cost(base, 1_000, 1_000))


@pytest.mark.parametrize("model", ["claude-haiku-4-5-latest", "gpt-4o-ultra", "claude", "",
                                   "claude-haiku-4-5-2025"])
def test_other_suffixes_do_not_fall_back_to_a_guess(model):
    assert price_for(model) is None


def test_shipped_prices_match_the_providers_pages_read_on_2026_10_14():
    """Figures copied from platform.claude.com/docs/en/about-claude/pricing and
    developers.openai.com/api/docs/pricing. The 0.1.0 table had Haiku 4.5 at 0.80/4 (that is
    Haiku 3.5) and Opus 4.7 at 15/75 (that is retired Opus 4/4.1), a 3x overstatement."""
    expect = {
        "claude-haiku-4-5": (1.0, 5.0, 0.10), "claude-opus-4-7": (5.0, 25.0, 0.50),
        "claude-opus-4-8": (5.0, 25.0, 0.50), "claude-opus-5-5": (4.0, 20.0, 0.20),
        "claude-sonnet-4-5": (3.0, 15.0, 0.30), "claude-sonnet-5-5": (2.0, 10.0, 0.10),
        "claude-fable-5": (10.0, 50.0, 1.0), "claude-fable-5-1": (10.0, 50.0, 0.25),
        "gpt-4o": (2.5, 10.0, 1.25), "gpt-4o-mini": (0.15, 0.60, 0.075), "o1": (15.0, 60.0, 7.5),
    }
    for model, (i, o, c) in expect.items():
        p = price_for(model)
        assert (p.input, p.output, p.cache_read) == (i, o, c), model
    for model in ("claude-haiku-4-5", "claude-opus-4-7", "claude-fable-5"):
        assert price_for(model).cache_write == pytest.approx(price_for(model).input * 1.25)
    assert price_for("claude-sonnet-4-7") is None, "not on the provider's page: not shipped"
    assert price_for("o1-mini") is None


# ---- tags -----------------------------------------------------------------------------------------------------

def test_mixed_type_tag_keys_do_not_lose_the_row(store):
    store.log_call(Call("x", "m", 1, 1, 0.5, 1, tags={1: "a", "b": "c"}))
    assert json.loads(rows(store)[0]["tags_json"]) == {"1": "a", "b": "c"}


def test_nan_and_infinity_in_tags_are_stored_as_strings_not_invalid_json(store):
    store.log_call(Call("x", "m", 1, 1, 0.5, 1,
                        tags={"ratio": float("nan"), "big": float("inf"), "nested": [float("-inf")]}))
    tags = json.loads(rows(store)[0]["tags_json"])
    assert tags == {"big": "inf", "nested": ["-inf"], "ratio": "nan"}
    assert by_tag(store, "ratio")[0].key == "nan"


def test_tagged_survives_being_reset_in_a_different_context():
    """A generator that yields inside `with tagged()` can be resumed in another context."""
    import contextvars

    def gen():
        with tagged(a=1):
            yield 1

    def start():
        g = gen()
        next(g)
        return g

    g = contextvars.copy_context().run(start)       # the token belongs to this context...
    contextvars.copy_context().run(lambda: list(g))   # ...and the block ends in another one


def test_store_failures_are_counted_even_though_python_warns_only_once(store):
    class Broken:
        def log_call(self, call):
            raise OSError("disk full")

    before = wrapper_mod.log_failure_count()
    client = track(FakeAnthropic(), store=Broken())      # type: ignore[arg-type]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(3):
            client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert wrapper_mod.log_failure_count() == before + 3


def test_copying_a_tracked_stream_does_not_recurse_forever(store):
    client = track(FakeAnthropic(stream=FakeStream([a_start(1), a_delta(1), a_stop()])),
                   store=store)
    s = client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
    with pytest.raises((TypeError, AttributeError)):
        copy.deepcopy(s)          # may fail (generators cannot be copied) but must not hit RecursionError


# ---- reports: tag values that print the same ------------------------------------------------------------------

def test_tag_values_of_different_json_types_that_print_alike_are_one_group_and_nothing_is_lost(store):
    """"1", 1, 1.0 and true all print as "1". The matrix overwrote cells and lost cost."""
    for v in ("1", 1, 1.0, True):
        store.log_call(Call("x", "gpt-4o", 1, 1, 0.25, 1, tags={"team": v, "env": "p"}))
    (row,) = by_tag(store, "team")
    assert row.key == "1" and row.calls == 4 and row.cost_usd == pytest.approx(1.0)
    m = matrix(store, "team", "env")
    assert m.cells == {("1", "p"): pytest.approx(1.0)} and m.calls == {("1", "p"): 4}
    assert m.grand_total() == pytest.approx(total(store).cost_usd)


# ---- reprice: dropped models ---------------------------------------------------------------------------------------

def ledger_for_reprice(store):
    store.log_call(Call("x", "m1", 1_000_000, 0, 1.0, 1, ts=T0, price_version="v1"))
    store.log_call(Call("x", "m2", 1_000_000, 0, 10.0, 1, ts=T0 + timedelta(hours=1),
                        price_version="v1"))


PARTIAL = PriceTable("v2", T0.date(), "t", {"m1": __import__("llm_cost_tracker").Price(2.0, 0.0)})


def test_reprice_refuses_to_silently_erase_the_cost_of_models_missing_from_the_new_table(store):
    from llm_cost_tracker import reprice

    ledger_for_reprice(store)
    before = rows(store)
    with pytest.raises(ValueError, match=r"1 calls .*\$10\.0000.* would become unpriced"):
        reprice(store, PARTIAL)
    assert rows(store) == before, "refusal must not change anything"


def test_dry_run_reports_what_would_be_lost(store):
    from llm_cost_tracker import reprice

    ledger_for_reprice(store)
    res = reprice(store, PARTIAL, dry_run=True)
    assert (res.newly_unpriced, res.newly_unpriced_old_usd) == (1, 10.0)


def test_allow_unpriced_applies_and_keeps_the_previous_cost_for_audit(store):
    from llm_cost_tracker import reprice

    ledger_for_reprice(store)
    res = reprice(store, PARTIAL, allow_unpriced=True)
    assert res.newly_unpriced == 1
    got = {r["model"]: (r["cost_usd"], r["cost_usd_prev"]) for r in rows(store)}
    assert got["m1"] == (pytest.approx(2.0), pytest.approx(1.0))
    assert got["m2"] == (None, pytest.approx(10.0))


def test_cli_reprice_refuses_then_accepts_with_the_flag(tmp_path, capsys):
    db = tmp_path / "r.db"
    with Store(db) as s:
        ledger_for_reprice(s)
    table = tmp_path / "t.json"
    table.write_text(json.dumps(PARTIAL.to_dict()), encoding="utf-8")
    with pytest.raises(SystemExit, match="would become unpriced"):
        main(["--db", str(db), "reprice", "--table", str(table)])
    main(["--db", str(db), "reprice", "--table", str(table), "--dry-run"])
    assert "WARNING: 1 calls carrying $10.0000" in capsys.readouterr().out
    main(["--db", str(db), "reprice", "--table", str(table), "--allow-unpriced"])
    assert "WARNING" in capsys.readouterr().out


# ---- CLI details ---------------------------------------------------------------------------------------------------------

@pytest.fixture
def small_db(tmp_path):
    path = tmp_path / "s.db"
    with Store(path) as s:
        for i in range(3):
            s.log_call(Call("x", "gpt-4o", 1, 1, 0.5, 1, ts=T0 + timedelta(days=i),
                            tags={"feature": "=HYPERLINK(\"http://evil\")" if i == 0 else "ok"}))
    return str(path)


def test_export_honours_until(small_db, capsys):
    main(["--db", small_db, "export", "--format", "json", "--until", "2026-09-03"])
    assert len(json.loads(capsys.readouterr().out)) == 2          # 1 and 2 Sep, not 3 Sep
    main(["--db", small_db, "export", "--format", "json", "--since", "2026-09-02",
          "--until", "2026-09-03"])
    assert len(json.loads(capsys.readouterr().out)) == 1


def test_csv_export_uses_plain_newlines_and_neutralises_formulas(small_db, capsys):
    main(["--db", small_db, "export"])
    out = capsys.readouterr().out
    assert "\r" not in out
    recs = list(csv.DictReader(io.StringIO(out)))
    assert recs[0]["tags_json"].startswith("{") and len(recs) == 3
    # a value that starts with = inside a tag is JSON, but model/error text could start with it
    with Store(small_db) as s:
        s.log_call(Call("x", "=cmd|' /C calc'!A0", 1, 1, None, 1, error="+1+1", ts=T0))
    main(["--db", small_db, "export"])
    recs = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    bad = [r for r in recs if r["model"].startswith("'=")]
    assert bad and bad[0]["error"] == "'+1+1"


def test_prices_with_a_missing_table_is_a_clean_error(tmp_path):
    with pytest.raises(SystemExit, match="cannot load price table"):
        main(["prices", "--table", str(tmp_path / "nope.json")])


def test_report_matrix_with_limit_is_refused_not_ignored(small_db):
    with pytest.raises(SystemExit, match="--limit applies to a single tag"):
        main(["--db", small_db, "report", "--by", "feature,env", "--limit", "5"])


def test_store_migration_is_idempotent_and_adds_the_audit_column(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE llm_calls (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, "
                 "provider TEXT NOT NULL, model TEXT NOT NULL, input_tokens INTEGER NOT NULL, "
                 "output_tokens INTEGER NOT NULL, cost_usd REAL, latency_ms INTEGER NOT NULL, "
                 "tags_json TEXT NOT NULL DEFAULT '{}', error TEXT)")
    conn.commit()
    conn.close()
    for _ in range(2):
        with Store(path) as s:
            cols = {r["name"] for r in s.query("PRAGMA table_info(llm_calls)")}
    assert {"cost_usd_prev", "price_version", "streamed", "cache_read_tokens"} <= cols


def test_set_price_still_works_with_dated_snapshot_ids():
    set_price("my-model", input=1.0, output=1.0)
    assert estimate_cost("my-model-20260101", 1_000_000, 0) == pytest.approx(1.0)
    assert estimate_cost("my-model", 1_000_000, 0) == pytest.approx(1.0)
