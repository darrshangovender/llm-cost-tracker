"""Instrumentation of provider clients: sync, async, streaming, tags, failure paths."""

from __future__ import annotations

import asyncio
import threading
import time
import warnings
from types import SimpleNamespace as NS

import pytest

from llm_cost_tracker import set_price, tagged, track, untrack
from llm_cost_tracker.store import Call, Store
from tests.conftest import (
    FakeAnthropic,
    FakeAsyncAnthropic,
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

SONNET_COST_10_20 = (10 * 3.00 + 20 * 15.00) / 1_000_000


def rows(store):
    return store.query("SELECT * FROM llm_calls ORDER BY id")


# ---- the original test, kept ----------------------------------------------------------

def test_wrapper_logs_call(tmp_path):
    store = Store(tmp_path / "test.db")
    client = track(FakeAnthropic(), tags={"feature": "test"}, store=store)
    resp = client.messages.create(model="claude-sonnet-4-5", max_tokens=512, messages=[])
    assert resp.usage.input_tokens == 10
    r = store.query("SELECT * FROM llm_calls")
    assert len(r) == 1
    assert r[0]["model"] == "claude-sonnet-4-5"
    assert r[0]["input_tokens"] == 10
    assert r[0]["output_tokens"] == 20
    assert r[0]["cost_usd"] is not None


# ---- sync paths --------------------------------------------------------------------------

def test_anthropic_row_has_tokens_cost_provider_and_version(store):
    client = track(FakeAnthropic(), store=store)
    client.messages.create(model="claude-sonnet-4-5", max_tokens=1, messages=[])
    (r,) = rows(store)
    assert (r["provider"], r["input_tokens"], r["output_tokens"]) == ("anthropic", 10, 20)
    assert r["cost_usd"] == pytest.approx(SONNET_COST_10_20)
    assert r["price_version"] == "2026.10-builtin"
    assert r["error"] is None and r["streamed"] == 0 and r["latency_ms"] >= 0


def test_openai_row_uses_prompt_and_completion_tokens(store):
    client = track(FakeOpenAI(o_response(1000, 500)), store=store)
    client.chat.completions.create(model="gpt-4o", messages=[])
    (r,) = rows(store)
    assert (r["provider"], r["input_tokens"], r["output_tokens"]) == ("openai", 1000, 500)
    assert r["cost_usd"] == pytest.approx((1000 * 2.5 + 500 * 10.0) / 1e6)


def test_response_object_is_returned_untouched(store):
    resp = a_response()
    client = track(FakeAnthropic(resp), store=store)
    assert client.messages.create(model="claude-sonnet-4-5", messages=[]) is resp


def test_arguments_reach_the_sdk_unchanged(store):
    fake = FakeAnthropic()
    client = track(fake, store=store)
    client.messages.create(model="claude-sonnet-4-5", max_tokens=7, messages=[{"role": "user"}])
    assert fake.rec.calls == [{"model": "claude-sonnet-4-5", "max_tokens": 7,
                               "messages": [{"role": "user"}]}]


def test_failed_call_is_logged_with_error_and_reraised_as_the_same_exception(store):
    boom = ConnectionError("upstream 529")
    client = track(FakeAnthropic(raises=boom), store=store)
    with pytest.raises(ConnectionError) as ei:
        client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert ei.value is boom
    (r,) = rows(store)
    assert r["error"] == "upstream 529" and r["input_tokens"] == r["output_tokens"] == 0
    assert r["cost_usd"] is None


def test_long_error_messages_are_truncated(store):
    client = track(FakeOpenAI(raises=RuntimeError("x" * 5000)), store=store)
    with pytest.raises(RuntimeError):
        client.chat.completions.create(model="gpt-4o", messages=[])
    assert len(rows(store)[0]["error"]) == 500


def test_unknown_model_logs_tokens_but_a_null_cost(store):
    client = track(FakeAnthropic(), store=store)
    client.messages.create(model="brand-new-model", messages=[])
    (r,) = rows(store)
    assert r["cost_usd"] is None and r["input_tokens"] == 10


def test_set_price_makes_a_model_priced_and_tags_the_version(store):
    set_price("my-fine-tune", input=1.0, output=2.0)
    client = track(FakeAnthropic(), store=store)
    client.messages.create(model="my-fine-tune", messages=[])
    (r,) = rows(store)
    assert r["cost_usd"] == pytest.approx((10 * 1.0 + 20 * 2.0) / 1e6)
    assert r["price_version"] == "2026.10-builtin+local"


def test_response_without_usage_is_unknown_cost_not_zero_cost(store):
    client = track(FakeAnthropic(NS(content=[])), store=store)
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    (r,) = rows(store)
    assert r["cost_usd"] is None and r["input_tokens"] == 0


def test_none_and_junk_token_values_count_as_zero(store):
    weird = NS(usage=NS(input_tokens=None, output_tokens="12", cache_read_input_tokens=True))
    client = track(FakeAnthropic(weird), store=store)
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"], r["cache_read_tokens"]) == (0, 0, 0)


def test_cache_tokens_are_priced_at_cache_rates(store):
    fake = FakeAnthropic(a_response(100, 50, cache_read=1000, cache_write=200))
    client = track(fake, store=store)
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    (r,) = rows(store)
    expected = (100 * 3.0 + 50 * 15.0 + 1000 * 0.3 + 200 * 3.75) / 1e6
    assert r["cost_usd"] == pytest.approx(expected)
    assert (r["cache_read_tokens"], r["cache_write_tokens"]) == (1000, 200)


def test_cache_tokens_on_a_model_with_no_cache_rate_make_the_cost_unknown(store):
    set_price("plain", input=1.0, output=1.0)
    client = track(FakeAnthropic(a_response(10, 10, cache_read=500)), store=store)
    client.messages.create(model="plain", messages=[])
    assert rows(store)[0]["cost_usd"] is None


def test_latency_reflects_the_time_the_call_took(store):
    fake = FakeAnthropic()
    slow = fake.messages.create
    fake.messages.create = lambda **kw: (time.sleep(0.05), slow(**kw))[1]
    client = track(fake, store=store)
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert rows(store)[0]["latency_ms"] >= 40


def test_missing_model_kwarg_is_logged_as_empty_string(store):
    track(FakeAnthropic(), store=store).messages.create(messages=[])
    assert rows(store)[0]["model"] == ""


# ---- tags ---------------------------------------------------------------------------------

def tags_of(store):
    import json
    return [json.loads(r["tags_json"]) for r in rows(store)]


def test_tag_layers_merge_with_later_layers_winning(store):
    client = track(FakeAnthropic(), tags={"feature": "base", "env": "prod"}, store=store)
    with tagged(feature="ctx", user_id="u1"):
        client.messages.create(model="claude-sonnet-4-5", messages=[],
                               llm_cost_tags={"user_id": "call", "extra": 1})
    assert tags_of(store) == [{"env": "prod", "extra": 1, "feature": "ctx", "user_id": "call"}]


def test_per_call_tags_keyword_is_not_forwarded_to_the_sdk(store):
    fake = FakeAnthropic()
    track(fake, store=store).messages.create(
        model="claude-sonnet-4-5", messages=[], llm_cost_tags={"a": 1})
    assert "llm_cost_tags" not in fake.rec.calls[0]


def test_tagged_blocks_nest_and_restore(store):
    client = track(FakeAnthropic(), store=store)
    call = lambda: client.messages.create(model="claude-sonnet-4-5", messages=[])  # noqa: E731
    with tagged(a=1):
        with tagged(b=2):
            call()
        call()
    call()
    assert tags_of(store) == [{"a": 1, "b": 2}, {"a": 1}, {}]


def test_tagged_restores_even_when_the_block_raises(store):
    client = track(FakeAnthropic(), store=store)
    with pytest.raises(KeyError), tagged(a=1):
        raise KeyError("x")
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert tags_of(store) == [{}]


def test_mutating_the_tag_dict_later_does_not_rewrite_logged_rows(store):
    client = track(FakeAnthropic(), tags={"feature": "a"}, store=store)
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    client._llm_cost_tags["feature"] = "b"
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert tags_of(store) == [{"feature": "a"}, {"feature": "b"}]


def test_the_callers_tag_dict_is_copied_at_track_time(store):
    mine = {"feature": "a"}
    client = track(FakeAnthropic(), tags=mine, store=store)
    mine["feature"] = "changed"
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert tags_of(store) == [{"feature": "a"}]


def test_concurrent_threads_keep_their_own_attribution(store):
    """One request's tags must never be attributed to another thread's calls."""
    client = track(FakeAnthropic(), store=store)
    barrier = threading.Barrier(8)
    errors = []

    def worker(i):
        try:
            with tagged(user_id=f"u{i}"):
                barrier.wait()
                for _ in range(10):
                    client.messages.create(model="claude-sonnet-4-5", messages=[])
        except Exception as e:  # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    got = store.query("SELECT json_extract(tags_json,'$.user_id') u, COUNT(*) n "
                      "FROM llm_calls GROUP BY u ORDER BY u")
    assert got == [{"u": f"u{i}", "n": 10} for i in range(8)]


def test_non_json_tag_values_are_stringified_not_fatal(store):
    from datetime import date
    track(FakeAnthropic(), tags={"day": date(2026, 1, 2)}, store=store).messages.create(
        model="claude-sonnet-4-5", messages=[])
    assert tags_of(store) == [{"day": "2026-01-02"}]


# ---- track / untrack ------------------------------------------------------------------------

def test_unsupported_client_type_is_rejected():
    with pytest.raises(TypeError, match="Unknown LLM client type"):
        track(object(), store=Store(":memory:"))


def test_tracking_twice_is_refused_so_calls_are_not_double_counted(store):
    client = track(FakeAnthropic(), store=store)
    with pytest.raises(ValueError, match="already tracked"):
        track(client, store=store)


def test_untrack_restores_the_original_method(store):
    client = FakeAnthropic()
    original = client.messages.create
    track(client, store=store)
    assert client.messages.create is not original
    untrack(client)
    assert client.messages.create is original
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert rows(store) == []
    track(client, store=store)         # can be tracked again after untrack


def test_untrack_of_an_untracked_client_is_an_error():
    with pytest.raises(ValueError, match="not tracked"):
        untrack(FakeAnthropic())


def test_a_store_failure_never_breaks_the_llm_call():
    class BrokenStore:
        def log_call(self, call):
            raise OSError("disk full")

    resp = a_response()
    client = track(FakeAnthropic(resp), store=BrokenStore())     # type: ignore[arg-type]
    with pytest.warns(RuntimeWarning, match="disk full"):
        assert client.messages.create(model="claude-sonnet-4-5", messages=[]) is resp


def test_a_store_failure_on_the_error_path_does_not_mask_the_real_exception():
    class BrokenStore:
        def log_call(self, call):
            raise OSError("disk full")

    client = track(FakeAnthropic(raises=ValueError("the real error")),
                   store=BrokenStore())                           # type: ignore[arg-type]
    with warnings.catch_warnings(), pytest.raises(ValueError, match="the real error"):
        warnings.simplefilter("ignore")
        client.messages.create(model="claude-sonnet-4-5", messages=[])


def test_default_store_is_used_when_none_given(tmp_path, monkeypatch):
    import llm_cost_tracker.store as st

    monkeypatch.setattr(st, "_default", None)
    monkeypatch.setenv("LLM_COST_DB", str(tmp_path / "env.db"))
    client = track(FakeAnthropic())
    client.messages.create(model="claude-sonnet-4-5", messages=[])
    assert (tmp_path / "env.db").exists()
    assert st.default_store().query("SELECT COUNT(*) n FROM llm_calls")[0]["n"] == 1
    st._default.close()
    monkeypatch.setattr(st, "_default", None)


# ---- async -------------------------------------------------------------------------------------

def test_async_anthropic_success_and_failure(store):
    ok = track(FakeAsyncAnthropic(), tags={"k": "v"}, store=store)
    asyncio.run(ok.messages.create(model="claude-sonnet-4-5", messages=[]))
    bad = track(FakeAsyncAnthropic(raises=TimeoutError("slow")), store=store)
    with pytest.raises(TimeoutError):
        asyncio.run(bad.messages.create(model="claude-sonnet-4-5", messages=[]))
    r = rows(store)
    assert [x["error"] for x in r] == [None, "slow"]
    assert r[0]["cost_usd"] == pytest.approx(SONNET_COST_10_20)


def test_async_openai_is_instrumented(store):
    client = track(FakeAsyncOpenAI(o_response(5, 6)), store=store)
    asyncio.run(client.chat.completions.create(model="gpt-4o", messages=[]))
    (r,) = rows(store)
    assert (r["provider"], r["input_tokens"], r["output_tokens"]) == ("openai", 5, 6)


def test_async_calls_in_concurrent_tasks_keep_their_tags(store):
    client = track(FakeAsyncAnthropic(), store=store)

    async def one(i):
        with tagged(user_id=f"u{i}"):
            await asyncio.sleep(0.001 * (5 - i))
            await client.messages.create(model="claude-sonnet-4-5", messages=[])

    async def main():
        await asyncio.gather(*(one(i) for i in range(5)))

    asyncio.run(main())
    got = store.query("SELECT json_extract(tags_json,'$.user_id') u FROM llm_calls")
    assert sorted(g["u"] for g in got) == [f"u{i}" for i in range(5)]


# ---- streaming ---------------------------------------------------------------------------------

def anthropic_stream():
    return FakeStream([a_start(25), a_text(), a_text(), a_delta(10), a_text(), a_delta(40),
                       a_stop()])


def test_anthropic_stream_logs_once_at_exhaustion_with_summed_usage(store):
    client = track(FakeAnthropic(stream=anthropic_stream()), store=store)
    stream = client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
    assert rows(store) == [], "nothing is logged until the stream ends"
    events = list(stream)
    assert len(events) == 7
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"], r["streamed"]) == (25, 40, 1)
    assert r["cost_usd"] == pytest.approx((25 * 3.0 + 40 * 15.0) / 1e6)


def test_closing_a_finished_stream_does_not_log_twice(store):
    client = track(FakeAnthropic(stream=anthropic_stream()), store=store)
    stream = client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
    list(stream)
    stream.close()
    stream.close()
    assert len(rows(store)) == 1


def test_abandoning_a_stream_early_logs_the_usage_seen_so_far_on_close(store):
    client = track(FakeAnthropic(stream=anthropic_stream()), store=store)
    stream = client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
    next(stream)
    next(stream)
    stream.close()
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"]) == (25, 1)
    assert r["cost_usd"] is None, "output_tokens=1 is message_start's placeholder: cost unknown"
    assert stream._inner.closed


def test_stream_used_as_a_context_manager_logs_on_exit(store):
    client = track(FakeAnthropic(stream=anthropic_stream()), store=store)
    with client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True) as s:
        for _ in s:
            pass
    assert len(rows(store)) == 1


def test_exception_inside_the_with_block_is_recorded_on_the_row(store):
    client = track(FakeAnthropic(stream=anthropic_stream()), store=store)
    with pytest.raises(RuntimeError), client.messages.create(
        model="claude-sonnet-4-5", messages=[], stream=True
    ) as s:
        next(s)
        raise RuntimeError("consumer bug")
    assert rows(store)[0]["error"] == "consumer bug"


def test_stream_that_fails_midway_logs_partial_usage_and_the_error(store):
    stream = FakeStream([a_start(25), a_text(), a_delta(7), a_text()], fail_after=3)
    client = track(FakeAnthropic(stream=stream), store=store)
    with pytest.raises(ConnectionError):
        list(client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True))
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"]) == (25, 7)
    assert r["error"] == "stream dropped" and r["cost_usd"] is None


def test_stream_attributes_are_delegated_to_the_real_stream(store):
    client = track(FakeAnthropic(stream=anthropic_stream()), store=store)
    s = client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
    assert s.response == "raw-http-response"


def test_anthropic_stream_cache_usage_is_priced(store):
    stream = FakeStream([a_start(10, cache_read=2000, cache_write=100), a_delta(5), a_stop()])
    client = track(FakeAnthropic(stream=stream), store=store)
    list(client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True))
    (r,) = rows(store)
    assert r["cost_usd"] == pytest.approx((10 * 3 + 5 * 15 + 2000 * 0.3 + 100 * 3.75) / 1e6)


def test_openai_stream_without_usage_has_unknown_cost_by_default(store):
    stream = FakeStream([o_chunk(), o_chunk()])
    client = track(FakeOpenAI(stream=stream), store=store)
    list(client.chat.completions.create(model="gpt-4o", messages=[], stream=True))
    (r,) = rows(store)
    assert r["streamed"] == 1 and r["cost_usd"] is None and r["input_tokens"] == 0


def test_openai_stream_with_a_usage_chunk_is_priced(store):
    stream = FakeStream([o_chunk(), o_chunk(NS(prompt_tokens=100, completion_tokens=30))])
    client = track(FakeOpenAI(stream=stream), store=store)
    list(client.chat.completions.create(model="gpt-4o", messages=[], stream=True))
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"]) == (100, 30)
    assert r["cost_usd"] == pytest.approx((100 * 2.5 + 30 * 10) / 1e6)


def test_stream_usage_option_asks_openai_for_the_usage_chunk(store):
    fake = FakeOpenAI(stream=FakeStream([o_chunk()]))
    client = track(fake, store=store, stream_usage=True)
    client.chat.completions.create(model="gpt-4o", messages=[], stream=True,
                                   stream_options={"include_obfuscation": False})
    assert fake.rec.calls[0]["stream_options"] == {"include_obfuscation": False,
                                                   "include_usage": True}


def test_stream_usage_option_respects_an_explicit_false(store):
    fake = FakeOpenAI(stream=FakeStream([o_chunk()]))
    client = track(fake, store=store, stream_usage=True)
    client.chat.completions.create(model="gpt-4o", messages=[], stream=True,
                                   stream_options={"include_usage": False})
    assert fake.rec.calls[0]["stream_options"]["include_usage"] is False


def test_stream_options_untouched_by_default_and_for_non_streaming(store):
    fake = FakeOpenAI(stream=FakeStream([o_chunk()]))
    client = track(fake, store=store)
    client.chat.completions.create(model="gpt-4o", messages=[], stream=True)
    client.chat.completions.create(model="gpt-4o", messages=[])
    assert all("stream_options" not in c for c in fake.rec.calls)
    fake2 = FakeOpenAI()
    track(fake2, store=store, stream_usage=True).chat.completions.create(
        model="gpt-4o", messages=[])
    assert "stream_options" not in fake2.rec.calls[0]


def test_async_stream_is_tracked(store):
    stream = FakeAsyncStream([a_start(25), a_text(), a_delta(40), a_stop()])
    client = track(FakeAsyncAnthropic(stream=stream), store=store)

    async def consume():
        s = await client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
        return [e async for e in s]

    assert len(asyncio.run(consume())) == 4
    (r,) = rows(store)
    assert (r["input_tokens"], r["output_tokens"], r["streamed"]) == (25, 40, 1)


def test_async_stream_closed_early_logs_once(store):
    stream = FakeAsyncStream([a_start(25), a_text(), a_delta(40)])
    client = track(FakeAsyncAnthropic(stream=stream), store=store)

    async def consume():
        s = await client.messages.create(model="claude-sonnet-4-5", messages=[], stream=True)
        await s.__anext__()
        await s.close()
        await s.close()

    asyncio.run(consume())
    assert len(rows(store)) == 1 and stream.closed


def test_call_dataclass_defaults():
    c = Call("anthropic", "m", 1, 2, None, 3)
    assert c.tags == {} and c.error is None and c.streamed is False and c.cache_read_tokens == 0
