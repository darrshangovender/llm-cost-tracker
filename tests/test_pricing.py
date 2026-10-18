"""Price tables: arithmetic, versioning and validation."""

from __future__ import annotations

import json
from datetime import date

import pytest

from llm_cost_tracker import (
    ACTIVE,
    BUILTIN,
    PRICES,
    Price,
    PriceTable,
    estimate_cost,
    load_price_table,
    price_for,
    reset_table,
    set_price,
    use_table,
)
from llm_cost_tracker.pricing import active_version, cost_with, table_from_dict


def table(version="2026.10", **prices):
    return PriceTable(version, date(2026, 10, 1), "test", {
        m: Price(*v) if isinstance(v, tuple) else v for m, v in prices.items()
    })


# ---- arithmetic ---------------------------------------------------------------------------

def test_cost_is_per_million_tokens():
    assert estimate_cost("gpt-4o", 1_000_000, 0) == pytest.approx(2.50)
    assert estimate_cost("gpt-4o", 0, 1_000_000) == pytest.approx(10.00)
    assert estimate_cost("gpt-4o", 400_000, 100_000) == pytest.approx(1.0 + 1.0)


def test_zero_tokens_cost_zero_for_a_known_model():
    assert estimate_cost("gpt-4o", 0, 0) == 0.0


def test_unknown_model_is_none_never_zero():
    assert estimate_cost("nope", 1000, 1000) is None
    assert price_for("nope") is None


def test_negative_token_counts_are_rejected():
    for args in [(-1, 0), (0, -1)]:
        with pytest.raises(ValueError):
            estimate_cost("gpt-4o", *args)
    with pytest.raises(ValueError):
        estimate_cost("claude-sonnet-4-5", 1, 1, cache_read_tokens=-5)


def test_embedding_models_have_zero_output_price():
    assert estimate_cost("text-embedding-3-small", 1_000_000, 0) == pytest.approx(0.02)
    assert estimate_cost("text-embedding-3-small", 1_000_000, 999) == pytest.approx(0.02)


def test_anthropic_cache_writes_are_1_25x_input_and_reads_are_a_published_fraction():
    """Per the pricing page: reads are 0.1x input, except 0.05x (Opus 5.5, Sonnet 5.5) and 0.025x
    (Fable 5.1). Five-minute writes are 1.25x input on every listed model."""
    allowed = {0.1, 0.05, 0.025}
    for model, p in BUILTIN.prices.items():
        if model.startswith("claude-"):
            assert p.cache_write == pytest.approx(p.input * 1.25), model
            assert round(p.cache_read / p.input, 6) in allowed, model
        elif model.startswith("gpt-") or model == "o1":
            assert p.cache_read == pytest.approx(p.input / 2), model     # OpenAI: half price
            assert p.cache_write is None
        else:
            assert p.cache_read is None


def test_cache_tokens_need_a_cache_rate_else_cost_is_unknown():
    prices = {"m": Price(1.0, 1.0)}
    assert cost_with(prices, "m", 10, 10) == pytest.approx(20 / 1e6)
    assert cost_with(prices, "m", 10, 10, cache_read_tokens=1) is None
    assert cost_with(prices, "m", 10, 10, cache_write_tokens=1) is None
    prices = {"m": Price(1.0, 1.0, cache_read=0.1)}
    assert cost_with(prices, "m", 0, 0, cache_read_tokens=10**6) == pytest.approx(0.1)
    assert cost_with(prices, "m", 0, 0, cache_write_tokens=1) is None


def test_every_builtin_price_is_sane():
    for model, p in BUILTIN.prices.items():
        assert p.input >= 0 and p.output >= 0, model
        if p.input > 0:
            assert p.output >= p.input or model.startswith("text-embedding"), model


# ---- versioning -------------------------------------------------------------------------------

def test_active_table_starts_as_the_builtin_snapshot():
    assert active_version() == BUILTIN.version == "2026.10-builtin"
    assert PRICES is ACTIVE.prices
    assert dict(PRICES) == dict(BUILTIN.prices)


def test_set_price_overrides_and_flags_the_version_once():
    set_price("gpt-4o", input=99.0, output=1.0)
    assert price_for("gpt-4o") == Price(99.0, 1.0)
    assert active_version() == "2026.10-builtin+local"
    set_price("other", input=1, output=1)
    assert active_version() == "2026.10-builtin+local"       # not +local+local


def test_set_price_does_not_corrupt_the_shipped_snapshot():
    set_price("gpt-4o", input=99.0, output=1.0)
    assert BUILTIN.prices["gpt-4o"].input == 2.50


def test_reset_table_discards_local_overrides():
    set_price("gpt-4o", input=99.0, output=1.0)
    set_price("brand-new", input=1.0, output=1.0)
    reset_table()
    assert price_for("brand-new") is None and price_for("gpt-4o").input == 2.50
    assert active_version() == "2026.10-builtin"


def test_use_table_swaps_prices_version_and_keeps_the_prices_alias_live():
    use_table(table("2026.10", **{"gpt-4o": (5.0, 20.0)}))
    assert active_version() == "2026.10"
    assert estimate_cost("gpt-4o", 1_000_000, 0) == pytest.approx(5.0)
    assert price_for("claude-sonnet-4-5") is None, "models absent from the new table are unpriced"
    assert PRICES is ACTIVE.prices and "gpt-4o" in PRICES


def test_use_table_copies_so_later_set_price_does_not_mutate_the_loaded_table():
    t = table("2026.10", **{"gpt-4o": (5.0, 20.0)})
    use_table(t)
    set_price("gpt-4o", input=1.0, output=1.0)
    assert t.prices["gpt-4o"].input == 5.0


# ---- loading and validation -------------------------------------------------------------------

def good_dict():
    return {"version": "v1", "effective": "2026-10-01", "source": "me",
            "prices": {"m": {"input": 1.0, "output": 2.0, "cache_read": 0.1}}}


def test_roundtrip_through_json(tmp_path):
    t = table("rt", m=(1.0, 2.0, 0.1, None))
    path = tmp_path / "p.json"
    path.write_text(json.dumps(t.to_dict()), encoding="utf-8")
    back = load_price_table(path)
    assert back.version == "rt" and back.effective == date(2026, 10, 1)
    assert back.prices == t.prices


def test_loaded_table_accepts_optional_cache_fields():
    t = table_from_dict(good_dict())
    assert t.prices["m"] == Price(1.0, 2.0, cache_read=0.1)


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.pop("version"), "missing 'version'"),
    (lambda d: d.pop("prices"), "missing 'prices'"),
    (lambda d: d.update(version=""), "non-empty"),
    (lambda d: d.update(version=3), "non-empty"),
    (lambda d: d.update(prices={}), "no prices"),
    (lambda d: d["prices"].update(m={"input": 1.0}), "needs 'input' and 'output'"),
    (lambda d: d["prices"].update(m={"input": 1, "output": 1, "cash": 3}), "unknown keys"),
    (lambda d: d["prices"].update(m={"input": -1, "output": 1}), "non-negative"),
    (lambda d: d["prices"].update(m={"input": "1", "output": 1}), "non-negative"),
    (lambda d: d["prices"].update(m={"input": float("nan"), "output": 1}), "non-negative"),
    (lambda d: d.update(effective="not-a-date"), "Invalid isoformat"),
])
def test_invalid_tables_are_rejected(mutate, msg):
    d = good_dict()
    mutate(d)
    with pytest.raises(ValueError, match=msg):
        table_from_dict(d)


def test_load_missing_file_raises_oserror(tmp_path):
    with pytest.raises(OSError):
        load_price_table(tmp_path / "nope.json")


def test_a_failed_load_leaves_the_active_table_alone():
    before = (active_version(), dict(PRICES))
    with pytest.raises(ValueError):
        table_from_dict({"version": "x"})
    assert (active_version(), dict(PRICES)) == before
