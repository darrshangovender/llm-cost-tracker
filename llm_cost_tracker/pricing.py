"""Versioned per-million-token USD price tables.

A cost in the call log is only reproducible if you know WHICH prices produced it,
so every table has a `version`, an `effective` date and a `source` note, and every
logged call records the `price_version` it was costed with. When a provider changes
a price, load the new table (`load_price_table` + `use_table`) and re-cost history
with `llm-cost reprice` instead of silently mixing old and new rates.

The built-in table is a snapshot shipped with this package. It has NOT been
re-verified against the providers' price pages by this repo's tests (no test can,
offline): check it before relying on a dollar figure, or load your own table.
List prices only: no volume discounts, batch discounts or OpenAI cached-input
discounts are modelled.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Price:
    input: float                      # USD per 1M input (prompt) tokens
    output: float                     # USD per 1M output (completion) tokens
    cache_read: float | None = None   # USD per 1M cache-read input tokens, if the model has one
    cache_write: float | None = None  # USD per 1M cache-write input tokens, if the model has one

    def __post_init__(self) -> None:
        for name in ("input", "output", "cache_read", "cache_write"):
            v = getattr(self, name)
            if v is not None and (not isinstance(v, (int, float)) or v != v or v < 0):
                raise ValueError(f"price {name} must be a non-negative number, got {v!r}")


@dataclass
class PriceTable:
    version: str
    effective: date
    source: str
    prices: dict[str, Price] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "effective": self.effective.isoformat(),
            "source": self.source,
            "prices": {
                m: {k: v for k, v in vars(p).items() if v is not None}
                for m, p in sorted(self.prices.items())
            },
        }


def table_from_dict(d: dict[str, Any]) -> PriceTable:
    """Validate and build a table from the JSON shape written by `PriceTable.to_dict`."""
    for key in ("version", "effective", "source", "prices"):
        if key not in d:
            raise ValueError(f"price table is missing {key!r}")
    if not isinstance(d["version"], str) or not d["version"].strip():
        raise ValueError("price table version must be a non-empty string")
    if not isinstance(d["prices"], dict) or not d["prices"]:
        raise ValueError("price table has no prices")
    prices: dict[str, Price] = {}
    for model, entry in d["prices"].items():
        if not isinstance(entry, dict) or "input" not in entry or "output" not in entry:
            raise ValueError(f"price entry for {model!r} needs 'input' and 'output'")
        unknown = set(entry) - {"input", "output", "cache_read", "cache_write"}
        if unknown:
            raise ValueError(f"price entry for {model!r} has unknown keys {sorted(unknown)}")
        prices[model] = Price(**entry)
    return PriceTable(
        version=d["version"], effective=date.fromisoformat(d["effective"]),
        source=str(d["source"]), prices=prices,
    )


def load_price_table(path: str | Path) -> PriceTable:
    return table_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _claude(inp: float, out: float, cache_read: float) -> Price:
    """Anthropic 5-minute cache writes are 1.25x the base input price on every listed model."""
    return Price(inp, out, cache_read=cache_read, cache_write=round(inp * 1.25, 6))


BUILTIN = PriceTable(
    version="2026.10-builtin",
    effective=date(2026, 10, 14),
    source=(
        "Anthropic rows: platform.claude.com/docs/en/about-claude/pricing, read 2026-10-14. "
        "OpenAI rows: developers.openai.com/api/docs/pricing, read 2026-10-14 (standard tier). "
        "Prices change: re-check before relying on a dollar figure, or load your own table."
    ),
    prices={
        # Anthropic Claude (USD per 1M tokens: input, output, cache read; 5m write = 1.25x input)
        "claude-fable-5-1":  _claude(10.00, 50.00, 0.25),
        "claude-fable-5":    _claude(10.00, 50.00, 1.00),
        "claude-opus-5-5":   _claude(4.00, 20.00, 0.20),
        "claude-opus-5":     _claude(5.00, 25.00, 0.50),
        "claude-opus-4-8":   _claude(5.00, 25.00, 0.50),
        "claude-opus-4-7":   _claude(5.00, 25.00, 0.50),
        "claude-opus-4-6":   _claude(5.00, 25.00, 0.50),
        "claude-opus-4-5":   _claude(5.00, 25.00, 0.50),
        "claude-sonnet-5-5": _claude(2.00, 10.00, 0.10),
        "claude-sonnet-5":   _claude(2.00, 10.00, 0.20),
        "claude-sonnet-4-6": _claude(3.00, 15.00, 0.30),
        "claude-sonnet-4-5": _claude(3.00, 15.00, 0.30),
        "claude-haiku-4-5":  _claude(1.00, 5.00, 0.10),
        # OpenAI (cache_read = cached input)
        "gpt-4o":                 Price(2.50, 10.00, cache_read=1.25),
        "gpt-4o-mini":            Price(0.15, 0.60, cache_read=0.075),
        "o1":                     Price(15.00, 60.00, cache_read=7.50),
        "text-embedding-3-small": Price(0.02, 0.0),
        "text-embedding-3-large": Price(0.13, 0.0),
    },
)

#: The table in force. `PRICES` is this table's dict (same object; `use_table` refills it
#: in place) so code that imported it keeps seeing the active prices.
ACTIVE = PriceTable(BUILTIN.version, BUILTIN.effective, BUILTIN.source, dict(BUILTIN.prices))
PRICES: dict[str, Price] = ACTIVE.prices


def active_version() -> str:
    return ACTIVE.version


def use_table(table: PriceTable) -> None:
    """Make `table` the active one. Calls logged afterwards record its version."""
    ACTIVE.version, ACTIVE.effective, ACTIVE.source = table.version, table.effective, table.source
    ACTIVE.prices.clear()
    ACTIVE.prices.update(table.prices)


def reset_table() -> None:
    """Back to the shipped snapshot (discarding `set_price` overrides)."""
    use_table(BUILTIN)


_DATE_SUFFIX = re.compile(r"-(\d{8}|\d{4}-\d{2}-\d{2})$")


def resolve_model(prices: dict[str, Price], model: str) -> str | None:
    """The key in `prices` that applies to `model`.

    Providers return dated snapshot ids (`claude-haiku-4-5-20251001`, `gpt-4o-2024-08-06`);
    those are priced as the undated model. Anything else not in the table is unknown (None).
    """
    if model in prices:
        return model
    base = _DATE_SUFFIX.sub("", model)
    return base if base != model and base in prices else None


def price_for(model: str) -> Price | None:
    """Price for a model, or None if unknown.

    There is deliberately no default: pricing an unknown model at a guess gives a
    cost report that is wrong and confident. Register it with `set_price` or accept None.
    """
    key = resolve_model(ACTIVE.prices, model)
    return ACTIVE.prices[key] if key else None


def set_price(
    model: str, *, input: float, output: float,
    cache_read: float | None = None, cache_write: float | None = None,
) -> None:
    """Register or override one model's price (USD per 1M tokens).

    The active version gets a `+local` suffix (once) so rows costed with an override
    are distinguishable from rows costed with the pristine table.
    """
    ACTIVE.prices[model] = Price(input, output, cache_read, cache_write)
    if not ACTIVE.version.endswith("+local"):
        ACTIVE.version += "+local"


def cost_with(
    table_prices: dict[str, Price], model: str, input_tokens: int, output_tokens: int,
    *, cache_read_tokens: int = 0, cache_write_tokens: int = 0,
) -> float | None:
    """Cost of one call under a given price dict. None if the model, or a rate it needs, is missing.

    Cache tokens are billed at the model's cache rates. If a call used cache tokens and the
    model has no such rate the cost is None (unknown), not a guess.
    """
    for n in (input_tokens, output_tokens, cache_read_tokens, cache_write_tokens):
        if n < 0:
            raise ValueError("token counts must be >= 0")
    key = resolve_model(table_prices, model)
    if key is None:
        return None
    p = table_prices[key]
    cost = (input_tokens * p.input + output_tokens * p.output) / 1_000_000
    if cache_read_tokens:
        if p.cache_read is None:
            return None
        cost += cache_read_tokens * p.cache_read / 1_000_000
    if cache_write_tokens:
        if p.cache_write is None:
            return None
        cost += cache_write_tokens * p.cache_write / 1_000_000
    return cost


def estimate_cost(
    model: str, input_tokens: int, output_tokens: int,
    *, cache_read_tokens: int = 0, cache_write_tokens: int = 0,
) -> float | None:
    """USD cost of one call under the ACTIVE table. None if unpriced."""
    return cost_with(
        ACTIVE.prices, model, input_tokens, output_tokens,
        cache_read_tokens=cache_read_tokens, cache_write_tokens=cache_write_tokens,
    )
