"""Spend reports: by model, by tag (feature, user, ...), and tag-by-tag matrices.

Everything here is plain SQL over the `llm_calls` table, with every user-supplied
value (tag key, time bounds, limit) passed as a bound parameter. Tag KEYS are also
validated against `TAG_KEY`: they become a JSON path, and a path with quotes or dots
would address something other than the key the caller named.

Accounting rules, applied everywhere so the numbers reconcile:
  * `cost_usd` sums only calls with a known cost. Calls whose cost is unknown (model not
    in the price table, or a stream without usage) are counted in `unpriced_calls`,
    never silently treated as $0.
  * Failed calls (`error` set) are counted in `errors` and carry no cost.
  * A call without the requested tag is reported under the key `None` ("untagged"), so
    the groups always add up to the total.
  * Time windows are [since, until): inclusive start, exclusive end.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime

from .pricing import PriceTable, cost_with
from .store import Store, iso

TAG_KEY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True)
class Row:
    key: str | None            # None = calls without this tag
    calls: int
    errors: int
    unpriced_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float            # sum over calls with a known cost

    def to_dict(self) -> dict:
        return {
            "key": self.key, "calls": self.calls, "errors": self.errors,
            "unpriced_calls": self.unpriced_calls, "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 6),
        }


_AGG = (
    "COUNT(*) AS calls, "
    "SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) AS errors, "
    "SUM(CASE WHEN error IS NULL AND cost_usd IS NULL THEN 1 ELSE 0 END) AS unpriced_calls, "
    "COALESCE(SUM(input_tokens), 0) AS input_tokens, "
    "COALESCE(SUM(output_tokens), 0) AS output_tokens, "
    "COALESCE(SUM(cost_usd), 0.0) AS cost_usd"
)


def check_tag_key(key: str) -> str:
    if not isinstance(key, str) or not TAG_KEY.match(key):
        raise ValueError(
            f"invalid tag key {key!r}: use 1-64 letters, digits, '_' or '-'"
        )
    return key


def _window(since: datetime | None, until: datetime | None) -> tuple[str, list]:
    clauses, params = [], []
    if since is not None:
        clauses.append("ts >= ?")
        params.append(iso(since))
    if until is not None:
        clauses.append("ts < ?")
        params.append(iso(until))
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def _row(key: str | None, r: dict) -> Row:
    return Row(
        key=key, calls=r["calls"], errors=r["errors"] or 0, unpriced_calls=r["unpriced_calls"] or 0,
        input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
        cost_usd=r["cost_usd"],
    )


def _key_str(v: object) -> str | None:
    if v is None:
        return None
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def total(store: Store, since: datetime | None = None, until: datetime | None = None) -> Row:
    where, params = _window(since, until)
    return _row("total", store.query(f"SELECT {_AGG} FROM llm_calls{where}", params)[0])


def by_model(
    store: Store, since: datetime | None = None, until: datetime | None = None,
) -> list[Row]:
    where, params = _window(since, until)
    rows = store.query(
        f"SELECT model AS k, {_AGG} FROM llm_calls{where} GROUP BY model", params,
    )
    return _sorted([_row(r["k"], r) for r in rows])


def by_tag(
    store: Store, key: str, since: datetime | None = None, until: datetime | None = None,
    limit: int | None = None,
) -> list[Row]:
    """Spend grouped by one tag. Calls without the tag are the `None` group.

    `limit` keeps the top-N groups by cost; the others are folded into one group keyed
    `"(other)"` so the result still adds up to the total.
    """
    check_tag_key(key)
    if limit is not None and limit < 1:
        raise ValueError("limit must be >= 1")
    where, params = _window(since, until)
    rows = store.query(
        f"SELECT json_extract(tags_json, ?) AS k, {_AGG} FROM llm_calls{where} GROUP BY k",
        [f"$.{key}", *params],
    )
    grouped = _sorted(_merge_equal_keys([_row(_key_str(r["k"]), r) for r in rows]))
    if limit is None or len(grouped) <= limit:
        return grouped
    head, tail = grouped[:limit], grouped[limit:]
    other = Row(
        key="(other)", calls=sum(r.calls for r in tail), errors=sum(r.errors for r in tail),
        unpriced_calls=sum(r.unpriced_calls for r in tail),
        input_tokens=sum(r.input_tokens for r in tail),
        output_tokens=sum(r.output_tokens for r in tail),
        cost_usd=math.fsum(r.cost_usd for r in tail),
    )
    return [*head, other]


@dataclass(frozen=True)
class Matrix:
    row_key: str
    col_key: str
    cells: dict[tuple[str | None, str | None], float]    # (row value, col value) -> cost USD
    calls: dict[tuple[str | None, str | None], int]

    def row_totals(self) -> dict[str | None, float]:
        out: dict[str | None, float] = {}
        for (r, _c), v in self.cells.items():
            out[r] = out.get(r, 0.0) + v
        return out

    def col_totals(self) -> dict[str | None, float]:
        out: dict[str | None, float] = {}
        for (_r, c), v in self.cells.items():
            out[c] = out.get(c, 0.0) + v
        return out

    def grand_total(self) -> float:
        return math.fsum(self.cells.values())


def matrix(
    store: Store, row_key: str, col_key: str, since: datetime | None = None,
    until: datetime | None = None,
) -> Matrix:
    """Cost of every (row_key, col_key) combination, e.g. feature by user_id."""
    check_tag_key(row_key)
    check_tag_key(col_key)
    where, params = _window(since, until)
    rows = store.query(
        "SELECT json_extract(tags_json, ?) AS r, json_extract(tags_json, ?) AS c, "
        f"COUNT(*) AS calls, COALESCE(SUM(cost_usd), 0.0) AS cost_usd FROM llm_calls{where} "
        "GROUP BY r, c",
        [f"$.{row_key}", f"$.{col_key}", *params],
    )
    # Tag values of different JSON types can print the same ("1", 1, 1.0, true -> "1"): they
    # arrive as separate SQL groups and must be ADDED, not overwritten, or cost vanishes.
    cells: dict[tuple[str | None, str | None], float] = {}
    calls: dict[tuple[str | None, str | None], int] = {}
    for x in rows:
        k = (_key_str(x["r"]), _key_str(x["c"]))
        cells[k] = cells.get(k, 0.0) + x["cost_usd"]
        calls[k] = calls.get(k, 0) + x["calls"]
    return Matrix(row_key, col_key, cells, calls)


def _merge_equal_keys(rows: list[Row]) -> list[Row]:
    """Rows whose keys print identically (1, "1", 1.0) are one group."""
    merged: dict[str | None, Row] = {}
    for r in rows:
        m = merged.get(r.key)
        merged[r.key] = r if m is None else Row(
            key=r.key, calls=m.calls + r.calls, errors=m.errors + r.errors,
            unpriced_calls=m.unpriced_calls + r.unpriced_calls,
            input_tokens=m.input_tokens + r.input_tokens,
            output_tokens=m.output_tokens + r.output_tokens,
            cost_usd=math.fsum([m.cost_usd, r.cost_usd]),
        )
    return list(merged.values())


def _sorted(rows: list[Row]) -> list[Row]:
    """Highest cost first; ties and the None group in a stable, readable order."""
    return sorted(rows, key=lambda r: (-r.cost_usd, r.key is None, r.key or ""))


# ---- re-costing history under a different price table ---------------------------------------

@dataclass(frozen=True)
class RepriceResult:
    rows_considered: int
    rows_changed: int
    old_total_usd: float
    new_total_usd: float
    applied: bool
    newly_unpriced: int = 0           # rows that HAD a cost and now have none
    newly_unpriced_old_usd: float = 0.0   # the cost those rows used to carry

    @property
    def delta_usd(self) -> float:
        return self.new_total_usd - self.old_total_usd


def reprice(
    store: Store, table: PriceTable, since: datetime | None = None,
    until: datetime | None = None, *, dry_run: bool = False, allow_unpriced: bool = False,
) -> RepriceResult:
    """Re-cost historical calls with `table` and stamp them with its version.

    Only successful calls that reported usage are re-costed (failed calls and streams
    without usage have no tokens to price). The previous cost is kept in `cost_usd_prev`.
    A row whose model is missing from `table` would become unpriced (NULL): that refuses to
    apply (ValueError) unless `allow_unpriced=True`, and a dry run reports the count and the
    cost that would be lost. All updates commit together.
    """
    where, params = _window(since, until)
    clause = " AND " if where else " WHERE "
    rows = store.query(
        "SELECT id, model, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, "
        f"cost_usd, price_version FROM llm_calls{where}{clause}error IS NULL "
        "AND (input_tokens + output_tokens + cache_read_tokens + cache_write_tokens) > 0 "
        "ORDER BY id",
        params,
    )
    updates, old, new, changed = [], [], [], 0
    lost, lost_usd = 0, []
    for r in rows:
        cost = cost_with(
            table.prices, r["model"], r["input_tokens"], r["output_tokens"],
            cache_read_tokens=r["cache_read_tokens"], cache_write_tokens=r["cache_write_tokens"],
        )
        old.append(r["cost_usd"] or 0.0)
        new.append(cost or 0.0)
        if cost is None and r["cost_usd"] is not None:
            lost += 1
            lost_usd.append(r["cost_usd"])
        if cost != r["cost_usd"] or r["price_version"] != table.version:
            changed += 1
        updates.append((cost, table.version, r["id"]))
    if lost and not dry_run and not allow_unpriced:
        raise ValueError(
            f"{lost} calls (${math.fsum(lost_usd):,.4f} of recorded cost) would become unpriced "
            f"because their model is missing from table {table.version!r}; add the models to the "
            "table, or pass allow_unpriced=True / --allow-unpriced to accept that"
        )
    if not dry_run and updates:
        store.executemany(
            "UPDATE llm_calls SET "
            "cost_usd_prev = CASE WHEN cost_usd IS ? THEN cost_usd_prev ELSE cost_usd END, "
            "cost_usd = ?, price_version = ? WHERE id = ?",
            [(cost, cost, version, row_id) for cost, version, row_id in updates],
        )
    return RepriceResult(
        rows_considered=len(rows), rows_changed=changed, old_total_usd=math.fsum(old),
        new_total_usd=math.fsum(new), applied=not dry_run, newly_unpriced=lost,
        newly_unpriced_old_usd=math.fsum(lost_usd),
    )
