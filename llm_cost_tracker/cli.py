"""CLI: `llm-cost stats | top | report | export | reprice | prices`.

The database is `--db PATH`, else `$LLM_COST_DB`, else ./llm_calls.db. A database that
does not exist is an error, not an empty report: running from the wrong directory used
to create a fresh empty file and report $0.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from rich.console import Console
from rich.table import Table

from . import pricing, report
from .store import Store, default_db_path, iso


def parse_since(s: str) -> datetime:
    """Parse '24h', '7d', '2w', a date, or an ISO timestamp into an aware UTC datetime.

    Naive timestamps are taken as UTC. Offset-aware ones are CONVERTED to UTC, not
    relabelled (relabelling "…T00:00:00+02:00" shifts the window by the offset).
    """
    s = s.strip()
    m = re.fullmatch(r"(\d+)([hdw])(?:\s*ago)?", s)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        delta = {"h": timedelta(hours=n), "d": timedelta(days=n), "w": timedelta(weeks=n)}[unit]
        return datetime.now(UTC) - delta
    try:
        if "T" not in s:
            return datetime.fromisoformat(s + "T00:00:00+00:00")
        parsed = datetime.fromisoformat(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"cannot parse {s!r}: use e.g. 24h, 7d, 2w, 2026-08-14 or 2026-08-14T09:30:00+02:00"
        ) from e
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _store(args) -> Store:
    path = args.db or default_db_path()
    if path != ":memory:" and not Path(path).exists():
        raise SystemExit(f"llm-cost: no database at {path!r} (use --db or set LLM_COST_DB)")
    return Store(path)


def _money(v: float) -> str:
    return f"${v:,.4f}"


def _emit(rows: list[report.Row], args, title: str, key_header: str) -> None:
    if args.format == "json":
        json.dump([r.to_dict() for r in rows], sys.stdout, indent=2)
        print()
        return
    table = Table(title=title, show_lines=False)
    table.add_column(key_header, style="bold cyan")
    for c in ("Calls", "Errors", "Unpriced", "Tokens in", "Tokens out"):
        table.add_column(c, justify="right")
    table.add_column("Cost USD", justify="right", style="green")
    for r in rows:
        table.add_row(
            "(untagged)" if r.key is None else str(r.key), f"{r.calls:,}", f"{r.errors:,}",
            f"{r.unpriced_calls:,}", f"{r.input_tokens:,}", f"{r.output_tokens:,}",
            _money(r.cost_usd),
        )
    Console(width=140).print(table)
    unpriced = sum(r.unpriced_calls for r in rows)
    note = (
        f"  ({unpriced:,} calls have no known cost and are not in this total)" if unpriced else ""
    )
    Console(width=140).print(f"\n[bold]Total: {_money(sum(r.cost_usd for r in rows))}[/bold]{note}")


def cmd_stats(args) -> int:
    with _store(args) as store:
        rows = report.by_model(store, args.since, args.until)
    _emit(rows, args, f"LLM spend since {args.since_text}", "Model")
    return 0


def cmd_top(args) -> int:
    with _store(args) as store:
        rows = report.by_tag(store, args.by, args.since, args.until, args.limit)
    _emit(rows, args, f"Spend by {args.by} since {args.since_text}", args.by)
    return 0


def cmd_report(args) -> int:
    keys = [k.strip() for k in args.by.split(",") if k.strip()]
    if len(keys) not in (1, 2):
        raise SystemExit("llm-cost: --by takes one tag, or two separated by a comma")
    if len(keys) == 2 and args.limit is not None:
        raise SystemExit("llm-cost: --limit applies to a single tag, not to a matrix")
    with _store(args) as store:
        if len(keys) == 1:
            rows = report.by_tag(store, keys[0], args.since, args.until, args.limit)
            _emit(rows, args, f"Spend by {keys[0]} since {args.since_text}", keys[0])
            return 0
        m = report.matrix(store, keys[0], keys[1], args.since, args.until)
    if args.format == "json":
        out = [
            {keys[0]: r, keys[1]: c, "cost_usd": round(v, 6), "calls": m.calls[(r, c)]}
            for (r, c), v in sorted(m.cells.items(), key=lambda kv: (-kv[1], str(kv[0])))
        ]
        json.dump(out, sys.stdout, indent=2)
        print()
        return 0
    cols = sorted({c for (_r, c) in m.cells}, key=lambda c: (c is None, str(c)))
    table = Table(
        title=f"Cost USD: {keys[0]} (rows) by {keys[1]} (columns) since {args.since_text}"
    )
    table.add_column(keys[0], style="bold cyan")
    for c in cols:
        table.add_column("(untagged)" if c is None else str(c), justify="right")
    table.add_column("Total", justify="right", style="green")
    rtot = m.row_totals()
    for r in sorted(rtot, key=lambda r: (-rtot[r], r is None, str(r))):
        table.add_row(
            "(untagged)" if r is None else str(r),
            *[_money(m.cells.get((r, c), 0.0)) for c in cols], _money(rtot[r]),
        )
    ctot = m.col_totals()
    table.add_row("Total", *[_money(ctot[c]) for c in cols], _money(m.grand_total()))
    Console(width=160).print(table)
    return 0


def _csv_safe(v):
    """Spreadsheets run cells that start with = + - @ as formulas; tags, models and error text
    are attacker-influenced, so such text gets a leading apostrophe. Numbers pass through."""
    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + v
    return v


def cmd_export(args) -> int:
    since = args.since or datetime(1970, 1, 1, tzinfo=UTC)
    sql, params = "SELECT * FROM llm_calls WHERE ts >= ?", [iso(since)]
    if args.until is not None:
        sql += " AND ts < ?"
        params.append(iso(args.until))
    with _store(args) as store:
        rows = store.query(sql + " ORDER BY ts, id", params)
    if args.format == "csv":
        # lineterminator="\n": the csv default "\r\n" becomes "\r\r\n" when Windows text-mode
        # stdout translates it again, which shows as blank rows in Excel.
        w = csv.DictWriter(
            sys.stdout, fieldnames=list(rows[0].keys()) if rows else [], lineterminator="\n",
        )
        if rows:
            w.writeheader()
            w.writerows({k: _csv_safe(v) for k, v in r.items()} for r in rows)
    else:
        json.dump(rows, sys.stdout, indent=2)
        print()
    return 0


def cmd_reprice(args) -> int:
    try:
        table = pricing.load_price_table(args.table)
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f"llm-cost: cannot load price table {args.table}: {e}") from e
    with _store(args) as store:
        res = report.reprice(store, table, args.since, args.until, dry_run=args.dry_run,
                             allow_unpriced=args.allow_unpriced)
    verb = "would change" if args.dry_run else "changed"
    print(
        f"table {table.version} (effective {table.effective}): considered {res.rows_considered} "
        f"calls, {verb} {res.rows_changed}; total {_money(res.old_total_usd)} -> "
        f"{_money(res.new_total_usd)} (delta {res.delta_usd:+.4f} USD)"
    )
    if res.newly_unpriced:
        print(
            f"WARNING: {res.newly_unpriced} calls carrying {_money(res.newly_unpriced_old_usd)} "
            "have no price in this table; the delta above counts them as $0, not as savings"
        )
    return 0


def cmd_prices(args) -> int:
    if args.table:
        try:
            table = pricing.load_price_table(args.table)
        except (OSError, ValueError, KeyError) as e:
            raise SystemExit(f"llm-cost: cannot load price table {args.table}: {e}") from e
    else:
        table = pricing.ACTIVE
    print(f"version {table.version}  effective {table.effective}\nsource: {table.source}")
    for model, p in sorted(table.prices.items()):
        extra = ""
        if p.cache_read is not None:
            extra += f"  cache_read {p.cache_read:g}"
        if p.cache_write is not None:
            extra += f"  cache_write {p.cache_write:g}"
        print(f"  {model:<28} in {p.input:g}  out {p.output:g}{extra}   (USD per 1M tokens)")
    return 0


def _add_window(p: argparse.ArgumentParser, default_since: str | None) -> None:
    p.add_argument("--since", default=default_since, help="24h, 7d, 2w, a date or an ISO time")
    p.add_argument("--until", default=None, help="exclusive end of the window")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-cost")
    p.add_argument("--db", help="SQLite file (default: $LLM_COST_DB or ./llm_calls.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, help_: str, func, since: str | None = "7d", fmt: bool = True):
        sp = sub.add_parser(name, help=help_)
        _add_window(sp, since)
        if fmt:
            sp.add_argument("--format", choices=["table", "json"], default="table")
        sp.set_defaults(func=func)
        return sp

    add("stats", "Spend by model", cmd_stats, since="24h")
    t = add("top", "Spend by one tag (feature, user_id, ...)", cmd_top)
    t.add_argument("--by", required=True)
    t.add_argument("--limit", type=int, default=20)
    r = add("report", "Spend by one tag, or a matrix of two (--by feature,user_id)", cmd_report)
    r.add_argument("--by", required=True)
    r.add_argument("--limit", type=int, default=None)
    e = add("export", "Dump the raw call log", cmd_export, since=None, fmt=False)
    e.add_argument("--format", choices=["csv", "json"], default="csv")
    rp = add("reprice", "Re-cost history under a price table", cmd_reprice, since=None, fmt=False)
    rp.add_argument("--table", required=True, help="price table JSON")
    rp.add_argument("--dry-run", action="store_true")
    rp.add_argument("--allow-unpriced", action="store_true",
                    help="apply even if some calls lose their cost (model not in the table)")
    pr = sub.add_parser("prices", help="Show the active (or a given) price table")
    pr.add_argument("--table")
    pr.set_defaults(func=cmd_prices)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("since", "until"):
        text = getattr(args, name, None)
        if text is not None:
            try:
                setattr(args, name, parse_since(text))
            except argparse.ArgumentTypeError as e:
                raise SystemExit(f"llm-cost: --{name}: {e}") from e
        if name == "since":
            args.since_text = text or "the beginning"
    try:
        return args.func(args)
    except ValueError as e:        # e.g. an invalid tag key
        raise SystemExit(f"llm-cost: {e}") from e


if __name__ == "__main__":
    sys.exit(main())
