"""Offline demo: track a fake Anthropic client, then read per-feature and per-user spend.

    python examples/offline_demo.py                 # writes demo_calls.db in the current directory
    python examples/offline_demo.py --db my.db
    llm-cost --db demo_calls.db top --by feature --since 2020-01-01

No API key and no network. The "client" below is a stand-in that returns token counts drawn
from a seeded random generator, and the 3 features and 4 users are invented, so the dollar
figures describe this synthetic traffic only. What is real is the plumbing: wrapper ->
SQLite -> reports, priced from the shipped (unverified) price table.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from types import SimpleNamespace as NS

from llm_cost_tracker import Store, by_model, by_tag, matrix, tagged, total, track

SEED = 2026
N_CALLS = 300
FEATURES = {"support-bot": ("claude-haiku-4-5", 900, 250),
            "doc-summary": ("claude-sonnet-4-5", 6000, 700),
            "code-review": ("claude-sonnet-4-5", 3000, 1200)}
USERS = ["u_alice", "u_bruno", "u_chen", "u_dlamini"]


class FakeAnthropic:
    """Returns usage like the real SDK would; tokens come from the caller-supplied sizes."""

    def __init__(self, rng: random.Random):
        self._rng = rng
        self.messages = NS(create=self._create)

    def _create(self, *, model, max_tokens, messages, size=(1000, 300)):
        def jitter(mean: int) -> int:
            return max(1, int(self._rng.gauss(mean, mean * 0.25)))

        return NS(usage=NS(input_tokens=jitter(size[0]), output_tokens=jitter(size[1])))


def run(db: Path) -> Store:
    rng = random.Random(SEED)
    store = Store(db)
    client = track(FakeAnthropic(rng), tags={"env": "demo"}, store=store)
    for _ in range(N_CALLS):
        feature = rng.choices(list(FEATURES), weights=[6, 2, 3])[0]
        model, tin, tout = FEATURES[feature]
        user = rng.choice(USERS)
        # `size` is understood by the fake only; the tracked wrapper forwards kwargs untouched.
        with tagged(feature=feature, user_id=user):
            client.messages.create(model=model, max_tokens=512, messages=[], size=(tin, tout))
    return store


def money(x: float) -> str:
    return f"${x:,.4f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Path("demo_calls.db"))
    args = ap.parse_args()
    if args.db.exists():
        args.db.unlink()
    store = run(args.db)

    t = total(store)
    print(f"{t.calls} calls, {t.input_tokens:,} input / {t.output_tokens:,} output tokens, "
          f"{money(t.cost_usd)} total, {t.unpriced_calls} unpriced, {t.errors} errors\n")
    print("by model")
    for r in by_model(store):
        print(f"  {r.key:<20} {r.calls:>4} calls  {money(r.cost_usd):>10}")
    print("\nby feature")
    for r in by_tag(store, "feature"):
        print(f"  {r.key:<20} {r.calls:>4} calls  {money(r.cost_usd):>10}")
    print("\nby user")
    for r in by_tag(store, "user_id"):
        print(f"  {r.key:<20} {r.calls:>4} calls  {money(r.cost_usd):>10}")
    m = matrix(store, "feature", "user_id")
    users = sorted({c for (_r, c) in m.cells})
    print("\nfeature x user (USD)")
    print("  " + " " * 18 + "".join(f"{u:>12}" for u in users))
    for feat in sorted(m.row_totals(), key=lambda f: -m.row_totals()[f]):
        print(f"  {feat:<18}" + "".join(f"{m.cells.get((feat, u), 0.0):>12.4f}" for u in users))
    print(f"\ngroups reconcile to the total: "
          f"{abs(sum(r.cost_usd for r in by_tag(store, 'feature')) - t.cost_usd) < 1e-9}")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
