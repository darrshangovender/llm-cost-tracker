"""What does tracking add to a call? Micro-benchmark against a fake client.

    python benchmarks/overhead.py

The fake client's `create()` returns instantly, so the numbers below are the tracking
overhead ALONE: tag merge, usage read, price lookup, JSON encode and one SQLite INSERT +
COMMIT. A real network call takes orders of magnitude longer, so this is the part you can
add. Numbers depend on the disk and machine (the file store commits to disk on every call),
so the platform is printed; do not compare them across machines.
"""

from __future__ import annotations

import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS

from llm_cost_tracker import Store, track

N = 2000
WARMUP = 200


class FakeAnthropic:
    def __init__(self) -> None:
        resp = NS(usage=NS(input_tokens=120, output_tokens=80))
        self.messages = NS(create=lambda **kw: resp)


def _time_us(client: FakeAnthropic) -> list[float]:
    for _ in range(WARMUP):
        client.messages.create(model="claude-sonnet-4-5", max_tokens=1, messages=[])
    out = []
    for _ in range(N):
        t0 = time.perf_counter()
        client.messages.create(model="claude-sonnet-4-5", max_tokens=1, messages=[])
        out.append((time.perf_counter() - t0) * 1e6)
    return out


def _summ(xs: list[float]) -> tuple[float, float]:
    xs = sorted(xs)
    return statistics.median(xs), xs[int(0.99 * (len(xs) - 1))]


def run() -> dict[str, tuple[float, float]]:
    results = {"untracked": _summ(_time_us(FakeAnthropic()))}
    with Store(":memory:") as mem:
        results["tracked, in-memory SQLite"] = _summ(
            _time_us(track(FakeAnthropic(), tags={"feature": "bench"}, store=mem)))
    with tempfile.TemporaryDirectory() as d, Store(Path(d) / "bench.db") as disk:
        results["tracked, file SQLite (WAL)"] = _summ(
            _time_us(track(FakeAnthropic(), tags={"feature": "bench"}, store=disk)))
    return results


def main() -> int:
    print(f"python {platform.python_version()} on {platform.platform()}; "
          f"{N} calls after {WARMUP} warm-up; microseconds, median / p99\n")
    print("| configuration | median | p99 |")
    print("|---|---|---|")
    for name, (med, p99) in run().items():
        print(f"| {name} | {med:,.1f} | {p99:,.1f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
