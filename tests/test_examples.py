"""The offline demo works, is deterministic, and the README quotes its real output."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from llm_cost_tracker import by_model, by_tag, total

ROOT = Path(__file__).resolve().parent.parent


def load_demo():
    spec = importlib.util.spec_from_file_location("offline_demo", ROOT / "examples/offline_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def demo():
    return load_demo()


def test_demo_is_deterministic(demo, tmp_path):
    a = demo.run(tmp_path / "a.db")
    b = demo.run(tmp_path / "b.db")
    assert total(a) == total(b)
    assert by_tag(a, "feature") == by_tag(b, "feature")
    a.close()
    b.close()


def test_demo_groups_reconcile_to_the_total(demo, tmp_path):
    s = demo.run(tmp_path / "d.db")
    t = total(s)
    assert t.calls == demo.N_CALLS and t.unpriced_calls == 0 and t.errors == 0
    for rows in (by_model(s), by_tag(s, "feature"), by_tag(s, "user_id")):
        assert sum(r.calls for r in rows) == t.calls
        assert math.fsum(r.cost_usd for r in rows) == pytest.approx(t.cost_usd)
    s.close()


def test_readme_block_is_the_demos_real_output(demo, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["offline_demo.py", "--db", str(tmp_path / "r.db")])
    assert demo.main() == 0
    out = capsys.readouterr().out.rstrip()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert out in readme, "README results block has drifted from `python examples/offline_demo.py`"


def test_readme_overhead_table_exists_and_is_labelled_as_measured_here():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "benchmarks/overhead.py" in readme and "tracked, file SQLite (WAL)" in readme


def test_overhead_benchmark_runs_and_tracking_costs_more_than_nothing(monkeypatch):
    spec = importlib.util.spec_from_file_location("overhead", ROOT / "benchmarks/overhead.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "N", 100)
    monkeypatch.setattr(mod, "WARMUP", 10)
    res = mod.run()
    assert set(res) == {"untracked", "tracked, in-memory SQLite", "tracked, file SQLite (WAL)"}
    assert res["tracked, in-memory SQLite"][0] > res["untracked"][0]
