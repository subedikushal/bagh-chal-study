"""``ops.candidate_intervals`` on a tiny fake tree of experiment runs: the paired differences, the t-interval and the rule."""

import json
import math
from pathlib import Path

import pytest

from ops import candidate_intervals as ci

ROOT = Path(__file__).resolve().parents[2]


def write_run(runs: Path, run: str, algorithm: str, goat: list[float], tiger: list[float], extra: list[dict] = ()) -> None:
    rows = [{"run": f"{run}/{algorithm}/seed{seed}", "algorithm": algorithm, "seed": seed, "role": role, "mode": "greedy",
             "rating": rating}
            for role, ratings in (("goat", goat), ("tiger", tiger)) for seed, rating in zip(range(100, 104), ratings)]
    (runs / run).mkdir(parents=True)
    (runs / run / "ratings.json").write_text(json.dumps(rows + list(extra)))


CANDIDATES = [{"id": "x", "label": "A change", "algorithm": "ppo", "run": "trial", "baseline": "base"}]


def fake_tree(tmp_path: Path, goat_gain: list[float], tiger_gain: list[float]) -> Path:
    runs = tmp_path / "runs"
    base = [500.0, 520.0, 540.0, 560.0]
    # Seeds 104-107 and sampled-mode rows are noise that must be ignored.
    noise = [{"algorithm": "ppo", "seed": 104, "role": "goat", "mode": "greedy", "rating": 0.0},
             {"algorithm": "ppo", "seed": 100, "role": "goat", "mode": "sampled", "rating": 0.0},
             {"algorithm": "a2c", "seed": 100, "role": "goat", "mode": "greedy", "rating": 0.0}]
    write_run(runs, "base", "ppo", base, base, noise)
    write_run(runs, "trial", "ppo", [b + g for b, g in zip(base, goat_gain)], [b + g for b, g in zip(base, tiger_gain)], noise)
    return runs


def test_interval_is_the_paired_t_interval():
    out = ci.interval([10.0, 20.0, 30.0, 40.0])
    sd = math.sqrt(sum((d - 25) ** 2 for d in (10, 20, 30, 40)) / 3)
    assert out["mean"] == 25.0
    assert out["low"] == pytest.approx(25 - 3.18 * sd / 2)
    assert out["high"] == pytest.approx(25 + 3.18 * sd / 2)


def test_build_pairs_seeds_and_applies_the_rule(tmp_path):
    runs = fake_tree(tmp_path, goat_gain=[9.0, 10.0, 11.0, 10.0], tiger_gain=[-30.0, 50.0, -40.0, 60.0])
    data = ci.build(str(runs), CANDIDATES)
    [only] = data["candidates"]
    assert data["seeds"] == [100, 101, 102, 103] and data["t"] == 3.18 and data["rule"] == ci.RULE
    assert only["roles"]["goat"]["differences"] == [9.0, 10.0, 11.0, 10.0]
    assert only["roles"]["tiger"]["differences"] == [-30.0, 50.0, -40.0, 60.0]
    assert only["roles"]["goat"]["low"] > 0 and only["roles"]["tiger"]["low"] < 0 < only["roles"]["tiger"]["high"]
    assert only["included"] is True
    assert only["reason"] == "the goat's interval lies above zero and the tiger's spans zero"
    assert only["run"] == "trial" and only["baseline"] == "base"


def test_a_role_entirely_below_zero_excludes_the_candidate(tmp_path):
    runs = fake_tree(tmp_path, goat_gain=[-20.0, -21.0, -19.0, -20.0], tiger_gain=[40.0, 41.0, 39.0, 40.0])
    [only] = ci.build(str(runs), CANDIDATES)["candidates"]
    assert only["roles"]["tiger"]["low"] > 0
    assert only["included"] is False
    assert only["reason"] == "the goat's interval lies entirely below zero"


def test_no_role_above_zero_excludes_the_candidate(tmp_path):
    runs = fake_tree(tmp_path, goat_gain=[-30.0, 50.0, -40.0, 60.0], tiger_gain=[10.0, -10.0, 20.0, -20.0])
    [only] = ci.build(str(runs), CANDIDATES)["candidates"]
    assert only["included"] is False and only["reason"] == "no role above zero"


def test_a_missing_seed_is_an_error(tmp_path):
    runs = fake_tree(tmp_path, goat_gain=[1.0] * 4, tiger_gain=[1.0] * 4)
    rows = json.loads((runs / "trial/ratings.json").read_text())
    rows = [r for r in rows if not (r["role"] == "tiger" and r["seed"] == 103 and r["mode"] == "greedy" and r["algorithm"] == "ppo")]
    (runs / "trial/ratings.json").write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="no greedy rating"):
        ci.build(str(runs), CANDIDATES)


def test_main_writes_the_file(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ci, "CANDIDATES", CANDIDATES)
    runs = fake_tree(tmp_path, goat_gain=[9.0, 10.0, 11.0, 10.0], tiger_gain=[1.0, 2.0, 3.0, 2.0])
    out = tmp_path / "out" / "candidates.json"
    ci.main(["--runs", str(runs), "--out", str(out)])
    written = json.loads(out.read_text())
    assert [c["id"] for c in written["candidates"]] == ["x"] and written["candidates"][0]["included"] is True
    assert out.read_text() == ci.dumps(ci.build(str(runs)))
    assert "wrote" in capsys.readouterr().out


def test_the_tracked_file_names_the_candidates_of_the_design():
    stored = json.loads((ROOT / ci.OUT).read_text())
    assert [c["id"] for c in stored["candidates"]] == [c["id"] for c in ci.CANDIDATES]
    assert [(c["run"], c["baseline"]) for c in stored["candidates"]] == [(c["run"], c["baseline"]) for c in ci.CANDIDATES]
    assert stored["rule"] == ci.RULE and stored["t"] == ci.T_95 and stored["seeds"] == list(ci.SEEDS)
