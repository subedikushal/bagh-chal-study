"""``ops.collect_results`` copies the compact, machine-independent outputs of both arms into ``results/``."""

from __future__ import annotations

import json
import os

import pytest

from ops import collect_results


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _run(root, arm, algo, seed, status="ok"):
    d = os.path.join(root, arm, algo, f"seed{seed}")
    _write(os.path.join(d, "manifest.json"), json.dumps({
        "algorithm": algo, "seed": seed, "run_dir": f"/home/someone/bagh-chal/runs/{arm}/{algo}/seed{seed}", "pid": 4242,
        "cli": {"seed": seed, "out": f"/home/someone/bagh-chal/runs/{arm}/{algo}/seed{seed}"},
        "environment": {"python": "3.12", "torch": "2.13", "hostname": "lab-machine", "executable": "/home/someone/.venv/bin/python",
                        "git_commit": "abc123", "cpus": 52}}))
    _write(os.path.join(d, "done.json"), json.dumps({"status": status}))
    _write(os.path.join(d, "eval.jsonl"), json.dumps({"games": 10}) + "\n")
    _write(os.path.join(d, "events.jsonl"), (json.dumps({"type": "phase", "steps": 50000, "loss": 0.1}) + "\n") * 100)
    _write(os.path.join(d, "checkpoints", "goat_step1.pt"), "weights")


@pytest.fixture
def one_chain(monkeypatch):
    monkeypatch.setattr(collect_results, "COMPETITIVE", ("ppo",))
    monkeypatch.setattr(collect_results, "SEEDS", (100,))


def _arm_files(runs, arm):
    for name in collect_results.ARM_FILES[arm]:
        _write(os.path.join(runs, arm, name), "[]\n")


def test_only_compact_files_are_copied_and_manifests_lose_machine_details(tmp_path, one_chain):
    runs, out = str(tmp_path / "runs"), str(tmp_path / "results")
    _run(runs, "competitive", "ppo", 100)
    _arm_files(runs, "competitive")
    _write(os.path.join(runs, "anchors.jsonl"), "{}\n")
    _write(os.path.join(runs, "tablebase", "layers.json"), "{}")
    _write(os.path.join(runs, "tablebase", "movement.tb"), "huge")
    assert collect_results.collect(runs, out, ("competitive",)) == 1
    chain = os.path.join(out, "competitive", "ppo", "seed100")
    assert os.path.exists(os.path.join(chain, "eval.jsonl")) and os.path.exists(os.path.join(chain, "done.json"))
    assert os.path.exists(os.path.join(out, "competitive", "ratings.json"))
    assert os.path.exists(os.path.join(out, "tablebase", "layers.json")) and os.path.exists(os.path.join(out, "anchors.jsonl"))
    assert not os.path.exists(os.path.join(chain, "events.jsonl")) and not os.path.exists(os.path.join(chain, "checkpoints"))
    assert not os.path.exists(os.path.join(out, "tablebase", "movement.tb"))
    m = json.load(open(os.path.join(chain, "manifest.json")))
    assert m["run_dir"] == "competitive/ppo/seed100" and "pid" not in m
    assert m["cli"]["out"] == "runs/competitive/ppo/seed100"
    assert "hostname" not in m["environment"] and "executable" not in m["environment"]
    assert m["environment"]["git_commit"] == "abc123" and m["environment"]["cpus"] == 52


def test_an_unfinished_chain_is_an_error(tmp_path, one_chain):
    runs, out = str(tmp_path / "runs"), str(tmp_path / "results")
    _run(runs, "exact-guided", "ppo", 100, status="stopped")
    _arm_files(runs, "exact-guided")
    with pytest.raises(ValueError, match="unfinished chain"):
        collect_results.collect(runs, out, ("exact-guided",))


def test_candidate_runs_keep_their_ratings_and_lose_absolute_paths(tmp_path):
    from ops.candidate_intervals import CANDIDATES
    root = tmp_path / "repo"
    experiments, out = root / "runs" / "experiments", tmp_path / "candidates"
    for run in {c["run"] for c in CANDIDATES} | {c["baseline"] for c in CANDIDATES}:
        _write(str(experiments / run / "ratings.json"), "[]\n")
        _write(str(experiments / run / "experiment.json"),
               json.dumps({"options": [f"exact_fit={root}/runs/experiments/potential/fit1", "--hidden=512"]}))
    assert collect_results.collect_candidates(str(experiments), str(out)) == len(os.listdir(out))
    description = json.load(open(out / "exact-teach-wide" / "experiment.json"))
    assert description["options"] == ["exact_fit=runs/experiments/potential/fit1", "--hidden=512"]
    assert (out / "exact-teach-wide" / "ratings.json").read_text() == "[]\n"
