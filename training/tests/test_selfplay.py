"""Driver for the search algorithms (AlphaZero / MuZero self-play)."""

from __future__ import annotations

import json
import os

from training import selfplay
from training.algorithms import common


def _run(tmp_path, algorithm="alphazero", extra=()):
    out = tmp_path / algorithm
    selfplay.main([
        "--algorithm", algorithm, "--seed", "100", "--steps-per-role", "40", "--sims", "4",
        "--games-per-iter", "1", "--train-steps-per-iter", "3", "--checkpoint-steps", "20",
        "--max-plies", "30", "--hidden", "32", "--batch-size", "16", "--probe-games", "2",
        "--out", str(out), *extra,
    ])
    return out


def test_selfplay_writes_dense_checkpoints_and_events(tmp_path):
    out = _run(tmp_path)
    ckpts = sorted(os.listdir(out / "checkpoints"))
    assert len(ckpts) >= 2 and all(c.startswith("net_step") for c in ckpts)
    m = json.load(open(out / "manifest.json"))
    assert m["algorithm"] == "alphazero" and m["kind"] == "selfplay"
    events = [json.loads(line) for line in open(out / "events.jsonl")]
    assert {"iteration", "checkpoint", "probe"} <= {e["type"] for e in events}
    it = [e for e in events if e["type"] == "iteration"][-1]
    assert it["steps"]["goat"] >= 40 and it["steps"]["tiger"] >= 40 and it["loss"] is not None
    ck = common.load_checkpoint(str(out / "checkpoints" / ckpts[-1]))
    assert ck.meta["algorithm"] == "alphazero"
    assert (out / "done.json").exists()


def test_selfplay_is_deterministic(tmp_path):
    def stream(run):
        return [(e["steps"]["goat"], e["loss"]) for e in map(json.loads, open(run / "events.jsonl")) if e["type"] == "iteration"]

    a, b = _run(tmp_path / "a"), _run(tmp_path / "b")
    assert stream(a) == stream(b) and len(stream(a)) > 0
