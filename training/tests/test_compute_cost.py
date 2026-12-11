"""The compute-cost table: the per-role split of a chain's cost, medians, incomplete arms and the ONNX counts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from training import export
from training.algorithms.common import ACT_COUNT, OBS_DIM, PolicyNet
from training.analysis import compute_cost as cc

HIDDEN = 8
SEEDS = (100, 101, 102, 103)


def _write_chain(runs: Path, arm: str, algorithm: str, seed: int, *, cpu_s: float, wall_s: float, steps: dict, phases=None,
                 rss_kib: int = 2048, sims: int = 40, teaching=None, done: bool = True) -> None:
    run = runs / arm / algorithm / f"seed{seed}"
    run.mkdir(parents=True)
    cli = {"hidden": HIDDEN, **({"sims": sims} if algorithm in cc.SEARCH else {})}
    (run / "manifest.json").write_text(json.dumps({"algorithm": algorithm, "seed": seed, "arm": arm, "cli": cli}))
    events = [{"type": "phase", "role": role, "elapsed_s": t} for role, t in (phases or [])]
    (run / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    if done:
        (run / "done.json").write_text(json.dumps({"status": "ok", "steps": steps, "cpu_time_s": cpu_s, "training_wall_time_s": wall_s,
                                                   "max_rss_kib": rss_kib, "teaching": teaching, "rl_updates": 7}))


def _ratings(arm: str, algorithm: str, goat: dict, tiger: dict) -> list[dict]:
    rows = []
    for role, by_seed in (("goat", goat), ("tiger", tiger)):
        for seed, rating in by_seed.items():
            rows.append({"arm": arm, "algorithm": algorithm, "seed": seed, "role": role, "step": 100, "mode": "greedy",
                         "rating": rating, "ci_lo": rating - 5, "ci_hi": rating + 5, "run": f"{arm}/{algorithm}/seed{seed}"})
    return rows


def _tiny_onnx(path: Path) -> Path:
    export.export_onnx(PolicyNet(hidden=HIDDEN), str(path))
    return path


def test_model_free_cost_is_split_by_the_time_of_each_roles_phases(tmp_path):
    # goat phases end at 100 s and 300 s, tiger phases at 250 s and 400 s: goat covers 100 + 50 s, tiger 150 + 100 s of 400
    phases = [("goat", 100.0), ("tiger", 250.0), ("goat", 300.0), ("tiger", 400.0)]
    assert cc.phase_role_times([{"type": "phase", "role": r, "elapsed_s": t} for r, t in phases] +
                               [{"type": "step", "role": "goat", "elapsed_s": 9999}]) == {"goat": 150.0, "tiger": 250.0}
    _write_chain(tmp_path, "competitive", "ppo", 100, cpu_s=7200, wall_s=3600, steps={"goat": 2000, "tiger": 2000}, phases=phases)
    cost = cc.chain_cost(tmp_path / "competitive/ppo/seed100", "ppo")
    assert cost["split_basis"] == "phase-time"
    assert cost["cpu_hours"] == pytest.approx({"goat": 0.75, "tiger": 1.25, "total": 2.0})
    assert cost["wall_hours"] == pytest.approx({"goat": 0.375, "tiger": 0.625, "total": 1.0})
    assert cost["peak_rss_mib"] == 2.0                                       # per chain, in MiB
    assert cost["decisions"] == {"goat": 2000, "tiger": 2000}


def test_search_cost_is_split_by_each_roles_searched_decisions(tmp_path):
    _write_chain(tmp_path, "competitive", "alphazero", 100, cpu_s=3600 * 10, wall_s=3600 * 12, steps={"goat": 300, "tiger": 100})
    cost = cc.chain_cost(tmp_path / "competitive/alphazero/seed100", "alphazero")
    assert cost["split_basis"] == "searched-decisions"
    assert cost["cpu_hours"] == pytest.approx({"goat": 7.5, "tiger": 2.5, "total": 10.0})
    assert cost["wall_hours"] == pytest.approx({"goat": 9.0, "tiger": 3.0, "total": 12.0})
    assert cost["share"] == pytest.approx({"goat": 0.75, "tiger": 0.25})


def test_a_chain_that_is_not_finished_or_lacks_a_role_is_refused(tmp_path):
    _write_chain(tmp_path, "competitive", "ppo", 100, cpu_s=1, wall_s=1, steps={"goat": 1, "tiger": 1}, phases=[("goat", 1.0)], done=False)
    with pytest.raises(ValueError, match="unfinished"):
        cc.chain_cost(tmp_path / "competitive/ppo/seed100", "ppo")
    _write_chain(tmp_path, "competitive", "ppo", 101, cpu_s=1, wall_s=1, steps={"goat": 1, "tiger": 1}, phases=[("goat", 1.0)])
    with pytest.raises(ValueError, match="both roles"):
        cc.chain_cost(tmp_path / "competitive/ppo/seed101", "ppo")


def _fake_arm(tmp_path: Path, arm: str = "competitive", skip: tuple = ()) -> list[dict]:
    """Four seeds of PPO and of AlphaZero. PPO seed s costs (s-99) hours of CPU; the ratings rise with the seed."""
    rows = []
    for seed in SEEDS:
        if (arm, "ppo", seed) not in skip:
            _write_chain(tmp_path, arm, "ppo", seed, cpu_s=(seed - 99) * 3600, wall_s=(seed - 99) * 3600,
                         steps={"goat": 2000, "tiger": 2000}, phases=[("goat", 10.0), ("tiger", 30.0)], rss_kib=1024 * (seed - 99))
        _write_chain(tmp_path, arm, "alphazero", seed, cpu_s=(seed - 99) * 7200, wall_s=(seed - 99) * 7200,
                     steps={"goat": 100 * (seed - 99), "tiger": 100 * (seed - 99)})
    for algorithm in ("ppo", "alphazero"):
        rows += _ratings(arm, algorithm, {s: 10.0 * (s - 99) for s in SEEDS}, {s: 100.0 + s for s in SEEDS})
    return rows


@pytest.fixture
def tiny_networks(tmp_path, monkeypatch):
    """Play-time networks are a tiny exported policy instead of the checkpoints of the fake chains."""
    path = _tiny_onnx(tmp_path / "tiny.onnx")
    monkeypatch.setattr(cc, "published_networks", lambda *a, **k: ({"goat": path, "tiger": path}, "tiny test network"))
    monkeypatch.setattr(cc, "trained_small_weights", lambda *a, **k: {"denormal": 2, "below_limit": 5})


def test_medians_over_seeds_and_the_search_work_counts(tmp_path, tiny_networks):
    runs = tmp_path / "runs"
    rows = _fake_arm(runs)
    (runs / "competitive" / "ratings.json").write_text(json.dumps(rows))
    doc = cc.build(["competitive"], runs, tmp_path / "results", tmp_path / "models", latency=False, seeds=SEEDS,
                   algorithms=("ppo", "alphazero"))
    arm = doc["arms"]["competitive"]
    assert arm["status"] == "complete" and arm["problems"] == []
    ppo, az = arm["algorithms"]["ppo"], arm["algorithms"]["alphazero"]
    # four seeds: the median is the mean of the middle two. PPO chains cost 1, 2, 3, 4 hours; goat's phases cover 10 of the 30 seconds.
    assert ppo["chain"]["median"]["cpu_hours"] == pytest.approx(2.5)
    assert ppo["roles"]["goat"]["training"]["median"]["cpu_hours"] == pytest.approx(2.5 * 10 / 30)
    assert ppo["roles"]["tiger"]["training"]["median"]["cpu_hours"] == pytest.approx(2.5 * 20 / 30)
    assert ppo["chain"]["median"]["peak_rss_mib"] == pytest.approx(2.5)
    assert ppo["roles"]["goat"]["strength"]["median"] == pytest.approx(25.0)           # ratings 10, 20, 30, 40
    assert ppo["roles"]["tiger"]["strength"]["median"] == pytest.approx(201.5)
    assert ppo["roles"]["goat"]["strength"]["per_seed"]["102"]["rating"] == 30.0
    assert ppo["work_per_decision"]["network_evaluations"] == 1
    assert ppo["roles"]["goat"]["training"]["median"]["network_evaluations"] == 2000
    # AlphaZero: 40 evaluations per decision, decisions 100..400 per role, median 250; evaluations 40 x 250
    assert az["work_per_decision"]["network_evaluations"] == 40 and az["work_per_decision"]["simulations"] == 40
    assert az["roles"]["goat"]["training"]["median"]["decisions"] == 250
    assert az["roles"]["goat"]["training"]["median"]["network_evaluations"] == 40 * 250
    assert az["roles"]["tiger"]["training"]["median"]["network_evaluations_with_root"] == 41 * 250
    assert az["chain"]["split_basis"] == "searched-decisions"
    assert az["representative_seed"] in SEEDS
    play = az["roles"]["goat"]["play_time"]
    assert play["parameters"] == 54 * HIDDEN + HIDDEN + HIDDEN * HIDDEN + HIDDEN + HIDDEN * ACT_COUNT + ACT_COUNT
    assert play["with_training_search"]["multiply_adds_per_move"] == 40 * play["with_training_search"]["multiply_adds_per_forward_pass"]
    assert play["latency"] is None                                                       # --no-latency
    assert play["zeroed_at_export"] == {"denormal": 2, "below_limit": 5, "limit": 1e-30}
    assert play["denormal_weights"] == 0 and play["small_weights"] == 0                  # of the file measured


def test_an_incomplete_arm_is_reported_not_averaged(tmp_path, tiny_networks):
    runs = tmp_path / "runs"
    rows = _fake_arm(runs, skip=(("competitive", "ppo", 103),))                          # PPO seed 103 never ran
    (runs / "competitive" / "ratings.json").write_text(json.dumps(rows))
    doc = cc.build(["competitive"], runs, tmp_path / "results", tmp_path / "models", latency=False, seeds=SEEDS,
                   algorithms=("ppo", "alphazero"))
    arm = doc["arms"]["competitive"]
    assert arm["status"] == "incomplete"
    assert any("ppo: seed 103" in p for p in arm["problems"])
    ppo, az = arm["algorithms"]["ppo"], arm["algorithms"]["alphazero"]
    assert ppo["status"] == "incomplete" and ppo["chain"]["median"] is None and ppo["representative_seed"] is None
    assert all(r["training"]["median"] is None and r["strength"]["median"] is None for r in ppo["roles"].values())
    assert sorted(ppo["roles"]["goat"]["training"]["per_seed"]) == ["100", "101", "102"]  # what exists is shown, with no summary
    assert az["status"] == "complete" and az["chain"]["median"] is not None


def test_missing_ratings_make_the_arm_incomplete_and_the_cli_exits_2(tmp_path, capsys):
    runs = tmp_path / "runs"
    _fake_arm(runs)                                                                       # chains but no ratings.json
    out = tmp_path / "cost.json"
    code = cc.main(["--arms", "competitive", "--runs", str(runs), "--results", str(tmp_path / "results"),
                    "--models", str(tmp_path / "models"), "--out", str(out), "--no-latency"])
    assert code == 2
    assert "INCOMPLETE" in capsys.readouterr().err
    doc = json.loads(out.read_text())
    assert doc["schema"] == cc.SCHEMA and doc["arms"]["competitive"]["status"] == "incomplete"
    assert doc["latency_positions"]["sha256"] is None                                    # no real positions were hashed
    assert any("ratings.json" in p for p in doc["arms"]["competitive"]["problems"])


def test_a_search_arm_with_unequal_simulations_is_incomplete(tmp_path, tiny_networks):
    runs = tmp_path / "runs"
    rows = _fake_arm(runs)
    manifest = runs / "competitive/alphazero/seed101/manifest.json"
    data = json.loads(manifest.read_text())
    data["cli"]["sims"] = 20
    manifest.write_text(json.dumps(data))
    (runs / "competitive" / "ratings.json").write_text(json.dumps(rows))
    doc = cc.build(["competitive"], runs, tmp_path / "results", tmp_path / "models", latency=False, seeds=SEEDS,
                   algorithms=("alphazero",))
    assert doc["arms"]["competitive"]["status"] == "incomplete"
    assert any("simulations per decision differ" in p for p in doc["arms"]["competitive"]["problems"])


def test_exact_teacher_counters_are_carried_per_role(tmp_path, tiny_networks):
    runs = tmp_path / "runs"
    rows = []
    for seed in SEEDS:
        teaching = {role: {"oracle_cpu_seconds": 100.0 * (seed - 99), "candidate_states": 1000, "transition_queries": 5000,
                           "auxiliary_cpu_seconds": 1.0, "informative_states": 10, "auxiliary_examples": 2, "auxiliary_updates": 1,
                           "last_loss": 0.3} for role in cc.ROLES}
        _write_chain(runs, "exact-guided", "ppo", seed, cpu_s=3600, wall_s=3600, steps={"goat": 10, "tiger": 10},
                     phases=[("goat", 1.0), ("tiger", 2.0)], teaching=teaching)
    rows = _ratings("exact-guided", "ppo", {s: 1.0 * s for s in SEEDS}, {s: 2.0 * s for s in SEEDS})
    (runs / "exact-guided" / "ratings.json").write_text(json.dumps(rows))
    doc = cc.build(["exact-guided"], runs, tmp_path / "results", tmp_path / "models", latency=False, seeds=SEEDS, algorithms=("ppo",))
    goat = doc["arms"]["exact-guided"]["algorithms"]["ppo"]["roles"]["goat"]["training"]
    assert goat["per_seed"]["102"]["exact_teacher"]["oracle_cpu_seconds"] == 300.0
    assert "last_loss" not in goat["per_seed"]["102"]["exact_teacher"]
    assert goat["exact_teacher_median"]["oracle_cpu_seconds"] == pytest.approx(250.0)
    assert goat["exact_teacher_median"]["candidate_states"] == 1000
    assert "one_time_costs" in doc["arms"]["exact-guided"]


def test_onnx_parameters_and_multiply_adds_of_a_tiny_exported_model(tmp_path):
    counts = cc.count_onnx(_tiny_onnx(tmp_path / "tiny.onnx"))
    h = HIDDEN
    assert counts["parameters"] == (OBS_DIM * h + h) + (h * h + h) + (h * ACT_COUNT + ACT_COUNT)
    assert counts["multiply_adds"] == OBS_DIM * h + h * h + h * ACT_COUNT                 # weights only, batch of one
    assert counts["operators"] == {"Gemm": 3, "Relu": 2}
    assert counts["denormal_weights"] == 0 and counts["small_weights"] == 0


def test_training_search_forward_counts_follow_the_networks(tmp_path):
    h = HIDDEN
    az = cc.search_forward_counts("alphazero", h)["evaluation"]
    assert az["multiply_adds"] == OBS_DIM * h + 2 * h * h + h * ACT_COUNT + h * h + h              # trunk, policy head, value head
    mz = cc.search_forward_counts("muzero", h)
    predict = h * h + h + h * ACT_COUNT                                                            # value head and policy head
    assert mz["root"]["multiply_adds"] == OBS_DIM * h + h * h + predict
    assert mz["step"]["multiply_adds"] == (h + ACT_COUNT) * h + h * h + h + predict                # dynamics, reward head, prediction
    move = cc._search_move_cost("muzero", 40, mz)
    assert move["multiply_adds_per_move"] == mz["root"]["multiply_adds"] + 40 * mz["step"]["multiply_adds"]
    assert move["network_forward_passes"] == 41
    with pytest.raises(ValueError, match="no training search"):
        cc.search_forward_counts("ppo", h)


def test_an_operator_that_would_multiply_but_is_not_handled_is_refused(tmp_path):
    import onnx
    from onnx import TensorProto, helper

    node = helper.make_node("Conv", ["x", "w"], ["y"])
    graph = helper.make_graph([node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4, 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 3, 3])],
                              [helper.make_tensor("w", TensorProto.FLOAT, [1, 1, 2, 2], [1.0] * 4)])
    onnx.save(helper.make_model(graph), str(tmp_path / "conv.onnx"))
    with pytest.raises(ValueError, match="Conv"):
        cc.count_onnx(tmp_path / "conv.onnx")


def test_latency_positions_are_fixed_and_the_measurement_runs(tmp_path):
    a, b = cc.positions_for_latency(20), cc.positions_for_latency(20)
    assert all(np.array_equal(a[r], b[r]) for r in cc.ROLES)
    assert a["goat"].shape == (20, OBS_DIM) and a["tiger"].shape == (20, OBS_DIM)
    assert not np.array_equal(a["goat"], a["tiger"])
    path = _tiny_onnx(tmp_path / "tiny.onnx")
    for flush in (False, True):
        result = cc.measure_latency(path, a["goat"], repeats=2, warmup=2, flush_denormals=flush)
        assert result["positions"] == 20 and 0 < result["median_ms"] <= result["p95_ms"] and result["denormals_flushed"] is flush


def test_denormal_weights_are_counted_and_the_flush_flag_is_reset_after_timing(tmp_path):
    import onnx
    from onnx import numpy_helper
    import torch

    path = _tiny_onnx(tmp_path / "net.onnx")
    model = onnx.load(str(path))
    weight = next(i for i in model.graph.initializer if len(i.dims) == 2)
    array = numpy_helper.to_array(weight).copy()
    array.flat[:3] = np.float32(1e-40)                                                  # below the smallest normal float32
    weight.CopyFrom(numpy_helper.from_array(array, weight.name))
    onnx.save(model, str(path))
    counts = cc.count_onnx(path)
    assert counts["denormal_weights"] == 3 and counts["small_weights"] == 3
    array.flat[3:5] = np.float32(1e-35)                                                 # normal, but below the exporter's limit
    weight.CopyFrom(numpy_helper.from_array(array, weight.name))
    onnx.save(model, str(path))
    counts = cc.count_onnx(path)
    assert counts["denormal_weights"] == 3 and counts["small_weights"] == 5
    array.flat[3:5] = np.float32(1e-29)                                                 # above the limit
    weight.CopyFrom(numpy_helper.from_array(array, weight.name))
    onnx.save(model, str(path))
    assert cc.count_onnx(path)["small_weights"] == 3
    tiny = torch.tensor([1e-40])
    assert (tiny * 1.0).item() != 0                                                     # torch has no getter, so read the flag from arithmetic
    cc.measure_latency(path, cc.positions_for_latency(5)["goat"], repeats=1, warmup=1, flush_denormals=True)
    assert (tiny * 1.0).item() != 0                                                     # the flag is back off; timing is left out (too noisy)
    assert torch.set_flush_denormal(True) and (tiny * 1.0).item() == 0                  # and the flag does take effect when set
    torch.set_flush_denormal(False)


def test_the_registry_is_used_only_when_it_lists_that_chain_of_that_arm(tmp_path):
    models = tmp_path / "models"
    path = _tiny_onnx(models / "ppo" / "goat.onnx")
    _tiny_onnx(models / "ppo" / "tiger.onnx")
    sha = cc._sha256(path)
    tiger_sha = cc._sha256(models / "ppo" / "tiger.onnx")
    entry = {"algorithmId": "ppo", "metadata": {"artifacts": {"goat": "ppo/goat.onnx", "tiger": "ppo/tiger.onnx"},
                                                "checksums": {"goat": sha, "tiger": tiger_sha},
                                                "training": {"seed": 101, "hyperparameters": {"reward": "competitive"}}}}
    (models / "registry.json").write_text(json.dumps({"algorithms": [entry]}))
    paths, source = cc.published_networks("competitive", "ppo", 101, tmp_path / "runs", models, tmp_path / "scratch")
    assert paths["goat"] == path and source.startswith("published")
    # another arm, another seed, or a changed file falls back to exporting the chain (nothing to export here)
    for arm, seed in (("exact-guided", 101), ("competitive", 102)):
        with pytest.raises(OSError):
            cc.published_networks(arm, "ppo", seed, tmp_path / "runs", models, tmp_path / "scratch")


def test_one_time_costs_are_read_from_the_records_and_say_what_is_missing(tmp_path):
    results = tmp_path / "results"
    (results / "exact-values").mkdir(parents=True)
    (results / "exact-values" / "manifest.json").write_text(json.dumps({
        "fit": {"torch_threads": 8}, "layers": {"13": {"seconds": 100.0, "n": 5, "source": "exact search"},
                                                "12": {"seconds": 50.5, "n": 6, "source": "backup through layer 13"}}}))
    costs = cc.one_time_costs(results)
    assert costs["value_fit"]["total_seconds"] == 150.5 and costs["value_fit"]["torch_threads"] == 8
    assert costs["value_fit"]["workers"] is None and "not recorded" in costs["value_fit"]["note"]
    assert costs["tablebase_build"] is None                                                # nothing recorded: nothing guessed
    (results / "tablebase").mkdir()
    (results / "tablebase" / "build.json").write_text(json.dumps({"threads": 32, "wall_seconds": 210.4, "cpu_seconds": 643.4,
                                                                  "cpu": "x", "identical_to_table": True}))
    assert cc.one_time_costs(results)["tablebase_build"]["cpu_seconds"] == 643.4


def test_small_weights_are_counted_on_the_graph_before_the_exporter_zeroes_them(tmp_path, monkeypatch):
    import torch

    from training.algorithms import common

    torch.manual_seed(0)
    policy = PolicyNet(hidden=HIDDEN)
    with torch.no_grad():
        matrix = next(p for p in policy.parameters() if p.dim() == 2)
        matrix.view(-1)[:2] = torch.tensor([1e-40, -2e-39])                            # denormal
        matrix.view(-1)[2] = 1e-35                                                     # normal, below the limit
        matrix.view(-1)[3] = 1e-29                                                     # above the limit
    monkeypatch.setattr(common, "load_checkpoint", lambda path, device: type("C", (), {"policy": policy})())
    monkeypatch.setattr(export, "final_checkpoint", lambda run_dir, role: type("R", (), {"path": "x"})())
    assert cc.trained_small_weights(tmp_path, "goat") == {"denormal": 2, "below_limit": 3}
    assert export.export_onnx.__defaults__[-1] is True                                 # the real export zeroes them


def test_a_published_goat_is_counted_from_the_run_it_was_exported_from(tmp_path):
    """The weights set to zero at export are counted on the checkpoint the file came from: the published run for an exact-guided goat that was
    exported from it, the arm's own chain for the tiger and for a goat that was not."""
    from training import cotrain, export

    for name, seed in (("exact-guided/ppo/seed100", 100), ("exact-guided-published/ppo/seed100", 101)):
        cotrain.main(["--algorithm", "ppo", "--seed", str(seed), "--steps-per-role", "512", "--phase-steps", "256", "--horizon", "128",
                      "--max-plies", "60", "--probe-games", "0", "--out", str(tmp_path / "runs" / name)])
    runs, scratch = tmp_path / "runs", tmp_path / "scratch"
    scratch.mkdir()
    own, published = runs / "exact-guided/ppo/seed100", runs / "exact-guided-published/ppo/seed100"
    from_published = export.export_chain(str(own), "ppo", str(tmp_path / "models-published"), goat_dir=str(published))
    from_own = export.export_chain(str(own), "ppo", str(tmp_path / "models-own"))
    goat = tmp_path / "models-published" / from_published["artifacts"]["goat"]
    assert cc.checkpoint_run("exact-guided", "ppo", 100, "goat", runs, goat, scratch) == published
    assert cc.checkpoint_run("exact-guided", "ppo", 100, "tiger", runs, tmp_path / "models-published" / from_published["artifacts"]["tiger"], scratch) == own
    assert cc.checkpoint_run("exact-guided", "ppo", 100, "goat", runs, tmp_path / "models-own" / from_own["artifacts"]["goat"], scratch) == own
    assert cc.checkpoint_run("competitive", "ppo", 100, "goat", runs, goat, scratch) == runs / "competitive/ppo/seed100"
