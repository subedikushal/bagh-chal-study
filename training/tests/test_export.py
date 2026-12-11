"""Export of trained policies to the browser: representative-seed selection, ONNX parity and the registry."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from training import cotrain, export
from training.baghchal import encoding, rules
from training.evaluation.anchors import ANCHORS


def _row(seed, role, rating, algorithm="ppo", step=100):
    return {"arm": "exact-guided", "algorithm": algorithm, "seed": seed, "role": role, "step": step, "mode": "greedy",
            "rating": rating, "ci_lo": rating - 10, "ci_hi": rating + 10, "run": f"exact-guided/{algorithm}/seed{seed}"}


def test_representative_seed_is_the_median_chain_by_mean_role_rating():
    rows = []
    for seed, (goat, tiger) in {100: (0, 100), 101: (200, 200), 102: (300, 300), 103: (400, 500), 104: (900, 900)}.items():
        rows += [_row(seed, "goat", goat), _row(seed, "tiger", tiger)]
    assert export.representative_seed(rows, "ppo") == 102          # chain means 50, 200, 300, 450, 900: the median is 300
    rows += [_row(200, "goat", 5, "a2c"), _row(200, "tiger", 5, "a2c")]
    assert export.representative_seed(rows, "a2c") == 200


def test_only_the_final_greedy_rating_of_each_chain_counts():
    rows = [_row(100, "goat", 10, step=50), _row(100, "goat", 500, step=100), _row(100, "tiger", 500, step=100),
            _row(101, "goat", 0, step=100), _row(101, "tiger", 0, step=100),
            _row(102, "goat", 999, step=100, algorithm="ppo") | {"mode": "sampled"}, _row(102, "tiger", 999, step=100) | {"mode": "sampled"}]
    scores = export.chain_scores(rows, "ppo")
    assert scores == {100: 500.0, 101: 0.0}


def test_exported_onnx_matches_the_torch_policy(tmp_path):
    out = tmp_path / "ppo"
    cotrain.main(["--algorithm", "ppo", "--seed", "100", "--steps-per-role", "512", "--phase-steps", "256", "--horizon", "128",
                  "--max-plies", "60", "--probe-games", "0", "--out", str(out)])
    exported = export.export_chain(str(out), "ppo", str(tmp_path / "models"))
    assert set(exported["artifacts"]) == {"goat", "tiger"}
    for role in ("goat", "tiger"):
        path = os.path.join(str(tmp_path / "models"), exported["artifacts"][role])
        assert os.path.getsize(path) > 1000
        assert len(exported["checksums"][role]) == 64
    assert exported["parityMaxDiff"] < 1e-4 and exported["steps"] > 0

    import onnxruntime as ort

    session = ort.InferenceSession(os.path.join(str(tmp_path / "models"), exported["artifacts"]["goat"]))
    obs = encoding.encode_state(rules.create_initial_state())[None, :].astype(np.float32)
    logits = session.run(["logits"], {"observation": obs})[0]
    assert logits.shape == (1, 650)


def _initializers(path):
    import onnx
    from onnx import numpy_helper

    return {i.name: numpy_helper.to_array(i) for i in onnx.load(str(path)).graph.initializer}


def test_export_sets_small_weights_to_zero_and_leaves_the_rest_bit_identical(tmp_path, monkeypatch):
    import torch

    from training.algorithms.common import PolicyNet

    tiny, limit = np.finfo(np.float32).tiny, np.float32(export.SMALL_WEIGHT)
    assert export.SMALL_WEIGHT == 1e-30 and tiny < limit
    torch.manual_seed(0)
    policy = PolicyNet(hidden=8)
    matrices = [p for p in policy.parameters() if p.dim() == 2]
    with torch.no_grad():
        matrices[0].view(-1)[:3] = torch.tensor([1e-40, -3e-45, 5e-39])                # denormal: below the smallest normal float32
        matrices[-1].view(-1)[7] = float(-tiny / 2)
        matrices[0].view(-1)[5] = float(tiny)                                          # the smallest normal number: not denormal, but below the limit
        matrices[1].view(-1)[2] = -1e-33                                               # normal, below the limit
        matrices[1].view(-1)[3] = 1e-29                                                # above the limit: stays
    small = lambda w: (w != 0) & (np.abs(w) < limit)
    assert sum(int(small(p.detach().numpy()).sum()) for p in policy.parameters()) == 6
    assert sum(int(((p != 0) & (p.abs() < tiny)).sum()) for p in policy.parameters()) == 4

    with monkeypatch.context() as m:                                                   # the export as it was before the flush
        m.setattr(export, "flush_small_weights", lambda path: 0)
        export.export_onnx(policy, str(tmp_path / "raw.onnx"))
    export.export_onnx(policy, str(tmp_path / "flushed.onnx"))
    raw, flushed = _initializers(tmp_path / "raw.onnx"), _initializers(tmp_path / "flushed.onnx")
    assert sum(int(small(w).sum()) for w in raw.values()) == 6
    assert sum(int(small(w).sum()) for w in flushed.values()) == 0                    # no denormal, and no weight below the limit
    assert raw.keys() == flushed.keys()
    for name, w in raw.items():
        expected = np.where(small(w), np.float32(0), w)
        assert flushed[name].dtype == w.dtype == np.float32 and flushed[name].shape == w.shape
        assert flushed[name].tobytes() == expected.tobytes()                           # every other value is bit-identical
    assert sum(int((raw[n] != flushed[n]).sum()) for n in raw) == 6
    assert any(w.flat[3] == np.float32(1e-29) for w in flushed.values() if w.size > 3 and w.dtype == np.float32 and w.ndim == 2)
    assert export.parity_max_diff(policy, str(tmp_path / "flushed.onnx")) < 1e-4       # the unflushed policy against the flushed file


def test_a_file_without_small_weights_is_not_rewritten(tmp_path):
    from training.algorithms.common import PolicyNet

    path = tmp_path / "net.onnx"
    export.export_onnx(PolicyNet(hidden=8), str(path))
    before = path.read_bytes()
    assert export.flush_small_weights(str(path)) == 0 and path.read_bytes() == before


def test_registry_entries_describe_learners_and_search_references():
    fit = {"ratings": {"random": 0.0, "ab1": 376.0, "ab2": 627.0}, "role_offset": -102.0,
           "ci95": {"ab1": [344.0, 415.0], "ab2": [591.0, 665.0], "random": [0.0, 0.0]}}
    refs = export.reference_descriptors(fit, depths=(1, 2))
    assert [r["algorithmId"] for r in refs] == ["alphabeta-1", "alphabeta-2"]
    assert refs[1]["strategy"] == "alphabeta" and refs[1]["depth"] == 2
    assert refs[1]["ratings"]["goat"] == {"elo": 627, "lo": 591, "hi": 665} == refs[1]["ratings"]["tiger"]
    with pytest.raises(KeyError):
        export.reference_descriptors(fit, depths=(3,))


def test_search_summaries_use_the_singular_for_one_ply():
    fit = {"ratings": {"random": 0.0, "ab1": 376.0, "ab2": 627.0}, "ci95": {}}
    one, two = export.reference_descriptors(fit, depths=(1, 2))
    assert "1 ply ahead" in one["summary"] and "1 plies" not in one["summary"]
    assert "2 plies ahead" in two["summary"]


# --- the registry of the competitive and exact-guided arms, built from fake run trees -------------------------------------

ARM_ALGORITHMS = ("ppo", "a2c", "alphazero", "muzero")
FIT = {"ratings": {"random": 0.0, "ab1": 376.0, "ab2": 627.0, "ab3": 649.0, "ab4": 771.0, "ab5": 849.0, "ab6": 894.0},
       "role_offset": -102.0, "ci95": {}}
COMPETITIVE_SUMMARY = {
    "ppo": "Proximal policy optimisation network: plays its most likely move, with no lookahead.",
    "a2c": "Advantage actor-critic policy network: plays its most likely move, with no lookahead.",
    "alphazero": "The policy head of a self-play AlphaZero network: plays its most likely move (the search that trained it is not run in the browser).",
    "muzero": "The policy head of a self-play MuZero network: plays its most likely move (the model and search that trained it are not run in the browser).",
}
ENTRY_KEYS = {"algorithmId", "displayName", "family", "strategy", "summary", "ratings", "metadata"}
METADATA_KEYS = {"algorithmId", "displayName", "artifacts", "checksums", "observationSchema", "actionSchema", "training", "checkpointRatings",
                 "selection", "createdAt", "framework", "onnxParityMaxDiff", "gitCommit"}
NOTES_END = "come from the exact solution of the game; the network does not consult it when playing."


def _sha(path):
    return export._sha256(str(path))


def _fake_chain(root, arm, algorithm, seed, potential):
    import torch

    run = root / "runs" / arm / algorithm / f"seed{seed}"
    (run / "checkpoints").mkdir(parents=True)
    manifest = {"kind": "fake", "algorithm": algorithm, "seed": seed, "reward": "competitive", "arm": arm,
                "hyperparameters": {"lr": 3e-4}, "environment": {"git_commit": "abc1234"}}
    if potential:
        manifest["potential"] = "exact"
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "done.json").write_text(json.dumps({"status": "ok", "finished_at": "2026-12-06T00:00:00+00:00"}))
    names = ("net_step15000.pt",) if algorithm in ("alphazero", "muzero") else ("goat_step100.pt", "tiger_step100.pt")
    for name in names:
        torch.save({"meta": {}, "marker": f"{arm}/{algorithm}/{seed}/{name}"}, run / "checkpoints" / name)
    final = 15000 if algorithm in ("alphazero", "muzero") else 100
    rows = []
    for role in ("goat", "tiger"):
        checkpoint = run / "checkpoints" / (names[0] if len(names) == 1 else f"{role}_step100.pt")
        for anchor in ANCHORS:
            wins = 40 + 8 * ARM_ALGORITHMS.index(algorithm) + (seed - 100) + (10 if role == "tiger" else 0) - 3 * int(anchor[-1] if anchor != "random" else 0)
            rows.append({"run": f"{arm}/{algorithm}/seed{seed}", "arm": arm, "algorithm": algorithm, "seed": seed, "role": role,
                         "step": final, "mode": "greedy", "opponent": anchor, "games": 200, "wins": wins, "draws": 0,
                         "losses": 200 - wins, "decisions": final, "checkpoint_sha256": _sha(checkpoint),
                         "opening_namespace": "competitive", "max_plies": 600, "opening_plies": 4})
    (run / "eval.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _fake_tree(root, arm, potential):
    from ops.matrix import SEEDS

    (root / "results" / "analysis" / "tables").mkdir(parents=True, exist_ok=True)
    (root / "results" / "anchors.jsonl.fit.json").write_text(json.dumps(FIT))
    baseline = [{"arm": "main", "algorithm": algorithm, "seed": 100, "role": role, "step": 100, "mode": "greedy", "rating": 500.0,
                 "ci_lo": 450.0, "ci_hi": 550.0, "saturated": False, "run": f"main/{algorithm}/seed100"}
                for algorithm in ARM_ALGORITHMS for role in ("goat", "tiger")]
    (root / "results" / "analysis" / "tables" / "ratings.json").write_text(json.dumps(baseline))
    for algorithm in ARM_ALGORITHMS:
        for seed in SEEDS:
            _fake_chain(root, arm, algorithm, seed, potential)


def _fake_tree_runs_only(root, arm):
    from ops.matrix import SEEDS

    for algorithm in ARM_ALGORITHMS:
        for seed in SEEDS:
            _fake_chain(root, arm, algorithm, seed, potential=True)


@pytest.fixture
def fake_export(monkeypatch):
    def fake_export_chain(run_dir, algorithm, out_dir):
        return {"artifacts": {role: f"{algorithm}/{role}.onnx" for role in ("goat", "tiger")},
                "checksums": {role: "0" * 64 for role in ("goat", "tiger")}, "steps": 100, "parityMaxDiff": 0.0}

    monkeypatch.setattr(export, "export_chain", fake_export_chain)


def _build(root, arm):
    return export.build_registry(str(root / "runs"), str(root / "results"), str(root / "models"), arm)


def test_competitive_registry_is_unchanged(tmp_path, fake_export):
    _fake_tree(tmp_path, "competitive", potential=False)
    registry = _build(tmp_path, "competitive")
    learners = [e for e in registry["algorithms"] if e["strategy"] == "policy"]
    assert [e["algorithmId"] for e in learners] == list(ARM_ALGORITHMS)
    for entry in learners:
        assert set(entry) == ENTRY_KEYS and set(entry["metadata"]) == METADATA_KEYS
        assert entry["summary"] == COMPETITIVE_SUMMARY[entry["algorithmId"]]
        assert entry["metadata"]["training"]["hyperparameters"] == {"lr": 3e-4, "reward": "competitive"}
        assert "notes" not in entry["metadata"]
    assert [e["algorithmId"] for e in registry["algorithms"][4:]] == [f"alphabeta-{d}" for d in range(1, 7)]
    runs = tmp_path / "runs" / "competitive"
    assert not (runs / "role-comparison.json").exists()
    assert {r["arm"] for r in json.loads((runs / "ratings.json").read_text())} == {"competitive"}


def test_competitive_ratings_still_reject_an_unfinished_or_wrong_reward_chain(tmp_path):
    _fake_tree(tmp_path, "competitive", potential=False)
    run = tmp_path / "runs" / "competitive" / "ppo" / "seed100"
    manifest = json.loads((run / "manifest.json").read_text())
    (run / "manifest.json").write_text(json.dumps({**manifest, "reward": "shaped"}))
    with pytest.raises(ValueError, match="incomplete competitive chain"):
        export.competitive_ratings(tmp_path / "runs", FIT)


def test_exact_guided_registry_describes_the_training(tmp_path, fake_export):
    _fake_tree(tmp_path, "competitive", potential=False)
    _build(tmp_path, "competitive")
    _fake_tree_runs_only(tmp_path, "exact-guided")
    registry = _build(tmp_path, "exact-guided")
    learners = [e for e in registry["algorithms"] if e["strategy"] == "policy"]
    assert [e["algorithmId"] for e in learners] == list(ARM_ALGORITHMS)
    assert learners[0]["summary"] == ("PPO network trained with the solved game as its teacher and as one of its opponents: plays its most likely move, "
                                      "with no lookahead.")
    assert learners[1]["summary"] == ("A2C network trained with the solved game as its teacher and as one of its opponents: plays its most likely move, "
                                      "with no lookahead.")
    end = "come from the exact solution of the game; the network does not consult it when playing."
    assert learners[0]["metadata"]["notes"] == f"Trained in the exact-guided arm: rewards, teaching labels and one training opponent {end}"
    assert learners[1]["metadata"]["notes"] == learners[0]["metadata"]["notes"]
    assert "one training opponent" in learners[2]["metadata"]["notes"] and "one training opponent" not in learners[3]["metadata"]["notes"]
    assert "teaching labels" in learners[2]["metadata"]["notes"] and "teacher" in learners[2]["summary"]
    assert learners[3]["metadata"]["notes"] == f"Trained in the exact-guided arm: search leaf values {end}"      # MuZero's teaching candidate failed
    assert "teach" not in learners[3]["summary"] and "opponent" not in learners[3]["summary"]
    assert not any("against itself" in e["summary"] for e in learners)
    for entry in learners:
        assert set(entry) == ENTRY_KEYS
        assert set(entry["metadata"]) == METADATA_KEYS | {"notes"}
        assert entry["metadata"]["notes"] == export.exact_guided_notes(entry["algorithmId"])
        assert entry["summary"] == export.exact_guided_summary(entry["algorithmId"])
        assert entry["metadata"]["training"]["hyperparameters"] == {"lr": 3e-4, "reward": "exact-guided"}
        assert entry["summary"].endswith(".") and "solved game" in entry["summary"]
        for text in (entry["summary"], entry["metadata"]["notes"]):
            assert "self-play-only" not in text and "from scratch" not in text and "version" not in text.lower()
        assert entry["metadata"]["selection"].startswith("Representative chain: seed 10") and "of 8 seeds" in entry["metadata"]["selection"]
    assert "AlphaZero" in learners[2]["summary"] and "MuZero" in learners[3]["summary"]
    runs = tmp_path / "runs" / "exact-guided"
    ratings = json.loads((runs / "ratings.json").read_text())
    assert {r["arm"] for r in ratings} == {"exact-guided"} and len(ratings) == 4 * 8 * 2
    comparison = json.loads((runs / "role-comparison.json").read_text())
    competitive = json.loads((tmp_path / "runs" / "competitive" / "ratings.json").read_text())
    assert len(comparison) == 8 and {(r["algorithm"], r["role"]) for r in comparison} == {(a, r) for a in ARM_ALGORITHMS for r in ("goat", "tiger")}
    for row in comparison:
        mean = [r["rating"] for r in competitive if r["algorithm"] == row["algorithm"] and r["role"] == row["role"]]
        assert row["competitive_mean"] == pytest.approx(sum(mean) / len(mean))
        assert row["change"] == pytest.approx(row["mean"] - row["competitive_mean"]) and "previous_mean" not in row


def test_exact_guided_texts_follow_the_arm_settings(monkeypatch):
    """Each algorithm's notes and summary name its teacher and its opponent only if its ``EXACT_GUIDED`` argv has them."""
    from ops import matrix

    end = "come from the exact solution of the game; the network does not consult it when playing."
    teacher = ["--teaching", "targeted", "--teaching-oracle", "exact-score"]
    guided = {
        "ppo": [*teacher, "--exact-opponent-weight", "0.25"],
        "a2c": [*teacher, "--exact-opponent-weight", "0.25"],
        "alphazero": [*teacher, "--trap-frac", "0.25", "--trap-epsilon", "0.1"],
        "muzero": [],
    }
    monkeypatch.setattr(matrix, "EXACT_GUIDED", guided)
    for algorithm in ("ppo", "a2c"):
        assert export.exact_guided_notes(algorithm) == f"Trained in the exact-guided arm: rewards, teaching labels and one training opponent {end}"
    assert export.exact_guided_notes("alphazero") == f"Trained in the exact-guided arm: search leaf values, teaching labels and one training opponent {end}"
    assert export.exact_guided_notes("muzero") == f"Trained in the exact-guided arm: search leaf values {end}"
    assert export.exact_guided_summary("ppo") == ("PPO network trained with the solved game as its teacher and as one of its opponents: plays its most "
                                                  "likely move, with no lookahead.")
    assert export.exact_guided_summary("muzero") == ("The policy head of a MuZero network trained with the solved game to value the leaves of its search: "
                                                     "plays its most likely move (the model and search that trained it are not run in the browser).")
    guided["alphazero"] = ["--trap-frac", "0.25"]                                  # an opponent without a teacher
    assert export.exact_guided_notes("alphazero") == f"Trained in the exact-guided arm: search leaf values and one training opponent {end}"
    assert "as one of its opponents:" in export.exact_guided_summary("alphazero") and "teacher" not in export.exact_guided_summary("alphazero")
    guided["alphazero"] = [*teacher, "--trap-frac", "0"]                           # a teacher without an opponent
    assert export.exact_guided_notes("alphazero") == f"Trained in the exact-guided arm: search leaf values and teaching labels {end}"
    assert " as its teacher: " in export.exact_guided_summary("alphazero") and "opponent" not in export.exact_guided_summary("alphazero")


def test_exact_guided_ratings_need_the_exact_potential_in_the_manifest(tmp_path):
    _fake_tree(tmp_path, "exact-guided", potential=True)
    assert len(export.competitive_ratings(tmp_path / "runs", FIT, "exact-guided")) == 4 * 8 * 2
    run = tmp_path / "runs" / "exact-guided" / "a2c" / "seed104"
    manifest = json.loads((run / "manifest.json").read_text())
    del manifest["potential"]
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete exact-guided chain"):
        export.competitive_ratings(tmp_path / "runs", FIT, "exact-guided")


def test_exact_guided_ratings_use_only_that_arms_evaluations(tmp_path):
    _fake_tree(tmp_path, "exact-guided", potential=True)
    run = tmp_path / "runs" / "exact-guided" / "ppo" / "seed100"
    rows = [json.loads(line) for line in (run / "eval.jsonl").read_text().splitlines()]
    assert all(r["arm"] == "exact-guided" for r in rows)
    (run / "eval.jsonl").write_text("".join(json.dumps({**r, "opening_namespace": "main"}) + "\n" for r in rows))
    with pytest.raises(ValueError, match="incomplete final evaluations"):
        export.competitive_ratings(tmp_path / "runs", FIT, "exact-guided")


def test_the_exporter_offers_the_exact_guided_arm(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(export, "build_registry",
                        lambda runs, results, out, arm, goat_lessons=None, tiger_lessons=None: seen.append((arm, goat_lessons, tiger_lessons)) or {"algorithms": []})
    export.main(["--arm", "exact-guided", "--out", str(tmp_path / "models")])
    assert seen == [("exact-guided", None, None)]
    export.main(["--arm", "exact-guided", "--goat-lessons", "results/exact-guided/goat-lesson2.json",
                 "--tiger-lessons", "results/exact-guided/tiger-lesson1.json", "--out", str(tmp_path / "models")])
    assert seen[-1] == ("exact-guided", "results/exact-guided/goat-lesson2.json", "results/exact-guided/tiger-lesson1.json")
    with pytest.raises(SystemExit):
        export.main(["--arm", "nonsense", "--out", str(tmp_path / "models")])


# --- the published goats after their extra lessons: goat from the published directory, tiger from the original run ----------------

GOAT_RATING = {"ppo": 850.4, "a2c": 861.6, "alphazero": 940.5, "muzero": 830.2}


def _published_tree(root, tamper=None):
    """Original exact-guided chains, the plain registry built from them, and for each algorithm a published directory (a changed goat file and a
    copy of the original tiger file) with the ``goat-lesson2.json`` that records both hashes and the published goat's campaign rating."""
    import shutil

    import torch

    _fake_tree(root, "competitive", potential=False)
    _build(root, "competitive")
    _fake_tree_runs_only(root, "exact-guided")
    plain = _build(root, "exact-guided")
    records = {}
    for entry in plain["algorithms"][:4]:
        algorithm, seed = entry["algorithmId"], entry["metadata"]["training"]["seed"]
        original = root / "runs" / "exact-guided" / algorithm / f"seed{seed}"
        published = root / "runs" / export.PUBLISHED_RUNS / algorithm / f"seed{seed}"
        (published / "checkpoints").mkdir(parents=True)
        shutil.copy(original / "manifest.json", published / "manifest.json")
        names = sorted(os.listdir(original / "checkpoints"))
        goat_name = next(n for n in names if not n.startswith("tiger"))
        step = goat_name.split("step")[1]
        torch.save({"meta": {}, "marker": f"published goat {algorithm}"}, published / "checkpoints" / f"goat_step{step}")
        shutil.copy(original / "checkpoints" / next(n for n in names if not n.startswith("goat")), published / "checkpoints" / f"tiger_step{step}")
        records[algorithm] = {"seed": seed, "campaign_goat": {"finetuned": {"elo": GOAT_RATING[algorithm], "ci_lo": GOAT_RATING[algorithm] - 20, "ci_hi": GOAT_RATING[algorithm] + 25}},
                              "published": {"goat": {"network": "fine-tuned", "sha256": _sha(published / "checkpoints" / f"goat_step{step}")},
                                            "tiger": {"network": "original", "sha256": _sha(original / "checkpoints" / next(n for n in names if not n.startswith("goat")))}}}
    if tamper:
        tamper(root, records)
    path = root / "goat-lesson2.json"
    path.write_text(json.dumps({"algorithms": records}))
    return plain, str(path)


@pytest.fixture
def recording_export(monkeypatch):
    calls = {}

    def fake_export_chain(run_dir, algorithm, out_dir, goat_dir=None):
        calls[algorithm] = {"tiger": run_dir, "goat": goat_dir or run_dir}
        return {"artifacts": {role: f"{algorithm}/{role}.onnx" for role in ("goat", "tiger")},
                "checksums": {role: "0" * 64 for role in ("goat", "tiger")}, "steps": 100, "parityMaxDiff": 0.0}

    monkeypatch.setattr(export, "export_chain", fake_export_chain)
    return calls


def _build_published(root, path):
    return export.build_registry(str(root / "runs"), str(root / "results"), str(root / "models"), "exact-guided", goat_lessons=path)


def test_published_goats_come_from_the_override_and_tigers_from_the_original_run(tmp_path, recording_export):
    plain, path = _published_tree(tmp_path)
    recording_export.clear()
    registry = _build_published(tmp_path, path)
    learners = registry["algorithms"][:4]
    for entry in learners:
        algorithm, seed = entry["algorithmId"], entry["metadata"]["training"]["seed"]
        assert recording_export[algorithm]["tiger"] == str(tmp_path / "runs" / "exact-guided" / algorithm / f"seed{seed}")
        assert recording_export[algorithm]["goat"] == str(tmp_path / "runs" / export.PUBLISHED_RUNS / algorithm / f"seed{seed}")


def test_published_ratings_are_each_networks_own_measured_rating_per_role(tmp_path, recording_export):
    plain, path = _published_tree(tmp_path)
    registry = _build_published(tmp_path, path)
    for before, after in zip(plain["algorithms"][:4], registry["algorithms"][:4]):
        algorithm = after["algorithmId"]
        goat = {"elo": round(GOAT_RATING[algorithm]), "lo": round(GOAT_RATING[algorithm] - 20), "hi": round(GOAT_RATING[algorithm] + 25)}
        assert after["ratings"]["goat"] == goat == after["metadata"]["checkpointRatings"]["goat"]
        # the tiger is the original seed's own rating, which the plain registry already carried as its checkpoint rating
        assert after["ratings"]["tiger"] == before["metadata"]["checkpointRatings"]["tiger"] == after["metadata"]["checkpointRatings"]["tiger"]
        assert after["ratings"]["goat"] != before["ratings"]["goat"]


def test_published_texts_state_the_extra_lesson_and_the_original_tiger(tmp_path, recording_export):
    plain, path = _published_tree(tmp_path)
    registry = _build_published(tmp_path, path)
    for before, after in zip(plain["algorithms"][:4], registry["algorithms"][:4]):
        lesson = "given two short extra lessons, on not leaving goats to be captured and on avoiding the tiger's double threats"
        assert after["summary"].startswith(before["summary"]) and lesson in after["summary"] and after["summary"].endswith("the tiger is the original network.")
        notes = after["metadata"]["notes"]
        assert notes.startswith(before["metadata"]["notes"]) and lesson in notes and "the tiger is the original network." in notes
        assert "the network does not consult it when playing." in notes and path in notes
        for text in (after["summary"], notes):
            assert "version" not in text.lower() and "self-play-only" not in text and "from scratch" not in text


def test_published_registry_keeps_the_schema(tmp_path, recording_export):
    plain, path = _published_tree(tmp_path)
    registry = _build_published(tmp_path, path)
    assert [e["algorithmId"] for e in registry["algorithms"]] == [e["algorithmId"] for e in plain["algorithms"]]
    for before, after in zip(plain["algorithms"], registry["algorithms"]):
        assert set(after) == set(before) and set(after.get("metadata", {})) == set(before.get("metadata", {}))
        assert set(after["ratings"]) == {"goat", "tiger"}
        for role in after["ratings"]:
            assert set(after["ratings"][role]) == {"elo", "lo", "hi"}
    assert registry["algorithms"][4:] == plain["algorithms"][4:]
    for entry in registry["algorithms"][:4]:
        assert set(entry["metadata"]) == METADATA_KEYS | {"notes"} and set(entry) == ENTRY_KEYS


def test_published_export_refuses_files_that_are_not_the_ones_the_results_record(tmp_path, recording_export):
    def change_goat(root, records):
        records["ppo"]["published"]["goat"]["sha256"] = "0" * 64

    plain, path = _published_tree(tmp_path, change_goat)
    with pytest.raises(ValueError, match="ppo: the goat"):
        _build_published(tmp_path, path)

    def change_seed(root, records):
        records["a2c"]["seed"] = 999

    _, path = _published_tree(tmp_path / "other", change_seed)
    with pytest.raises(ValueError, match="a2c: the goat-lessons file is for seed 999"):
        _build_published(tmp_path / "other", path)
    with pytest.raises(ValueError, match="exact-guided arm"):
        export.build_registry(str(tmp_path / "runs"), str(tmp_path / "results"), str(tmp_path / "models"), "competitive", goat_lessons=path)


def test_export_chain_takes_the_goat_from_another_run_and_the_tiger_from_its_own(tmp_path):
    for seed in (100, 101):
        cotrain.main(["--algorithm", "ppo", "--seed", str(seed), "--steps-per-role", "512", "--phase-steps", "256", "--horizon", "128",
                      "--max-plies", "60", "--probe-games", "0", "--out", str(tmp_path / f"run{seed}")])
    own = export.export_chain(str(tmp_path / "run100"), "ppo", str(tmp_path / "own"))
    other = export.export_chain(str(tmp_path / "run101"), "ppo", str(tmp_path / "other"))
    mixed = export.export_chain(str(tmp_path / "run100"), "ppo", str(tmp_path / "mixed"), goat_dir=str(tmp_path / "run101"))
    assert mixed["checksums"]["tiger"] == own["checksums"]["tiger"] != other["checksums"]["tiger"]
    assert mixed["checksums"]["goat"] == other["checksums"]["goat"] != own["checksums"]["goat"]
    assert mixed["parityMaxDiff"] < 1e-4
