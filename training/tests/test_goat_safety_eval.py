"""The acceptance evaluation's pure parts: the paired bootstrap, the acceptance rule and the quality-line parser."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from training import goat_safety_eval as ev

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LADDER = json.load(open(os.path.join(REPO, "results", "anchors.jsonl.fit.json")))
ANCHORS = ["random", "ab1", "ab2", "ab3"]


def scores(rng, p, n=400):
    return {a: list(rng.choice([0.0, 0.5, 1.0], size=n, p=p)) for a in ANCHORS}


def test_identical_networks_have_a_zero_difference_and_an_interval_around_it():
    s = scores(np.random.default_rng(0), [0.4, 0.2, 0.4])
    d = ev.paired_elo_difference("goat", s, s, LADDER, n_boot=200)
    assert d["difference"] == pytest.approx(0, abs=1e-6) and d["ci_lo"] == pytest.approx(0, abs=1e-6) and d["ci_hi"] == pytest.approx(0, abs=1e-6)


def test_a_clearly_better_network_has_a_positive_interval_and_a_worse_one_a_negative_interval():
    rng = np.random.default_rng(1)
    base = scores(rng, [0.4, 0.2, 0.4])
    better = {a: [min(1.0, x + 0.5) if rng.random() < 0.3 else x for x in v] for a, v in base.items()}
    up = ev.paired_elo_difference("goat", base, better, LADDER, n_boot=300)
    down = ev.paired_elo_difference("goat", better, base, LADDER, n_boot=300)
    assert up["ci_lo"] > 0 and down["ci_hi"] < 0 and up["difference"] == pytest.approx(-down["difference"], abs=1e-6)
    tiger = ev.paired_elo_difference("tiger", base, better, LADDER, n_boot=100)
    assert tiger["difference"] > 0


def test_pairing_makes_the_interval_narrower_than_independent_resampling_would():
    rng = np.random.default_rng(2)
    base = scores(rng, [0.4, 0.2, 0.4])
    tweaked = {a: [min(1.0, x + 0.5) if i % 10 == 0 else x for i, x in enumerate(v)] for a, v in base.items()}
    paired = ev.paired_elo_difference("goat", base, tweaked, LADDER, n_boot=300)
    independent = ev.paired_elo_difference("goat", base, {a: list(np.random.default_rng(3).permutation(v)) for a, v in tweaked.items()}, LADDER, n_boot=300)
    assert paired["ci_hi"] - paired["ci_lo"] < independent["ci_hi"] - independent["ci_lo"]
    with pytest.raises(ValueError):
        ev.paired_elo_difference("goat", base, {a: v[:-1] for a, v in base.items()}, LADDER, n_boot=5)


def quality(goat=(40.0, 40.0), tiger=(40.0, 40.0)):
    return {"goat": {"original": {"drop": goat[0]}, "finetuned": {"drop": goat[1]}},
            "tiger": {"original": {"drop": tiger[0]}, "finetuned": {"drop": tiger[1]}}}


GOOD = {"difference": 20.0, "ci_lo": 5.0, "ci_hi": 35.0}
HANGS = {"capture": {"before": 0.08, "after": 0.0}, "strongest (pooled)": {"before": 0.1, "after": 0.01}}


def test_acceptance_rule_accepts_when_every_condition_holds_and_names_the_one_that_fails():
    assert ev.accept("ppo", GOOD, None, HANGS, quality())["accepted"]
    both = ev.accept("alphazero", GOOD, GOOD, HANGS, quality())
    assert both["accepted"] and both["b"].get("applies", True)
    # (a): an interval entirely below zero fails, a point estimate under -10 fails even with an interval that holds zero
    assert not ev.accept("ppo", {"difference": -3.0, "ci_lo": -9.0, "ci_hi": -1.0}, None, HANGS, quality())["a"]["pass"]
    assert not ev.accept("ppo", {"difference": -12.0, "ci_lo": -30.0, "ci_hi": 5.0}, None, HANGS, quality())["a"]["pass"]
    assert ev.accept("ppo", {"difference": -8.0, "ci_lo": -30.0, "ci_hi": 5.0}, None, HANGS, quality())["a"]["pass"]
    # (b) applies to the tiger of AlphaZero and MuZero
    bad_tiger = {"difference": -40.0, "ci_lo": -60.0, "ci_hi": -20.0}
    r = ev.accept("muzero", GOOD, bad_tiger, HANGS, quality())
    assert not r["b"]["pass"] and not r["accepted"]
    # (c): a hang rate that does not drop fails; one that stays at zero does not
    assert not ev.accept("ppo", GOOD, None, {**HANGS, "capture": {"before": 0.05, "after": 0.05}}, quality())["c"]["pass"]
    assert ev.accept("ppo", GOOD, None, {"capture": {"before": 0.0, "after": 0.0}}, quality())["c"]["pass"]
    # (d): a rise of more than one point fails; the tiger counts for AlphaZero and MuZero only
    assert ev.accept("ppo", GOOD, None, HANGS, quality(goat=(40, 41.0)))["d"]["pass"]
    assert not ev.accept("ppo", GOOD, None, HANGS, quality(goat=(40, 41.1)))["d"]["pass"]
    assert ev.accept("ppo", GOOD, None, HANGS, quality(tiger=(40, 60)))["d"]["pass"]
    assert not ev.accept("alphazero", GOOD, GOOD, HANGS, quality(tiger=(40, 41.5)))["d"]["pass"]


def test_quality_lines_parse():
    line = "/x/runs/exact-guided/ppo/seed104/checkpoints/goat_step2000000.pt: drop 40.8% [+-1.5]  (place 0-9 32.7%, place 10-15 34.7%, place 16-19 39.3%, movement 56.7%)"
    m = ev._QUALITY_LINE.match(line)
    assert m and float(m["drop"]) == 40.8 and "movement 56.7%" in m["stages"]
    import re
    padded = re.findall(r"([a-z][a-z0-9 -]*?)\s+([\d.]+)%", "place 0-9  8.7%, place 10-15 7.7%, place 16-19 15.6%, movement  6.7%")
    assert padded == [("place 0-9", "8.7"), ("place 10-15", "7.7"), ("place 16-19", "15.6"), ("movement", "6.7")]


def test_every_phase_matches_the_protocol(monkeypatch):
    assert ev.PHASES["heldout"] == ("safety-heldout", 400) and ev.PHASES["strong"][1] == 200 and ev.PHASES["competitive"] == ("competitive", 200)
    plan = ev.match_plan("heldout", ["alphazero"])
    assert {t[2] for t in plan} == {"goat", "tiger"} and {t[1] for t in plan} == {"original", "finetuned"} and len({t[3] for t in plan}) == 7
    assert sum(t[6] for t in plan if t[1:4] == ("original", "goat", "ab6")) == 400
    strong = ev.match_plan("strong", ["ppo", "alphazero"])
    assert {t[2] for t in strong if t[0] == "ppo"} == {"goat"} and {t[2] for t in strong if t[0] == "alphazero"} == {"goat", "tiger"}
    assert {t[3] for t in strong} == set(ev.STRONG)


@pytest.mark.parametrize("algorithm", ["ppo", "alphazero"])
def test_a_round_is_packaged_as_a_run_directory_that_the_evaluation_reads(tmp_path, algorithm):
    from training import goat_safety_finetune as gsf
    from training.evaluation.agents import list_checkpoints, make_player
    from training.tests.test_goat_safety_finetune import StubScore, settings_for
    s = settings_for(tmp_path, algorithm)
    manifest = gsf.run(s, score_factory=StubScore, log=lambda *_: None)
    out_root = str(tmp_path / "exact-guided-safety-r1")
    dst = ev.package_round(algorithm, 1, s.out, out_root, seed=1)
    refs = list_checkpoints(dst)
    assert {r.arm for r in refs} == {"exact-guided-safety-r1"} and any(r.role in ("goat", "both") for r in refs)
    goat = next(r for r in refs if r.role in ("goat", "both"))
    assert make_player(goat, "goat", "greedy") is not None
    packaged = json.load(open(os.path.join(dst, "manifest.json")))
    assert packaged["finetune"]["packaged_round"]["trained_rounds"] == 1 and packaged["finetune"]["packaged_round"]["of_total_rounds"] == 2
    assert ev.sha256(goat.path) == packaged["finetune"]["packaged_round"]["source_sha256"] == packaged["finetune"]["output_checkpoint"]["sha256"]
    # the finished network and the source run are untouched, and a second package into the same place is refused
    assert json.load(open(os.path.join(s.run_dir, "manifest.json"))) == manifest
    assert ev.sha256(manifest["finetune"]["output_checkpoint"]["path"]) != ev.sha256(goat.path)
    with pytest.raises(FileExistsError):
        ev.package_round(algorithm, 1, s.out, out_root, seed=1)
    with pytest.raises(FileNotFoundError):
        ev.package_round(algorithm, 5, s.out, str(tmp_path / "other"), seed=1)


# ----------------------------------------------------------------------------------------------------------------------
# the tracked results file and the published run directories


def _heldout_and_campaign(goat_diff, tiger_diff):
    cell = lambda e: {"elo": e, "ci_lo": e - 20.0, "ci_hi": e + 20.0, "saturated": False}
    return (
        {"goat": {"original": cell(700.0), "finetuned": cell(700.0 + goat_diff["difference"]), "paired": goat_diff},
         "tiger": {"original": cell(600.0), "finetuned": cell(600.0 + tiger_diff["difference"]), "paired": tiger_diff}},
        {"goat": {"original": cell(710.0), "finetuned": cell(800.0), "rule": cell(790.0)},
         "tiger": {"original": cell(610.0), "finetuned": cell(600.0)}})


def fake_verdict(algo, tiger_diff=None, goat_rise=-3.0):
    goat_diff = {"difference": 40.0, "ci_lo": 25.0, "ci_hi": 55.0}
    tiger_diff = tiger_diff or {"difference": 0.0, "ci_lo": 0.0, "ci_hi": 0.0}
    heldout, campaign = _heldout_and_campaign(goat_diff, tiger_diff)
    hangs = {"capture": {"before": 0.07, "after": 0.003, "decisions_before": 2000, "decisions_after": 1900},
             "strongest (pooled)": {"before": 0.09, "after": 0.01, "decisions_before": 12000, "decisions_after": 10000}}
    drop = lambda x: {"drop": x, "half": 1.0, "stages": {"movement": x}}
    quality = {"goat": {"original": drop(15.0), "finetuned": drop(15.0 + goat_rise)}, "tiger": {"original": drop(20.0), "finetuned": drop(20.0)}}
    two = algo in ("alphazero", "muzero")
    rule = accept(algo, goat_diff, tiger_diff if two else None, hangs, quality) if (accept := ev.accept) else None
    info = {"heldout": heldout, "competitive": campaign, "strong": {"goat": {"original": {}, "finetuned": {}, "rule": {}}},
            "hang_audit": {"capture": {"original": {"hangs": 7, "with_safe": 100}, "finetuned": {"hangs": 0, "with_safe": 100}}},
            "hang_strong_per_tiger": {"ab5": {"original": 0.1, "finetuned": 0.01}}, "quality": quality, "rule": rule}
    if not two:
        info["identity"] = {"identical": True}
    return info


def fake_tree(tmp_path, algorithm, tiger_diff=None):
    """A source run, its fine-tune (a real tiny one, from the fine-tune tests) and an evaluation directory with a hand-made verdict."""
    from training import goat_safety_finetune as gsf
    from training.tests.test_goat_safety_finetune import StubScore, settings_for
    s = settings_for(tmp_path, algorithm)
    gsf.run(s, score_factory=StubScore, log=lambda *_: None)
    eval_dir = tmp_path / "out" / "_eval"
    eval_dir.mkdir()
    (eval_dir / "verdict.json").write_text(json.dumps({algorithm: fake_verdict(algorithm, tiger_diff)}))
    for phase in ev.PHASES:
        (eval_dir / f"matches-{phase}.jsonl").write_text("{}\n")
    return s, str(eval_dir)


@pytest.mark.parametrize("algorithm", ["ppo", "alphazero"])
def test_summary_records_sources_conditions_and_the_published_pair(tmp_path, algorithm):
    s, eval_dir = fake_tree(tmp_path, algorithm)
    data = ev.summary(eval_dir, s.runs, s.out, str(tmp_path / "published"), fallbacks={}, seeds={algorithm: 1})
    entry = data["algorithms"][algorithm]
    sources = entry["sources"]
    assert sources["goat_original"]["sha256"] == ev.sha256(sources["goat_original"]["path"])
    assert sources["goat_finetuned"]["sha256"] == ev.sha256(sources["goat_finetuned"]["path"]) != sources["goat_original"]["sha256"]
    assert sources["tiger_original"]["sha256"] == ev.sha256(sources["tiger_original"]["path"])
    published = entry["published"]
    assert published["goat"] == {"file": f"goat_step{sources['goat_original_step']}.pt", "network": "fine-tuned", "sha256": sources["goat_finetuned"]["sha256"]}
    assert published["tiger"]["network"] == "original" and published["tiger"]["sha256"] == sources["tiger_original"]["sha256"]
    assert entry["finetune"]["settings"]["rounds"] == 2 and entry["finetune"]["cpu_seconds"]["total"] > 0
    assert entry["acceptance"]["fine_tune"]["accepted"] and entry["acceptance"]["as_published"]["accepted"]
    assert entry["acceptance"]["as_published"]["b"]["by"] == "identity"
    assert entry["hangs"]["capture"]["after"] < entry["hangs"]["capture"]["before"] and entry["hangs"]["strongest"]["after"] < entry["hangs"]["strongest"]["before"]
    assert entry["heldout_goat"]["paired"]["difference"] == 40.0
    assert entry["campaign_goat"]["rule"]["elo"] == 790.0 and entry["class_drop_goat"]["finetuned"]["drop"] == 12.0
    # the published tiger is the original network, so the file records the original tiger's move quality
    assert entry["class_drop_tiger"] == {"original": {"drop": 20.0, "half": 1.0, "stages": {"movement": 20.0}}}
    assert ("shared_finetune_tiger_not_published" in entry) == (algorithm == "alphazero")
    assert "fine_tune_history" not in entry
    assert set(data["evaluation"]["games"]) == set(ev.PHASES)


def test_summary_of_a_tiger_that_failed_is_published_with_the_original_tiger_and_keeps_the_history(tmp_path):
    bad = {"difference": -33.8, "ci_lo": -46.8, "ci_hi": -20.4}
    s, eval_dir = fake_tree(tmp_path, "alphazero", tiger_diff=bad)
    earlier = tmp_path / "round1"
    earlier.mkdir()
    (earlier / "verdict.json").write_text(json.dumps({"alphazero": fake_verdict("alphazero", {"difference": -60.0, "ci_lo": -70.0, "ci_hi": -50.0}, goat_rise=2.0)}))
    data = ev.summary(eval_dir, s.runs, s.out, str(tmp_path / "published"), fallbacks={"alphazero": (("round 1", str(earlier)),)}, seeds={"alphazero": 1})
    entry = data["algorithms"]["alphazero"]
    assert not entry["acceptance"]["fine_tune"]["accepted"] and entry["acceptance"]["fine_tune"]["failed"] == ["b"]
    # the published pair passes: the goat conditions hold and the tiger is the original
    assert entry["acceptance"]["as_published"]["accepted"] and entry["acceptance"]["as_published"]["b"]["pass"]
    assert entry["published"]["tiger"]["network"] == "original"
    history = entry["fine_tune_history"]
    assert [h["network"] for h in history["rounds"]] == ["round 1", "final (round 3)"]
    assert history["rounds"][0]["failed"] == ["b", "d"] and history["rounds"][1]["failed"] == ["b"]
    assert history["safety_only_variant"] == "not run" and "(b)" in history["decision"]


def test_summary_refuses_a_checkpoint_that_changed_since_the_manifest(tmp_path):
    s, eval_dir = fake_tree(tmp_path, "ppo")
    path = json.load(open(os.path.join(s.run_dir, "manifest.json")))["finetune"]["output_checkpoint"]["path"]
    with open(path, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="does not match"):
        ev.summary(eval_dir, s.runs, s.out, str(tmp_path / "published"), fallbacks={}, seeds={"ppo": 1})


def test_the_tracked_results_file_is_consistent_with_its_rule():
    """The generated file: every stored condition follows from the numbers beside it, MuZero's history is there and the four goats are published."""
    data = json.load(open(os.path.join(REPO, ev.GOAT_SAFETY_JSON)))
    assert list(data["algorithms"]) == ["ppo", "a2c", "alphazero", "muzero"]
    for algo, e in data["algorithms"].items():
        a = e["acceptance"]["as_published"]
        d = e["heldout_goat"]["paired"]
        assert a["a"]["pass"] == (d["ci_hi"] >= 0 and d["difference"] >= -10) and d["ci_lo"] > 0
        assert a["c"]["pass"] and e["hangs"]["capture"]["after"] < e["hangs"]["capture"]["before"] and e["hangs"]["strongest"]["after"] < e["hangs"]["strongest"]["before"]
        assert a["d"]["pass"] == (e["class_drop_goat"]["finetuned"]["drop"] - e["class_drop_goat"]["original"]["drop"] <= 1.0)
        assert a["b"]["by"] == "identity" and a["accepted"]
        assert e["published"]["tiger"]["sha256"] == e["sources"]["tiger_original"]["sha256"]
        assert e["published"]["goat"]["sha256"] == e["sources"]["goat_finetuned"]["sha256"] != e["sources"]["goat_original"]["sha256"]
        assert e["campaign_goat"]["finetuned"]["elo"] > e["campaign_goat"]["original"]["elo"]
        assert 0 < e["class_drop_tiger"]["original"]["drop"] < 100
    mu = data["algorithms"]["muzero"]
    assert mu["acceptance"]["fine_tune"]["failed"] == ["b"] and not mu["acceptance"]["fine_tune"]["accepted"]
    assert [h["network"] for h in mu["fine_tune_history"]["rounds"]] == ["round 1", "round 2", "final (round 3)"]
    assert all(data["algorithms"][a]["acceptance"]["fine_tune"]["accepted"] for a in ("ppo", "a2c", "alphazero"))


@pytest.mark.parametrize("algorithm", ["ppo", "alphazero"])
def test_the_published_run_has_the_finetuned_goat_and_the_original_tiger(tmp_path, algorithm):
    from training.evaluation.agents import list_checkpoints
    s, _ = fake_tree(tmp_path, algorithm)
    original = os.path.join(s.runs, algorithm, "seed1")
    safety = s.run_dir
    dst = ev.package_published(algorithm, s.runs, s.out, str(tmp_path / "published"), seed=1)
    refs = list_checkpoints(dst)
    assert {r.arm for r in refs} == {"exact-guided"} and {r.role for r in refs} == {"goat", "tiger"}
    manifest = json.load(open(os.path.join(dst, "manifest.json")))
    assert manifest["arm"] == "exact-guided" and manifest["algorithm"] == algorithm and manifest["potential"] == "exact"
    assert manifest["goat_finetune"]["results"] == ev.GOAT_SAFETY_JSON and manifest["goat_finetune"]["safety_run"] == safety
    goat = next(r for r in refs if r.role == "goat")
    tiger = next(r for r in refs if r.role == "tiger")
    fine_tuned = json.load(open(os.path.join(safety, "manifest.json")))["finetune"]["output_checkpoint"]["sha256"]
    assert ev.sha256(goat.path) == fine_tuned == manifest["goat_finetune"]["goat"]["sha256"]
    assert ev.sha256(tiger.path) == ev.sha256(ev._latest_file(original, "tiger")[0]) == manifest["goat_finetune"]["tiger"]["sha256"]
    check = ev.check_published(dst, original, safety, positions=20)
    assert check["goat"]["max_logit_difference_to_expected"] == 0 and check["tiger"]["max_logit_difference_to_expected"] == 0
    assert check["goat"]["same_greedy_moves_as_expected"] and check["tiger"]["same_greedy_moves_as_expected"]
    assert check["goat"]["max_logit_difference_to_original_goat"] > 0
    with pytest.raises(FileExistsError):
        ev.package_published(algorithm, s.runs, s.out, str(tmp_path / "published"), seed=1)
