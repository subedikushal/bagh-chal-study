"""The lesson-2 evaluation: its openings, the paired score difference, the first-blunder tags and the acceptance rule."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from training import goat_lesson2_eval as ev
from training import goat_safety_eval as gse
from training.baghchal import encoding
from training.tests.test_goat_safety_finetune import FORK_LINE, play


def test_the_phases_use_fresh_namespaces_and_the_fixed_game_counts():
    assert ev.PHASES == {"heldout": ("lesson2-heldout", 400), "strong": ("lesson2-strong", 200), "exact": ("lesson2-exact", 500)}
    earlier = {ns for ns, _ in gse.PHASES.values()} | {"head-to-head", "competitive"}
    assert not {ns for ns, _ in ev.PHASES.values()} & earlier
    plan = ev.match_plan("exact", ["ppo"])
    assert {(t[1], t[2]) for t in plan} == {("published", "exact"), ("lesson2", "exact")}
    assert sum(t[5] for t in plan if t[1] == "lesson2") == 500
    assert {t[2] for t in ev.match_plan("strong", ["ppo"])} == set(gse.STRONG)
    # both goats play the identical seeded games
    first = {(t[2], t[4], t[5]) for t in ev.match_plan("heldout", ["a2c"]) if t[1] == "published"}
    assert first == {(t[2], t[4], t[5]) for t in ev.match_plan("heldout", ["a2c"]) if t[1] == "lesson2"}


def test_paired_score_difference():
    rng = np.random.default_rng(0)
    before = rng.choice([0.0, 0.5, 1.0], size=500, p=[0.4, 0.55, 0.05])
    same = ev.paired_score_difference(before, before)
    assert same["difference"] == 0 and same["ci_lo"] == same["ci_hi"] == 0
    better = before.copy()
    better[np.flatnonzero(before == 0.0)[:100]] = 0.5
    d = ev.paired_score_difference(before, better)
    assert d["difference"] == pytest.approx(0.1) and d["ci_lo"] > 0 and d["after"] > d["before"]
    worse = ev.paired_score_difference(better, before)
    assert worse["ci_hi"] < 0
    with pytest.raises(ValueError):
        ev.paired_score_difference(before, before[:-1])


class DrawUnlessForked:
    """A result class that calls a position lost for the goats when the goat move that reached it allowed a fork, else drawn."""

    def __init__(self, forking):
        self.forking = forking

    def result_class(self, state):
        return -1 if encoding.encode_state(state).tobytes() in self.forking else 0


def test_first_blunder_tags_a_fork():
    from training.goat_safety_finetune import allows_fork
    state = play(FORK_LINE)
    forking = {encoding.encode_state(encoding.apply_encoded_action(state, a)).tobytes() for a in encoding.get_legal_action_ids(state)
               if allows_fork(state, int(a))}
    score = DrawUnlessForked(forking)
    trace = [("goat", state, 1), ("goat", state, 11)]               # a class-keeping move, then the fork
    fb = ev.first_blunder(trace, score, opening_plies=0)
    assert fb["kind"] == "fork" and fb["ply"] == 1 and fb["from"] == 0 and fb["to"] == -1 and fb["stage"] == "place 0-9"
    assert ev.first_blunder(trace, score, opening_plies=2) is None   # moves inside the random opening are not the goat's


def test_blunder_breakdown_counts_lost_games_only():
    cell = {"scores": [0.0, 0.0, 0.5, 0.0], "first_blunder": [{"kind": "fork", "stage": "place 0-9"}, None,
                                                            {"kind": "hang", "stage": "movement"}, {"kind": "deeper", "stage": "movement"}]}
    assert ev.blunder_breakdown(cell) == {"lost": 3, "with_class_losing_move": 2, "kind": {"fork": 1, "deeper": 1},
                                          "stage": {"place 0-9": 1, "movement": 1}}


def test_acceptance_rule_names_the_condition_that_fails():
    good = dict(goat_diff={"difference": 5.0, "ci_lo": -8.0, "ci_hi": 18.0},
                hangs={"capture": {"before": 0.004, "after": 0.006}, "strongest (pooled)": {"before": 0.01, "after": 0.01}},
                quality={"published": {"drop": 12.0}, "lesson2": {"drop": 12.9}},
                exact={"difference": 0.05, "ci_lo": 0.01, "ci_hi": 0.09})
    assert ev.accept(**good)["accepted"]
    cases = {"a": {"goat_diff": {"difference": -11.0, "ci_lo": -30.0, "ci_hi": 5.0}},
             "c": {"hangs": {"capture": {"before": 0.004, "after": 0.010}}},
             "d": {"quality": {"published": {"drop": 12.0}, "lesson2": {"drop": 13.1}}},
             "e": {"exact": {"difference": 0.03, "ci_lo": -0.01, "ci_hi": 0.07}}}
    for condition, change in cases.items():
        r = ev.accept(**{**good, **change})
        assert not r["accepted"] and not r[condition]["pass"] and all(r[c]["pass"] for c in "abcde" if c != condition)


def test_the_fix_round_uses_fresh_namespaces_and_its_own_candidate_root():
    from training.goat_safety_finetune import PUBLISHED
    assert ev.phases() == ev.PHASES
    fix = ev.phases(ev.FIX_PREFIX)
    assert {p: n for p, (_, n) in fix.items()} == {p: n for p, (_, n) in ev.PHASES.items()}
    used = {ns for ns, _ in gse.PHASES.values()} | {ns for ns, _ in ev.PHASES.values()} | {"head-to-head", "competitive"}
    assert not {ns for ns, _ in fix.values()} & used
    roots = ev.candidate_roots(ev.FIX_ROOT)
    plan = ev.match_plan("exact", ["a2c"], roots, ev.FIX_PREFIX)
    assert {t[3] for t in plan} == {"lesson2fix-exact"} and all(t[6] == roots for t in plan)
    seed = f"seed{PUBLISHED['a2c']}"
    assert ev.run_dir("a2c", "lesson2", roots) == os.path.join(ev.FIX_ROOT, "a2c", seed)
    assert ev.variant_of(f"{ev.FIX_ROOT}/a2c/{seed}", "a2c", roots) == "lesson2"
    assert ev.variant_of(f"runs/exact-guided-lesson1/a2c/{seed}/", "a2c", roots) == "published"   # the lesson-1 goat
    with pytest.raises(ValueError):
        ev.variant_of(f"runs/exact-guided-lesson2/a2c/{seed}", "a2c", roots)   # the lesson-2 run is not this comparison's candidate


# ----------------------------------------------------------------------------------------------------------------------
# hang kinds, the campaign phase, the tracked results file and the published run directories

HANG = 1      # placing a goat at (0, 1) next to the tiger at (0, 0) with (0, 2) empty: the tiger can jump it


class ClassesByMove:
    """A result class for each position reached by a first move from the start; every other position is a draw."""

    def __init__(self, by_move: dict):
        from training.baghchal import rules
        start = rules.create_initial_state()
        self.by_state = {encoding.encode_state(encoding.apply_encoded_action(start, a)).tobytes(): c for a, c in by_move.items()}

    def result_class(self, state):
        return self.by_state.get(encoding.encode_state(state).tobytes(), 0)


def test_a_hang_is_costly_a_sacrifice_or_avoidable():
    from training.baghchal import rules
    from training.baghchal.safe_mask import is_safe_goat_action
    state = rules.create_initial_state()
    legal = [int(a) for a in encoding.get_legal_action_ids(state)]
    safe = [a for a in legal if is_safe_goat_action(state, a)]
    assert HANG in legal and HANG not in safe and safe
    assert ev.HANG_KINDS[ev.hang_kind(state, HANG, ClassesByMove({HANG: -1}))] == "costly"          # a safe move keeps the draw
    assert ev.HANG_KINDS[ev.hang_kind(state, HANG, ClassesByMove({HANG: 1}))] == "sacrifice"        # only the hang keeps the win
    assert ev.HANG_KINDS[ev.hang_kind(state, HANG, ClassesByMove({}))] == "avoidable"               # all draw, safe moves too
    assert ev.HANG_KINDS[ev.hang_kind(state, HANG, ClassesByMove({HANG: 1, safe[0]: 1}))] == "avoidable"


def test_the_campaign_phase_plays_the_competitive_openings_against_the_anchors():
    from training.evaluation.anchors import ANCHORS
    plan = ev.match_plan("campaign", ["ppo"], ev.candidate_roots(ev.FIX_ROOT), ev.FIX_PREFIX)
    assert {t[3] for t in plan} == {"competitive"} and {t[2] for t in plan} == set(ANCHORS)
    assert sum(t[5] for t in plan if t[1] == "lesson2" and t[2] == "ab3") == 200
    assert "campaign" not in ev.PHASES and ev.ALL_PHASES[-1] == "campaign"


def _verdict(algo: str, passed: bool, lesson1_elo: float = 900.0) -> dict:
    rule = {c: {"pass": True} for c in "abde"}
    rule["c"] = {"pass": passed, "hangs": {"capture": {"before": 0.002, "after": 0.001},
                                           "strongest (pooled)": {"before": 0.002, "after": 0.002 if passed else 0.009}}}
    rule["e"].update({"difference": 0.1, "ci_lo": 0.05, "ci_hi": 0.15})
    rule["accepted"] = passed
    rated = lambda elo: {"elo": elo, "ci_lo": elo - 20, "ci_hi": elo + 20}
    exact = lambda score: {"wins": 1, "draws": 2, "losses": 3, "score": score, "captured_per_game": 2.0,
                           "first_blunders": {"lost": 3, "with_class_losing_move": 2, "kind": {"fork": 2}, "stage": {"place 0-9": 2}}}
    return {algo: {"rule": rule, "heldout": {"published": rated(950.0), "lesson2": rated(1000.0), "paired": {"difference": 50.0, "ci_lo": 40.0, "ci_hi": 60.0}},
                   "exact": {"published": exact(0.3), "lesson2": exact(0.4)}, "strong": {"published": {}, "lesson2": {}},
                   "hang_kinds_strongest": {"published": {"costly": 1, "sacrifice": 0, "avoidable": 2}, "lesson2": {"costly": 1, "sacrifice": 3, "avoidable": 5}},
                   "hang_audit": {}, "quality": {"published": {"drop": 11.0, "half": 0.5}, "lesson2": {"drop": 10.0, "half": 0.5}},
                   "campaign": {"published": rated(lesson1_elo + 0.2), "lesson2": rated(1010.0)}}}


def lesson2_tree(tmp_path, algorithm: str = "ppo", fix_passes: bool = False, lesson1_elo: float = 900.0):
    """Lesson 1's packaging, a tiny lesson-2 run from it and a tiny fix run from that, with verdicts: lesson 2 fails (c)."""
    from training import goat_safety_finetune as gsf
    from training.tests.test_goat_safety_finetune import ClassStubScore, published_run
    lesson1 = published_run(str(tmp_path / "lesson1"), algorithm)
    common = dict(algorithm=algorithm, seed=1, rounds=1, games_per_round=4, epochs=1, lr=1e-2, batch_size=32, workers=1, max_plies=40,
                  lesson="forks", published={}, opponents=("random", "capture"), opening_plies=(0,))
    gsf.run(gsf.Settings(runs=str(tmp_path / "lesson1"), out=str(tmp_path / "lesson2"), **common), score_factory=ClassStubScore, log=lambda *_: None)
    gsf.run(gsf.Settings(runs=str(tmp_path / "lesson2"), out=str(tmp_path / "fix"), weights_from="current", rng_seed=1, **common),
            score_factory=ClassStubScore, log=lambda *_: None)
    goat, tiger = (gse.sha256(gse._final(lesson1, role).path) for role in ("goat", "tiger"))
    record = {"algorithms": {algorithm: {"published": {"goat": {"sha256": goat}, "tiger": {"sha256": tiger}},
                                         "campaign_goat": {"original": {"elo": 800.0, "ci_lo": 780.0, "ci_hi": 820.0},
                                                           "finetuned": {"elo": lesson1_elo, "ci_lo": lesson1_elo - 20, "ci_hi": lesson1_elo + 20}},
                                         "class_drop_goat": {"original": {"drop": 13.0, "half": 0.5}}}}}
    (tmp_path / "goat-safety.json").write_text(json.dumps(record))
    evals = []
    for name, root, passed in (("lesson 2", "lesson2", False), ("lesson 2 fix round", "fix", fix_passes)):
        d = tmp_path / root / "_eval"
        d.mkdir(parents=True)
        (d / "verdict.json").write_text(json.dumps(_verdict(algorithm, passed)))
        evals.append((name, str(tmp_path / root), str(d), "lesson2" if root == "lesson2" else "lesson2fix"))
    kwargs = dict(seeds={algorithm: 1}, evaluations={algorithm: tuple(evals)}, lesson1_json=str(tmp_path / "goat-safety.json"),
                  lesson1_root=str(tmp_path / "lesson1"), published_root=str(tmp_path / "published"))
    return kwargs


def test_summary_chains_the_runs_and_publishes_the_last_network_by_the_rule_or_a_recorded_decision(tmp_path):
    kwargs = lesson2_tree(tmp_path)
    with pytest.raises(ValueError, match="no decision is recorded"):
        ev.summary(decisions={}, **kwargs)
    data = ev.summary(decisions={"ppo": "the user kept it"}, **kwargs)
    e = data["algorithms"]["ppo"]
    assert [r["name"] for r in e["runs"]] == ["lesson 2", "lesson 2 fix round"]
    assert e["runs"][1]["source"]["sha256"] == e["runs"][0]["output"]["sha256"] and e["runs"][0]["source"]["sha256"] == e["lesson1"]["goat_sha256"]
    assert [x["passed"] for x in e["evaluations"]] == [False, False] and e["evaluations"][1]["failed"] == ["c"]
    assert e["decision"] == {"published": "lesson 2 fix round", "by": "the user's decision", "failed": ["c"], "note": "the user kept it"}
    assert e["published"]["goat"]["network"] == "lesson 2 fix round" and e["published"]["goat"]["sha256"] == e["runs"][1]["output"]["sha256"]
    assert e["campaign_goat"]["finetuned"]["elo"] == 1010.0 and e["campaign_goat"]["lesson1"]["elo"] == pytest.approx(900.2)
    assert e["cpu_seconds"] == pytest.approx(sum(r["cpu_seconds"] for r in e["runs"]), abs=1e-3)
    passed = ev.summary(decisions={}, **lesson2_tree(tmp_path / "b", fix_passes=True))["algorithms"]["ppo"]["decision"]
    assert passed == {"published": "lesson 2 fix round", "by": "the rule"}


def test_summary_refuses_a_lesson1_rating_that_does_not_reproduce_and_a_broken_chain(tmp_path):
    with pytest.raises(ValueError, match="does not reproduce"):
        ev.summary(decisions={"ppo": "x"}, **lesson2_tree(tmp_path / "a", lesson1_elo=950.0))
    kwargs = lesson2_tree(tmp_path / "b")
    first, second = kwargs["evaluations"]["ppo"]
    kwargs["evaluations"] = {"ppo": (second,)}               # the fix run did not start from the lesson-1 goat
    with pytest.raises(ValueError, match="did not start from the goat before it"):
        ev.summary(decisions={"ppo": "x"}, **kwargs)


@pytest.mark.parametrize("algorithm", ["ppo", "alphazero"])
def test_the_published_run_has_the_last_lesson_goat_and_the_original_tiger(tmp_path, algorithm):
    from training.evaluation.agents import list_checkpoints
    kwargs = lesson2_tree(tmp_path, algorithm, fix_passes=True)
    results = tmp_path / "goat-lesson2.json"
    data = ev.summary(decisions={}, **kwargs)
    results.write_text(json.dumps(data))
    dst = ev.package_published(algorithm, str(tmp_path / "published"), str(results))
    refs = list_checkpoints(dst)
    assert {r.role for r in refs} == {"goat", "tiger"}
    e = data["algorithms"][algorithm]
    goat, tiger = (next(r for r in refs if r.role == role) for role in ("goat", "tiger"))
    assert gse.sha256(goat.path) == e["published"]["goat"]["sha256"] == e["runs"][-1]["output"]["sha256"]
    assert gse.sha256(tiger.path) == gse.sha256(gse._final(str(tmp_path / "lesson1" / algorithm / "seed1"), "tiger").path)
    manifest = json.load(open(os.path.join(dst, "manifest.json")))
    assert manifest["goat_lessons"]["lesson2"]["decision"]["by"] == "the rule" and manifest["algorithm"] == algorithm
    with pytest.raises(FileExistsError):
        ev.package_published(algorithm, str(tmp_path / "published"), str(results))
