"""Evaluation of lesson 2 (avoid the tiger's double threats) against the lesson-1 goat it started from, and the publication of its goats.

The rule is the "Lesson 2" section of ``docs/lesson-rules.md``, fixed before any result:
(a) held-out goat Elo, (c) hangs, (d) move quality and (e) the score against the exact-score tiger. The tigers are unchanged, so (b)
holds by identity. Both goats play the identical seeded games. The variant ``published`` is the goat that was published before lesson 2
(lesson 1's goat with the original tiger, in ``runs/exact-guided-lesson1``); ``lesson2`` is the candidate.

    python -m training.goat_lesson2_eval matches --phase heldout|strong|exact|campaign --algos ppo a2c --workers 12
    python -m training.goat_lesson2_eval hang --algos ppo a2c --workers 12
    python -m training.goat_lesson2_eval quality --algos ppo a2c
    python -m training.goat_lesson2_eval verdict --algos ppo a2c --out runs/exact-guided-lesson2/_eval/verdict.json

The fix round (the "Lesson 2 fix round" section of the same file) is evaluated the same way, with its run root as the candidate and
fresh namespaces: ``--candidate-root runs/exact-guided-lesson2-fix --namespace-prefix lesson2fix``. The ``campaign`` phase rates both goats
under the campaign's protocol (200 games per anchor, competitive openings), the rating the game shows; it is not part of the rule.

    python -m training.goat_lesson2_eval summary      # writes results/exact-guided/goat-lesson2.json (never edit it by hand)
    python -m training.goat_lesson2_eval publish      # builds runs/exact-guided-published: each published goat with the original tiger
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import goat_safety_eval as gse
from .goat_safety_finetune import PUBLISHED

LESSON1_ROOT, LESSON2_ROOT = gse.LESSON1_ROOT, "runs/exact-guided-lesson2"     # lesson 1's goats with the original tigers; lesson 2's runs
PUBLISHED_ROOT = "runs/exact-guided-published"         # what the game publishes: each algorithm's goat after both lessons, the original tiger
GOAT_LESSON2_JSON = "results/exact-guided/goat-lesson2.json"
EVAL_DIR = os.path.join(LESSON2_ROOT, "_eval")
ROOTS = {"published": LESSON1_ROOT, "lesson2": LESSON2_ROOT}
VARIANTS = tuple(ROOTS)
#: phase -> (openings namespace, games per opponent); none of them is a namespace an earlier measurement or the fine-tune used
PHASES = {"heldout": ("lesson2-heldout", 400), "strong": ("lesson2-strong", 200), "exact": ("lesson2-exact", 500)}
#: the campaign's protocol: the anchors on the competitive openings, 200 games each (the published ratings are measured this way)
CAMPAIGN = ("competitive", 200)
ALL_PHASES = (*PHASES, "campaign")
FIX_ROOT, FIX_PREFIX = "runs/exact-guided-lesson2-fix", "lesson2fix"
#: the kinds of a hang (an unsafe placement while a safe one existed), from the result classes of the legal moves
HANG_KINDS = ("costly", "sacrifice", "avoidable")
STRONG = gse.STRONG                                    # ab5, ab6, the exact-score tiger (epsilon 0), the exact-guided AlphaZero tiger
CHUNK = 25
HANG_MARGIN, QUALITY_MARGIN = 0.005, 1.0              # (c): at most 0.5 points more hangs; (d): at most 1 point more class drops


def run_dir(algo: str, variant: str, roots: dict | None = None) -> str:
    return os.path.join((roots or ROOTS)[variant], algo, f"seed{PUBLISHED[algo]}")


def phases(prefix: str = "lesson2") -> dict:
    """phase -> (openings namespace, games per opponent) under a namespace prefix; ``lesson2`` gives ``PHASES``."""
    return {phase: (f"{prefix}-{phase}", games) for phase, (_, games) in PHASES.items()}


def candidate_roots(candidate_root: str = LESSON2_ROOT) -> dict:
    """The lesson-1 goat (the ``published`` variant) and the candidate (the ``lesson2`` variant) read from ``candidate_root``."""
    return {"published": LESSON1_ROOT, "lesson2": candidate_root}


def variant_of(run: str, algo: str, roots: dict | None = None) -> str:
    """Which variant a hang-audit row's run directory is."""
    for v in VARIANTS:
        if os.path.normpath(run) == os.path.normpath(run_dir(algo, v, roots)):
            return v
    raise ValueError(f"{run} is neither variant's run directory for {algo}")


def goat_player(algo: str, variant: str, roots: dict | None = None):
    from .evaluation.agents import make_player
    return make_player(gse._final(run_dir(algo, variant, roots), "goat"), "goat", "greedy")


def tiger_player(name: str, roots: dict | None = None):
    """The tiger the goat meets: ``exact`` (the exact-score player, no random moves), ``az-net`` (the published AlphaZero tiger, which is
    the original network) or a ladder anchor."""
    if name == "exact":
        from .exact_players import ExactScorePlayer
        from .exact_score import shared
        return ExactScorePlayer(shared(), epsilon=0.0, mode="greedy")
    if name == "az-net":
        from .evaluation.agents import make_player
        return make_player(gse._final(run_dir("alphazero", "published", roots), "tiger"), "tiger", "greedy")
    from .evaluation.anchors import make_anchor
    return make_anchor(name)


def stage(state) -> str:
    if state.phase != "placement":
        return "movement"
    placed = state.goats_placed_total
    return "place 0-9" if placed < 10 else "place 10-13" if placed < 14 else "place 14-19"


def first_blunder(trace, score, opening_plies: int = 4):
    """The goat's first class-losing move of a game, tagged as the blunder analysis tags it: ``hang`` (one-ply unsafe while a safe move
    existed), ``fork`` (one-ply safe, but the tiger has a reply after which every goat move leaves a goat capturable) or ``deeper``."""
    from .baghchal import encoding
    from .baghchal.safe_mask import is_safe_goat_action
    from .goat_safety_finetune import allows_fork
    for ply, (mover, state, action) in enumerate(trace):
        if ply < opening_plies or mover != "goat":
            continue
        legal = encoding.get_legal_action_ids(state)
        classes = {int(a): score.result_class(encoding.apply_encoded_action(state, int(a))) for a in legal}
        best = max(classes.values())
        if classes[int(action)] >= best:
            continue
        safe_exists = any(is_safe_goat_action(state, a) for a in classes)
        if safe_exists and not is_safe_goat_action(state, int(action)):
            kind = "hang"
        else:
            kind = "fork" if allows_fork(state, int(action)) else "deeper"
        return {"ply": ply, "kind": kind, "stage": stage(state), "placed": int(state.goats_placed_total), "from": best,
                "to": classes[int(action)]}
    return None


def hang_kind(state, action: int, score) -> int:
    """The index in ``HANG_KINDS`` of a hang: ``costly`` when the move gives up the best result class any legal move keeps, ``sacrifice``
    when it keeps the class and no safe move does, ``avoidable`` when it keeps the class but a safe move keeps it too."""
    from .baghchal import encoding
    from .baghchal.safe_mask import is_safe_goat_action
    legal = [int(a) for a in encoding.get_legal_action_ids(state)]
    classes = {a: score.result_class(encoding.apply_encoded_action(state, a)) for a in legal}
    best = max(classes.values())
    if classes[int(action)] < best:
        return 0
    return 2 if any(classes[a] >= best and is_safe_goat_action(state, a) for a in legal) else 1


def _match_task(task: tuple) -> tuple:
    algo, variant, opponent, namespace, start, n, roots = task
    from .baghchal import encoding
    from .baghchal.safe_mask import is_safe_goat_action
    from .evaluation.arena import game_seed
    from .evaluation.play import play_game
    from .exact_score import shared
    goat, tiger = goat_player(algo, variant, roots), tiger_player(opponent, roots)
    blunders = opponent == "exact"
    score = shared()
    seed = game_seed("goat", opponent, namespace)
    out = {"scores": [], "captures": [], "hangs": [], "safe": [], "hang_kinds": [], "first_blunder": []}
    for i in range(start, start + n):
        r = play_game(goat, tiger, seed=seed * 1_000_003 + i, max_plies=600, opening_plies=4, trace=True)
        out["scores"].append(1.0 if r.winner == "goat" else 0.5 if r.winner is None else 0.0)
        out["captures"].append(r.captures)
        hangs = safe_n = 0
        kinds = [0] * len(HANG_KINDS)
        for ply, (mover, state, action) in enumerate(r.trace or ()):
            if ply < 4 or mover != "goat" or state.phase != "placement":   # the 4 random opening plies are not the goat's choice
                continue
            if not any(is_safe_goat_action(state, int(a)) for a in encoding.get_legal_action_ids(state)):
                continue
            safe_n += 1
            if not is_safe_goat_action(state, int(action)):
                hangs += 1
                kinds[hang_kind(state, int(action), score)] += 1
        out["hangs"].append(hangs)
        out["safe"].append(safe_n)
        out["hang_kinds"].append(kinds)
        out["first_blunder"].append(first_blunder(r.trace, score) if blunders else None)
    return (algo, variant, "goat", opponent, namespace), out


def match_plan(phase: str, algos: list[str], roots: dict | None = None, prefix: str = "lesson2") -> list[tuple]:
    from .evaluation.anchors import ANCHORS
    namespace, games = CAMPAIGN if phase == "campaign" else phases(prefix)[phase]
    opponents = {"heldout": tuple(ANCHORS), "campaign": tuple(ANCHORS), "strong": STRONG, "exact": ("exact",)}[phase]
    return [(algo, variant, opp, namespace, g, min(CHUNK, games - g), roots or ROOTS)
            for algo in algos for variant in VARIANTS for opp in opponents for g in range(0, games, CHUNK)]


def run_matches(phase: str, algos: list[str], workers: int, out: str, roots: dict | None = None, prefix: str = "lesson2") -> None:
    total: dict = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, res in pool.map(_match_task, match_plan(phase, algos, roots, prefix)):
            cell = total.setdefault(key, {k: [] for k in res})
            for k, v in res.items():
                cell[k] += v
    with open(out, "a") as f:
        for (algo, variant, role, opponent, namespace), cell in sorted(total.items()):
            f.write(json.dumps({"algo": algo, "variant": variant, "role": role, "opponent": opponent, "namespace": namespace,
                                "games": len(cell["scores"]), **cell}) + "\n")


def run_quality(algos: list[str], out_dir: str, roots: dict | None = None) -> dict:
    """The goat class-drop rate of each published and lesson-2 goat on the fixed goat position set (``training.move_quality``)."""
    keys = [(a, v) for a in algos for v in VARIANTS]
    paths = [os.path.abspath(gse._final(run_dir(a, v, roots), "goat").path) for a, v in keys]
    command, env = gse.quality_command("goat", paths)
    proc = subprocess.run(command, capture_output=True, text=True, env=env)
    with open(os.path.join(out_dir, "quality-goat.txt"), "w") as f:
        f.write(proc.stdout + proc.stderr)
    by_path = {}
    for line in proc.stdout.splitlines():
        m = gse._QUALITY_LINE.match(line.strip())
        if m:
            by_path[os.path.abspath(m["path"])] = {"drop": float(m["drop"]), "half": float(m["half"])}
    return {f"{a}|{v}": by_path[p] for (a, v), p in zip(keys, paths)}


# ----------------------------------------------------------------------------------------------------------------------
# the verdict


def paired_score_difference(before: list, after: list, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean score (lesson 2) - mean score (published) over the identical seeded games, with a 95% interval from a bootstrap that resamples
    whole games (both goats' results of a game together)."""
    b, a = np.asarray(before, float), np.asarray(after, float)
    if len(a) != len(b) or not len(a):
        raise ValueError("the two goats must play the same, nonzero number of games")
    d = a - b
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {"before": float(b.mean()), "after": float(a.mean()), "difference": float(d.mean()),
            "ci_lo": float(np.percentile(draws, 2.5)), "ci_hi": float(np.percentile(draws, 97.5)), "games": int(len(d))}


def blunder_breakdown(cell: dict) -> dict:
    """The first class-losing goat move of each lost game, by kind and by stage."""
    lost = [fb for s, fb in zip(cell["scores"], cell["first_blunder"]) if s == 0.0]
    found = [fb for fb in lost if fb]
    return {"lost": len(lost), "with_class_losing_move": len(found), "kind": dict(Counter(fb["kind"] for fb in found)),
            "stage": dict(Counter(fb["stage"] for fb in found))}


def accept(goat_diff: dict, hangs: dict, quality: dict, exact: dict) -> dict:
    """The lesson-2 rule: (a) goat strength, (b) by identity, (c) hangs, (d) move quality, (e) the score against the exact-score tiger."""
    result = {"a": {"pass": bool(goat_diff["ci_hi"] >= 0 and goat_diff["difference"] >= -10), **goat_diff},
              "b": {"pass": True, "applies": False, "reason": "the tiger files are unchanged"}}
    result["c"] = {"pass": all(v["after"] <= v["before"] + HANG_MARGIN for v in hangs.values()), "hangs": hangs}
    rise = quality["lesson2"]["drop"] - quality["published"]["drop"]
    result["d"] = {"pass": bool(rise <= QUALITY_MARGIN), "rise_points": rise}
    result["e"] = {"pass": bool(exact["ci_lo"] > 0), **exact}
    result["accepted"] = all(result[c]["pass"] for c in "abcde")
    return result


def verdict(eval_dir: str, algos: list[str], fit_path: str = "results/anchors.jsonl.fit.json", roots: dict | None = None,
            prefix: str = "lesson2") -> dict:
    from .evaluation.anchors import ANCHORS
    with open(fit_path) as f:
        ladder = json.load(f)
    cells = gse.load_matches([os.path.join(eval_dir, f"matches-{p}.jsonl") for p in ALL_PHASES
                              if p in PHASES or os.path.exists(os.path.join(eval_dir, f"matches-{p}.jsonl"))])
    quality = json.load(open(os.path.join(eval_dir, "quality.json")))
    out: dict = {}
    for algo in algos:
        info: dict = {}
        ns = phases(prefix)["heldout"][0]
        info["heldout"] = {v: gse.rated(cells, ladder, algo, v, "goat", ns, ANCHORS) for v in VARIANTS}
        info["heldout"]["paired"] = gse.paired_elo_difference(
            "goat", gse.cell_scores(cells, algo, "published", "goat", ns, ANCHORS), gse.cell_scores(cells, algo, "lesson2", "goat", ns, ANCHORS),
            ladder, n_boot=2000, seed=0)
        ns = phases(prefix)["strong"][0]
        info["strong"] = {}
        for v in VARIANTS:
            for opp in STRONG:
                c = cells[(algo, v, "goat", opp, ns)]
                w, d, l = gse.wdl(c)
                info["strong"].setdefault(v, {})[opp] = {"wins": w, "draws": d, "losses": l, "captured_per_game": float(np.mean(c["captures"])),
                                                        "hangs": int(sum(c["hangs"])), "placement_with_safe": int(sum(c["safe"]))}
                if "hang_kinds" in c:
                    info["strong"][v][opp]["hang_kinds"] = dict(zip(HANG_KINDS, map(int, np.sum(c["hang_kinds"], axis=0))))
        if all("hang_kinds" in info["strong"][v][o] for v in VARIANTS for o in STRONG):
            info["hang_kinds_strongest"] = {v: {k: sum(info["strong"][v][o]["hang_kinds"][k] for o in STRONG) for k in HANG_KINDS}
                                            for v in VARIANTS}
        if any(key[0] == algo and key[4] == CAMPAIGN[0] for key in cells):
            info["campaign"] = {v: gse.rated(cells, ladder, algo, v, "goat", CAMPAIGN[0], ANCHORS) for v in VARIANTS}
        ns = phases(prefix)["exact"][0]
        exact_cells = {v: cells[(algo, v, "goat", "exact", ns)] for v in VARIANTS}
        info["exact"] = {v: dict(zip(("wins", "draws", "losses"), gse.wdl(c)), score=float(np.mean(c["scores"])),
                                 captured_per_game=float(np.mean(c["captures"])), first_blunders=blunder_breakdown(c))
                         for v, c in exact_cells.items()}
        exact = paired_score_difference(exact_cells["published"]["scores"], exact_cells["lesson2"]["scores"])
        # hangs: the capture tiger of the hang audit, and the strongest tigers pooled
        rows = json.load(open(os.path.join(eval_dir, f"hang-{algo}.json")))
        by = {(variant_of(r["run"], algo, roots), r["tiger"]): r for r in rows}
        hangs = {"capture": {v: gse.pct(by[(v, "capture")]["hang_placement"], by[(v, "capture")]["with_safe_placement"]) for v in VARIANTS}}
        pooled = {v: gse.pct(sum(info["strong"][v][o]["hangs"] for o in STRONG), sum(info["strong"][v][o]["placement_with_safe"] for o in STRONG))
                  for v in VARIANTS}
        hangs["strongest (pooled)"] = pooled
        hangs = {k: {"before": v["published"], "after": v["lesson2"]} for k, v in hangs.items()}
        info["hang_audit"] = {t: {v: {"hangs": by[(v, t)]["hang_placement"], "with_safe": by[(v, t)]["with_safe_placement"]} for v in VARIANTS}
                              for t in gse.TIGERS}
        q = {v: quality[f"{algo}|{v}"] for v in VARIANTS}
        info["quality"] = q
        info["rule"] = accept(info["heldout"]["paired"], hangs, q, exact)
        a, b = (gse.sha256(gse._final(run_dir(algo, v, roots), "tiger").path) for v in VARIANTS)
        info["identity"] = {"tiger_sha256_published": a, "tiger_sha256_lesson2": b, "identical": a == b}
        info["rule"]["accepted"] = bool(info["rule"]["accepted"] and a == b)
        out[algo] = info
    out["accepted_all"] = all(out[a]["rule"]["accepted"] for a in algos)
    out["protocol"] = {"roots": dict(roots or ROOTS), "namespaces": {p: ns for p, (ns, _) in phases(prefix).items()}}
    return out


# ----------------------------------------------------------------------------------------------------------------------
# the published goats: the tracked results file and the run directories the export reads

#: for each algorithm, the evaluations of its lesson-2 networks in order: (candidate, run root, evaluation directory, namespace prefix); the
#: last is the network the game publishes
EVALUATIONS = {
    "ppo": (("lesson 2", LESSON2_ROOT, os.path.join(LESSON2_ROOT, "_eval", "ppo-a2c"), "lesson2"),),
    "a2c": (("lesson 2", LESSON2_ROOT, os.path.join(LESSON2_ROOT, "_eval", "ppo-a2c"), "lesson2"),
            ("lesson 2 fix round", FIX_ROOT, os.path.join(FIX_ROOT, "_eval", "a2c"), FIX_PREFIX)),
    "alphazero": (("lesson 2", LESSON2_ROOT, os.path.join(LESSON2_ROOT, "_eval", "alphazero"), "lesson2"),
                  ("lesson 2 fix round", FIX_ROOT, os.path.join(FIX_ROOT, "_eval", "alphazero"), FIX_PREFIX)),
    "muzero": (("lesson 2", LESSON2_ROOT, os.path.join(LESSON2_ROOT, "_eval", "muzero"), "lesson2"),
               ("lesson 2 fix round", FIX_ROOT, os.path.join(FIX_ROOT, "_eval", "muzero"), FIX_PREFIX)),
}
#: a published network that failed the rule is published only by the user's decision, recorded here
DECISIONS = {
    "alphazero": "The fix-round network failed only (c): its hang rate against the strongest tigers rose by 0.59 points, above the 0.5-point "
                 "limit, and the fallback fixed in advance would have kept the lesson-1 goat. The user decided, after seeing the results, to keep "
                 "the network whose overall performance improved: its held-out goat Elo, its score against the exact-score tiger and its move "
                 "quality all improved, it lost fewer goats per game against the strongest tigers, and its hangs that gave up the result did not "
                 "rise.",
}


def _manifest_record(run: str) -> dict:
    path = os.path.join(run, "manifest.json")
    m = json.load(open(path))
    ft = m["finetune"]
    return {"run_dir": run, "manifest": {"path": path, "sha256": gse.sha256(path)}, "kind": m["kind"], "command": ft["command"],
            "git_commit": ft["git_commit"], "settings": ft["settings"], "rounds": len(ft["rounds"]),
            "source": {"path": ft["source"]["checkpoint"], "sha256": ft["source"]["sha256"]},
            "output": {"path": ft["output_checkpoint"]["path"], "sha256": ft["output_checkpoint"]["sha256"]},
            "tiger": ft["tiger_checkpoint"], "heldout_metrics": ft["heldout_metrics"]["all_heldout"],
            "cpu_seconds": ft["cpu_seconds"]["total"], "wall_seconds": ft["wall_seconds"]}


def _evaluation_record(name: str, eval_dir: str, prefix: str, info: dict) -> dict:
    rule = info["rule"]
    path = os.path.join(eval_dir, "verdict.json")
    return {"candidate": name, "verdict": {"path": path, "sha256": gse.sha256(path)},
            "namespaces": {p: ns for p, (ns, _) in phases(prefix).items()},
            "rule": {c: rule[c] for c in "abcde"}, "passed": bool(rule["accepted"]), "failed": [c for c in "abcde" if not rule[c]["pass"]]}


def summary(seeds: dict | None = None, evaluations: dict | None = None, decisions: dict | None = None,
            lesson1_json: str = gse.GOAT_SAFETY_JSON, lesson1_root: str = LESSON1_ROOT, published_root: str = PUBLISHED_ROOT) -> dict:
    """The tracked record of lesson 2, from its runs' manifests and its evaluations' ``verdict.json``.

    For each algorithm: the lesson-1 goat it started from, each lesson-2 run (the fix round starts from the lesson-2 run's goat) with its
    settings, hashes and CPU time, each evaluation with the rule's conditions, the decision (the rule, or the user's decision in ``DECISIONS``),
    and for the published goat: the campaign-protocol rating beside the original's and lesson 1's (the rating the game shows), the held-out
    paired Elo, the score against the exact-score tiger with the first-blunder breakdown, the games against the strongest tigers, the hangs
    with their kinds and the goat class-drop rate beside the original's and lesson 1's. Each run's source is checked against the run before it."""
    seeds = seeds or PUBLISHED
    evaluations = evaluations or EVALUATIONS
    decisions = DECISIONS if decisions is None else decisions
    lesson1 = json.load(open(lesson1_json))["algorithms"]
    out: dict = {}
    for algo, seed in seeds.items():
        steps = evaluations[algo]
        first = lesson1[algo]
        expected = first["published"]["goat"]["sha256"]
        runs, evals, info = [], [], None
        for name, root, eval_dir, prefix in steps:
            run = os.path.join(root, algo, f"seed{seed}")
            rec = _manifest_record(run)
            if not runs or runs[-1]["run_dir"] != run:
                if rec["source"]["sha256"] != expected:
                    raise ValueError(f"{algo}: {run} did not start from the goat before it")
                if rec["tiger"]["sha256"] != first["published"]["tiger"]["sha256"]:
                    raise ValueError(f"{algo}: {run} does not carry the original tiger")
                runs.append({"name": name, **rec})
                expected = rec["output"]["sha256"]
            info = json.load(open(os.path.join(eval_dir, "verdict.json")))[algo]
            if gse.sha256(gse._final(run, "goat").path) != rec["output"]["sha256"]:
                raise ValueError(f"{algo}: the goat in {run} is not the run's output")
            evals.append(_evaluation_record(name, eval_dir, prefix, info))
        name, root = steps[-1][0], steps[-1][1]
        final = evals[-1]
        if not final["passed"] and algo not in decisions:
            raise ValueError(f"{algo}: the published network failed the rule and no decision is recorded")
        if "campaign" not in info:
            raise ValueError(f"{algo}: the campaign-protocol rating of the published goat is missing (run the campaign phase)")
        if abs(info["campaign"]["published"]["elo"] - first["campaign_goat"]["finetuned"]["elo"]) > 0.5:
            raise ValueError(f"{algo}: the lesson-1 goat's campaign rating does not reproduce the lesson-1 record")
        step = int(json.load(open(os.path.join(runs[-1]["run_dir"], "manifest.json")))["finetune"]["source"]["step"])
        rule = info["rule"]
        out[algo] = {
            "seed": seed,
            "lesson1": {"results": lesson1_json, "goat_sha256": first["published"]["goat"]["sha256"],
                        "run_dir": os.path.join(lesson1_root, algo, f"seed{seed}")},
            "runs": runs, "evaluations": evals,
            "decision": {"published": name, "by": "the rule" if final["passed"] else "the user's decision", **(
                {} if final["passed"] else {"failed": final["failed"], "note": decisions[algo]})},
            "published": {"run_dir": os.path.join(published_root, algo, f"seed{seed}"), "step": step,
                          "goat": {"file": f"goat_step{step}.pt", "network": name, "sha256": runs[-1]["output"]["sha256"]},
                          "tiger": {"file": f"tiger_step{step}.pt", "network": "original", "sha256": first["published"]["tiger"]["sha256"]}},
            "campaign_goat": {"original": first["campaign_goat"]["original"], "lesson1": info["campaign"]["published"],
                              "finetuned": info["campaign"]["lesson2"]},
            "heldout_goat": info["heldout"],
            "exact_tiger": {"lesson1": info["exact"]["published"], "published": info["exact"]["lesson2"], "paired": rule["e"]},
            "strongest_goat": info["strong"],
            "hangs": {"capture": rule["c"]["hangs"]["capture"], "strongest": rule["c"]["hangs"]["strongest (pooled)"],
                      "strongest_kinds": info.get("hang_kinds_strongest"), "audit": info["hang_audit"]},
            "class_drop_goat": {"original": first["class_drop_goat"]["original"], "lesson1": info["quality"]["published"],
                                "published": info["quality"]["lesson2"]},
            "cpu_seconds": sum(r["cpu_seconds"] for r in runs),
        }
    return {
        "generated_by": "python -m training.goat_lesson2_eval summary",
        "rule": {"a": "held-out paired goat Elo difference: 95% interval not entirely below 0 and point estimate at least -10",
                 "b": "holds by identity: the tiger is the original network",
                 "c": "hang rate against the capture tiger and against the strongest tigers (pooled) rises by at most 0.5 points",
                 "d": "goat class-drop rate rises by at most 1 point",
                 "e": "score against the exact-score tiger improves: the 95% interval of the paired difference lies above 0"},
        "protocol": {"heldout": "400 games per anchor, greedy, 4 random opening plies, paired bootstrap over opening seeds",
                     "strongest": "200 games each against ab5, ab6, the exact-score tiger and the exact-guided AlphaZero tiger network",
                     "exact": "500 games against the exact-score tiger (greedy, no random moves), paired bootstrap over games",
                     "campaign": "200 games per anchor, competitive openings, greedy, 7 anchors, 4 random opening plies",
                     "hang_kinds": "costly: the hang gives up the best result class; sacrifice: it keeps the class and no safe move does; "
                                   "avoidable: it keeps the class and a safe move keeps it too"},
        "algorithms": gse._rounded(out),
    }


def write_summary(path: str = GOAT_LESSON2_JSON, **kwargs) -> dict:
    data = summary(**kwargs)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    return data


def package_published(algo: str, out_root: str = PUBLISHED_ROOT, results: str = GOAT_LESSON2_JSON) -> str:
    """The run directory of the network the game publishes: the goat after both lessons and the original tiger, in the format
    ``list_checkpoints`` reads, checked against the tracked results file. The manifest is lesson 1's (the original run's manifest with its
    ``goat_finetune`` block) with a ``goat_lessons`` block naming both lessons' records and the goat's runs. The sources are not touched."""
    import shutil
    record = json.load(open(results))["algorithms"][algo]
    seed = record["seed"]
    lesson1_dir = record["lesson1"]["run_dir"]
    dst = os.path.join(out_root, algo, f"seed{seed}")
    if os.path.exists(dst):
        raise FileExistsError(dst)
    goat = gse._final(record["runs"][-1]["run_dir"], "goat").path
    tiger = gse._final(lesson1_dir, "tiger").path
    if gse.sha256(goat) != record["published"]["goat"]["sha256"] or gse.sha256(tiger) != record["published"]["tiger"]["sha256"]:
        raise ValueError(f"{algo}: the goat or the tiger is not the network the results file records")
    step = record["published"]["step"]
    os.makedirs(os.path.join(dst, "checkpoints"))
    shutil.copy2(goat, os.path.join(dst, "checkpoints", record["published"]["goat"]["file"]))
    shutil.copy2(tiger, os.path.join(dst, "checkpoints", record["published"]["tiger"]["file"]))
    manifest = json.load(open(os.path.join(lesson1_dir, "manifest.json")))
    manifest["goat_lessons"] = {
        "lesson1": {"results": record["lesson1"]["results"], "goat_sha256": record["lesson1"]["goat_sha256"]},
        "lesson2": {"results": results, "runs": [r["run_dir"] for r in record["runs"]], "decision": record["decision"]},
        "goat": {"file": f"checkpoints/{record['published']['goat']['file']}", "network": record["published"]["goat"]["network"],
                 "sha256": record["published"]["goat"]["sha256"], "source": goat},
        "tiger": {"file": f"checkpoints/{record['published']['tiger']['file']}", "network": "original",
                  "sha256": record["published"]["tiger"]["sha256"], "source": tiger},
        "note": "the goat had two short extra lessons, on not leaving goats to be captured and on avoiding the tiger's double threats; "
                "the tiger is the original network of the arm"}
    with open(os.path.join(dst, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return dst


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("summary", help="write the tracked results file of lesson 2 (never edit it by hand)")
    sm.add_argument("--out", default=GOAT_LESSON2_JSON)
    pb = sub.add_parser("publish", help="build the run directories the game publishes: each goat after both lessons with the original tiger")
    pb.add_argument("--algos", nargs="+", default=list(PUBLISHED), choices=list(PUBLISHED))
    pb.add_argument("--out-root", default=PUBLISHED_ROOT)
    m = sub.add_parser("matches")
    m.add_argument("--phase", choices=list(ALL_PHASES), required=True)
    h = sub.add_parser("hang")
    h.add_argument("--games", type=int, default=400)
    q = sub.add_parser("quality")
    v = sub.add_parser("verdict")
    v.add_argument("--out", required=True)
    for sp in (m, h, q, v):
        sp.add_argument("--algos", nargs="+", default=list(PUBLISHED), choices=list(PUBLISHED))
        sp.add_argument("--eval-dir", default=EVAL_DIR)
        sp.add_argument("--candidate-root", default=LESSON2_ROOT, help="the run root of the goats compared with the published ones")
        sp.add_argument("--namespace-prefix", default="lesson2", help="the openings namespaces are <prefix>-heldout, -strong, -exact")
    for sp in (m, h):
        sp.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    if args.cmd == "summary":
        write_summary(args.out)
        print(args.out)
        return
    if args.cmd == "publish":
        for algo in args.algos:
            print(package_published(algo, args.out_root))
        return
    os.makedirs(args.eval_dir, exist_ok=True)
    roots, prefix = candidate_roots(args.candidate_root), args.namespace_prefix
    if args.cmd == "matches":
        run_matches(args.phase, args.algos, args.workers, os.path.join(args.eval_dir, f"matches-{args.phase}.jsonl"), roots, prefix)
    elif args.cmd == "hang":
        for algo in args.algos:
            rows = gse.hang_audit([run_dir(algo, v, roots) for v in VARIANTS], args.games, args.workers)
            with open(os.path.join(args.eval_dir, f"hang-{algo}.json"), "w") as f:
                json.dump(rows, f, indent=1)
    elif args.cmd == "quality":
        path = os.path.join(args.eval_dir, "quality.json")
        res = json.load(open(path)) if os.path.exists(path) else {}
        res.update(run_quality(args.algos, args.eval_dir, roots))
        with open(path, "w") as f:
            json.dump(res, f, indent=1)
    else:
        with open(args.out, "w") as f:
            json.dump(verdict(args.eval_dir, args.algos, roots=roots, prefix=prefix), f, indent=1)


if __name__ == "__main__":
    main()
