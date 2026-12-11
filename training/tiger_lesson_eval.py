"""Evaluation of Tiger Lesson 1 against the published original tiger, and publication of its tigers.

The rule is the "Tiger Lesson 1" section of ``docs/lesson-rules.md``,
fixed before any tiger fine-tune run: (a) held-out tiger Elo, (b) goat byte-identity, (c) strong-goat pooled score
and tactical guards (trap-capture rate and missed 5th-capture wins), (d) tiger move quality, and (e) 500-game score
against the published AlphaZero goat.

    python -m training.tiger_lesson_eval matches --phase heldout|strong|headline|campaign --algos ppo a2c --workers 12
    python -m training.tiger_lesson_eval quality --algos ppo a2c
    python -m training.tiger_lesson_eval verdict --algos ppo a2c --out runs/exact-guided-tiger1/_eval/ppo-a2c/verdict.json
    python -m training.tiger_lesson_eval summary
    python -m training.tiger_lesson_eval publish
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import goat_lesson2_eval as gle
from . import goat_safety_eval as gse
from .goat_safety_finetune import PUBLISHED
from .tiger_finetune import DEFAULT_OUT as TIGER1_ROOT
from .tiger_finetune import is_capture_action

GOAT2_ROOT = "runs/exact-guided-goat2"           # backup of Lesson-2 goats with original tigers once Tiger Lesson 1 is published
PUBLISHED_ROOT = "runs/exact-guided-published"
TIGER_LESSON1_JSON = "results/exact-guided/tiger-lesson1.json"
EVAL_DIR = os.path.join(TIGER1_ROOT, "_eval")
ROOTS = {"published": PUBLISHED_ROOT, "tiger1": TIGER1_ROOT}
VARIANTS = tuple(ROOTS)
STRONG = ("ab5", "ab6", "exact", "az-goat")
PHASES = {"heldout": ("tiger1-heldout", 400), "strong": ("tiger1-strong", 200), "headline": ("tiger1-headline", 500)}
CAMPAIGN = ("competitive", 200)
ALL_PHASES = (*PHASES, "campaign")
CHUNK = 25


def run_dir(algo: str, variant: str, roots: dict | None = None) -> str:
    return os.path.join((roots or ROOTS)[variant], algo, f"seed{PUBLISHED[algo]}")


def phases(prefix: str = "tiger1") -> dict:
    return {phase: (f"{prefix}-{phase}", games) for phase, (_, games) in PHASES.items()}


def candidate_roots(base_root: str = PUBLISHED_ROOT, candidate_root: str = TIGER1_ROOT) -> dict:
    return {"published": base_root, "tiger1": candidate_root}


def tiger_player(algo: str, variant: str, roots: dict | None = None):
    from .evaluation.agents import make_player
    return make_player(gse._final(run_dir(algo, variant, roots), "tiger"), "tiger", "greedy")


def goat_player(name: str, roots: dict | None = None):
    if name == "exact":
        from .exact_players import ExactScorePlayer
        from .exact_score import shared
        return ExactScorePlayer(shared(), epsilon=0.0, mode="greedy")
    if name == "az-goat":
        from .evaluation.agents import make_player
        return make_player(gse._final(run_dir("alphazero", "published", roots), "goat"), "goat", "greedy")
    from .evaluation.anchors import make_anchor
    return make_anchor(name)


def _count_trapped_tigers(state) -> tuple[int, int]:
    from .baghchal import rules
    probe = rules.GameState(
        occupancy=state.occupancy,
        pieces=state.pieces,
        current="tiger",
        phase=state.phase,
        goats_placed_total=state.goats_placed_total,
        goats_captured=state.goats_captured,
        status="playing",
        move_number=state.move_number,
    )
    moves = rules.all_legal_moves(probe)
    by_tiger = Counter(m.from_ for m in moves)
    tigers = [(r, c) for _, (p, r, c) in state.pieces.items() if p == "tiger"]
    return sum(1 for t in tigers if by_tiger[t] == 0), len(moves)


def first_tiger_blunder(trace, score, opening_plies: int = 4):
    """The tiger's first move that drops the game into a goat-winning class (+1) in a lost game."""
    from .baghchal import encoding
    for ply, (mover, state, action) in enumerate(trace or ()):
        if ply < opening_plies or mover != "tiger":
            continue
        legal = [int(a) for a in encoding.get_legal_action_ids(state)]
        classes = {a: score.result_class(encoding.apply_encoded_action(state, a)) for a in legal}
        best = min(classes.values())
        chosen = classes[int(action)]
        if chosen <= best or chosen != 1:
            continue
        caps = [a for a in legal if is_capture_action(a)]
        chosen_cap = is_capture_action(int(action))
        if chosen_cap:
            kind = "bad_capture"
        elif caps and min(classes[a] for a in caps) == best:
            kind = "missed_capture"
        else:
            imm_b, _ = _count_trapped_tigers(state)
            nxt = encoding.apply_encoded_action(state, int(action))
            trapped = False
            if nxt.status == "playing":
                for ga in encoding.get_legal_action_ids(nxt):
                    ag = encoding.apply_encoded_action(nxt, int(ga))
                    if ag.status == "goats-win" or _count_trapped_tigers(ag)[0] > imm_b:
                        trapped = True
                        break
            kind = "trapped_1ply" if trapped else "deeper"
        return {"ply": ply, "kind": kind, "stage": gle.stage(state), "placed": int(state.goats_placed_total),
                "from": best, "to": chosen}
    return None


def _match_task(task: tuple) -> tuple:
    algo, variant, opponent, namespace, start, n, roots, audit_tactics, track_blunders = task
    from .baghchal import encoding
    from .evaluation.arena import game_seed
    from .evaluation.play import play_game
    from .exact_score import shared
    tiger, goat = tiger_player(algo, variant, roots), goat_player(opponent, roots)
    score = shared() if (audit_tactics or track_blunders) else None
    seed = game_seed("tiger", opponent, namespace)
    out: dict = {"scores": [], "captures": [], "ends": []}
    if audit_tactics:
        out.update({"reached_win": [], "converted_win": [], "trap_captures": [], "trap_capture_opps": [], "missed_win_cap5": []})
    if track_blunders:
        out["first_blunder"] = []
    for i in range(start, start + n):
        r = play_game(goat, tiger, seed=seed * 1_000_003 + i, max_plies=600, opening_plies=4,
                      trace=bool(audit_tactics or track_blunders))
        out["scores"].append(1.0 if r.winner == "tiger" else 0.5 if r.winner is None else 0.0)
        out["captures"].append(r.captures)
        out["ends"].append(r.end)
        if audit_tactics:
            reached = False
            trap_cap = trap_opp = missed_cap5 = 0
            for ply, (mover, state, action) in enumerate(r.trace or ()):
                if ply < 4 or mover != "tiger":
                    continue
                legal = [int(a) for a in encoding.get_legal_action_ids(state)]
                classes = {a: score.result_class(encoding.apply_encoded_action(state, a)) for a in legal}
                best = min(classes.values())
                if best == -1:
                    reached = True
                caps = [a for a in legal if is_capture_action(a)]
                if caps:
                    if state.goats_captured == 4 and not is_capture_action(int(action)):
                        missed_cap5 += 1
                    if min(classes[a] for a in caps) > best:
                        trap_opp += 1
                        if is_capture_action(int(action)):
                            trap_cap += 1
            out["reached_win"].append(int(reached))
            out["converted_win"].append(int(reached and r.winner == "tiger"))
            out["trap_captures"].append(trap_cap)
            out["trap_capture_opps"].append(trap_opp)
            out["missed_win_cap5"].append(missed_cap5)
        if track_blunders:
            out["first_blunder"].append(first_tiger_blunder(r.trace, score) if r.winner == "goat" else None)
    return (algo, variant, "tiger", opponent, namespace), out


def match_plan(phase: str, algos: list[str], roots: dict | None = None, prefix: str = "tiger1") -> list[tuple]:
    from .evaluation.anchors import ANCHORS
    namespace, games = CAMPAIGN if phase == "campaign" else phases(prefix)[phase]
    opponents = {"heldout": tuple(ANCHORS), "campaign": tuple(ANCHORS), "strong": STRONG, "headline": ("az-goat",)}[phase]
    audit = phase == "strong"
    blunders = phase == "headline"
    return [(algo, variant, opp, namespace, g, min(CHUNK, games - g), roots or ROOTS, audit, blunders)
            for algo in algos for variant in VARIANTS for opp in opponents for g in range(0, games, CHUNK)]


def run_matches(phase: str, algos: list[str], workers: int, out: str, roots: dict | None = None, prefix: str = "tiger1") -> None:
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
    keys = [(a, v) for a in algos for v in VARIANTS]
    paths = [os.path.abspath(gse._final(run_dir(a, v, roots), "tiger").path) for a, v in keys]
    command, env = gse.quality_command("tiger", paths)
    proc = subprocess.run(command, capture_output=True, text=True, env=env)
    with open(os.path.join(out_dir, "quality-tiger.txt"), "w") as f:
        f.write(proc.stdout + proc.stderr)
    by_path = {}
    for line in proc.stdout.splitlines():
        m = gse._QUALITY_LINE.match(line.strip())
        if m:
            by_path[os.path.abspath(m["path"])] = {"drop": float(m["drop"]), "half": float(m["half"])}
    return {f"{a}|{v}": by_path[p] for (a, v), p in zip(keys, paths)}


def accept(tiger_diff: dict, strong_paired: dict, trap_caps: dict, missed_cap5: dict, quality: dict, headline: dict) -> dict:
    """The pre-registered Tiger Lesson 1 acceptance rule (a)-(e)."""
    a = {"pass": bool(tiger_diff["ci_lo"] > 0), **tiger_diff}
    b = {"pass": True, "applies": False, "reason": "the goat files are unchanged"}
    trap_ok = trap_caps["after"] <= trap_caps["before"]
    cap5_ok = missed_cap5["after"] <= missed_cap5["before"]
    c = {"pass": bool(strong_paired["ci_lo"] > 0 and trap_ok and cap5_ok),
         "strong_paired": strong_paired, "trap_capture_rate": trap_caps, "missed_win_cap5": missed_cap5}
    rise = quality["tiger1"]["drop"] - quality["published"]["drop"]
    d = {"pass": bool(rise <= 0.0), "rise_points": rise}
    e = {"pass": bool(headline["ci_lo"] > 0), **headline}
    return {"a": a, "b": b, "c": c, "d": d, "e": e, "accepted": all(x["pass"] for x in (a, b, c, d, e))}


def verdict(eval_dir: str, algos: list[str], fit_path: str = "results/anchors.jsonl.fit.json",
            roots: dict | None = None, prefix: str = "tiger1") -> dict:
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
        info["heldout"] = {v: gse.rated(cells, ladder, algo, v, "tiger", ns, ANCHORS) for v in VARIANTS}
        info["heldout"]["paired"] = gse.paired_elo_difference(
            "tiger", gse.cell_scores(cells, algo, "published", "tiger", ns, ANCHORS),
            gse.cell_scores(cells, algo, "tiger1", "tiger", ns, ANCHORS), ladder, n_boot=2000, seed=0
        )
        ns = phases(prefix)["strong"][0]
        info["strong"] = {}
        pooled_scores = {v: [] for v in VARIANTS}
        trap_tot = {v: [0, 0] for v in VARIANTS}
        cap5_tot = {v: 0 for v in VARIANTS}
        win_conv = {v: [0, 0] for v in VARIANTS}
        for v in VARIANTS:
            for opp in STRONG:
                c = cells[(algo, v, "tiger", opp, ns)]
                w, d, l = gse.wdl(c)
                pooled_scores[v].extend(c["scores"])
                tc, to = int(sum(c["trap_captures"])), int(sum(c["trap_capture_opps"]))
                m5 = int(sum(c["missed_win_cap5"]))
                rw, cw = int(sum(c["reached_win"])), int(sum(c["converted_win"]))
                trap_tot[v][0] += tc
                trap_tot[v][1] += to
                cap5_tot[v] += m5
                win_conv[v][0] += cw
                win_conv[v][1] += rw
                info["strong"].setdefault(v, {})[opp] = {
                    "wins": w, "draws": d, "losses": l, "score": float(np.mean(c["scores"])),
                    "captured_per_game": float(np.mean(c["captures"])),
                    "reached_win": rw, "converted_win": cw,
                    "trap_captures": tc, "trap_capture_opps": to, "missed_win_cap5": m5,
                }
        strong_paired = gle.paired_score_difference(pooled_scores["published"], pooled_scores["tiger1"])
        trap_caps = {
            "before": trap_tot["published"][0] / max(1, trap_tot["published"][1]),
            "after": trap_tot["tiger1"][0] / max(1, trap_tot["tiger1"][1]),
            "before_counts": trap_tot["published"], "after_counts": trap_tot["tiger1"],
        }
        missed_cap5 = {"before": cap5_tot["published"], "after": cap5_tot["tiger1"]}
        info["win_conversion_strong"] = {
            v: {"converted": win_conv[v][0], "reached": win_conv[v][1],
                "rate": win_conv[v][0] / win_conv[v][1] if win_conv[v][1] else None}
            for v in VARIANTS
        }
        if any(key[0] == algo and key[4] == CAMPAIGN[0] for key in cells):
            info["campaign"] = {v: gse.rated(cells, ladder, algo, v, "tiger", CAMPAIGN[0], ANCHORS) for v in VARIANTS}
        ns = phases(prefix)["headline"][0]
        hcells = {v: cells[(algo, v, "tiger", "az-goat", ns)] for v in VARIANTS}
        info["headline"] = {
            v: dict(zip(("wins", "draws", "losses"), gse.wdl(c)), score=float(np.mean(c["scores"])),
                    captured_per_game=float(np.mean(c["captures"])), first_blunders=gle.blunder_breakdown(c))
            for v, c in hcells.items()
        }
        headline_paired = gle.paired_score_difference(hcells["published"]["scores"], hcells["tiger1"]["scores"])
        q = {v: quality[f"{algo}|{v}"] for v in VARIANTS}
        info["quality"] = q
        info["rule"] = accept(info["heldout"]["paired"], strong_paired, trap_caps, missed_cap5, q, headline_paired)
        a, b = (gse.sha256(gse._final(run_dir(algo, v, roots), "goat").path) for v in VARIANTS)
        info["identity"] = {"goat_sha256_published": a, "goat_sha256_tiger1": b, "identical": a == b}
        info["rule"]["accepted"] = bool(info["rule"]["accepted"] and a == b)
        out[algo] = info
    out["accepted_all"] = all(out[a]["rule"]["accepted"] for a in algos)
    out["protocol"] = {"roots": dict(roots or ROOTS), "namespaces": {p: ns for p, (ns, _) in phases(prefix).items()}}
    return out


EVALUATIONS = {
    "ppo": ("tiger lesson 1", TIGER1_ROOT, os.path.join(TIGER1_ROOT, "_eval", "ppo-a2c"), "tiger1"),
    "a2c": ("tiger lesson 1", TIGER1_ROOT, os.path.join(TIGER1_ROOT, "_eval", "ppo-a2c"), "tiger1"),
    "alphazero": ("tiger lesson 1", TIGER1_ROOT, os.path.join(TIGER1_ROOT, "_eval", "alphazero"), "tiger1"),
    "muzero": ("tiger lesson 1", TIGER1_ROOT, os.path.join(TIGER1_ROOT, "_eval", "muzero"), "tiger1"),
}
DECISIONS: dict[str, str] = {}


def summary(seeds: dict | None = None, evaluations: dict | None = None, decisions: dict | None = None,
            goat_lesson2_json: str = gle.GOAT_LESSON2_JSON, base_root: str = GOAT2_ROOT,
            published_root: str = PUBLISHED_ROOT) -> dict:
    """The tracked record of Tiger Lesson 1, from manifests and verdict.json."""
    seeds = seeds or PUBLISHED
    evaluations = evaluations or EVALUATIONS
    decisions = DECISIONS if decisions is None else decisions
    goat2 = json.load(open(goat_lesson2_json))["algorithms"]
    out: dict = {}
    for algo, seed in seeds.items():
        name, root, eval_dir, prefix = evaluations[algo]
        run = os.path.join(root, algo, f"seed{seed}")
        m = json.load(open(os.path.join(run, "manifest.json")))
        ft = m["finetune"]
        info = json.load(open(os.path.join(eval_dir, "verdict.json")))[algo]
        if ft["source"]["sha256"] != goat2[algo]["published"]["tiger"]["sha256"]:
            raise ValueError(f"{algo}: tiger lesson 1 did not start from the original tiger")
        if ft["goat_checkpoint"]["sha256"] != goat2[algo]["published"]["goat"]["sha256"]:
            raise ValueError(f"{algo}: tiger lesson 1 does not carry the published lesson-2 goat")
        if gse.sha256(gse._final(run, "tiger").path) != ft["output_checkpoint"]["sha256"]:
            raise ValueError(f"{algo}: the tiger in {run} is not the run's output")
        rule = info["rule"]
        passed = bool(rule["accepted"])
        failed = [c for c in "abcde" if not rule[c]["pass"]]
        if not passed and algo not in decisions:
            raise ValueError(f"{algo}: tiger lesson 1 failed {failed} and no decision is recorded")
        if "campaign" not in info:
            raise ValueError(f"{algo}: campaign phase missing")
        step = int(ft["source"]["step"])
        out[algo] = {
            "seed": seed,
            "base": {"goat_lessons": goat_lesson2_json, "tiger_sha256": goat2[algo]["published"]["tiger"]["sha256"],
                     "goat_sha256": goat2[algo]["published"]["goat"]["sha256"],
                     "run_dir": os.path.join(base_root, algo, f"seed{seed}")},
            "run": {"name": name, "run_dir": run, "manifest": {"path": os.path.join(run, "manifest.json"), "sha256": gse.sha256(os.path.join(run, "manifest.json"))},
                    "command": ft["command"], "git_commit": ft["git_commit"], "settings": ft["settings"], "rounds": len(ft["rounds"]),
                    "source": ft["source"], "output": ft["output_checkpoint"], "heldout_metrics": ft["heldout_metrics"]["all_heldout"],
                    "cpu_seconds": ft["cpu_seconds"]["total"], "wall_seconds": ft["wall_seconds"]},
            "evaluation": {"verdict": {"path": os.path.join(eval_dir, "verdict.json"), "sha256": gse.sha256(os.path.join(eval_dir, "verdict.json"))},
                           "namespaces": {p: ns for p, (ns, _) in phases(prefix).items()},
                           "rule": {c: rule[c] for c in "abcde"}, "passed": passed, "failed": failed},
            "decision": {"published": name, "by": "the rule" if passed else "the user's decision",
                         **({} if passed else {"failed": failed, "note": decisions[algo]})},
            "published": {"run_dir": os.path.join(published_root, algo, f"seed{seed}"), "step": step,
                          "goat": goat2[algo]["published"]["goat"],
                          "tiger": {"file": f"tiger_step{step}.pt", "network": name, "sha256": ft["output_checkpoint"]["sha256"]}},
            "campaign_tiger": {"original": info["campaign"]["published"], "finetuned": info["campaign"]["tiger1"]},
            "heldout_tiger": info["heldout"],
            "headline_az_goat": {"original": info["headline"]["published"], "published": info["headline"]["tiger1"], "paired": rule["e"]},
            "strongest_tiger": info["strong"],
            "win_conversion_strong": info["win_conversion_strong"],
            "class_drop_tiger": {"original": info["quality"]["published"], "published": info["quality"]["tiger1"]},
            "cpu_seconds": ft["cpu_seconds"]["total"],
        }
    return {
        "generated_by": "python -m training.tiger_lesson_eval summary",
        "rule": {
            "a": "held-out paired tiger Elo difference: 95% interval lies entirely above 0",
            "b": "holds by identity: the goat checkpoint is byte-identical to the published lesson-2 goat",
            "c": "strong-goat pooled score improves (95% CI > 0), trap-capture rate does not rise, missed 5th-capture wins do not rise",
            "d": "tiger class-drop rate on the fixed tiger position set does not rise",
            "e": "score against the published AlphaZero goat (500 games) improves (95% CI > 0)",
        },
        "protocol": {
            "heldout": "400 games per anchor, greedy, 4 random opening plies, paired bootstrap over opening seeds",
            "strongest": "200 games each against ab5, ab6, the exact-score goat and the published AlphaZero goat",
            "headline": "500 games against the published AlphaZero goat (greedy), paired bootstrap over games",
            "campaign": "200 games per anchor, competitive openings, greedy, 7 anchors, 4 random opening plies",
        },
        "algorithms": gse._rounded(out),
    }


def write_summary(path: str = TIGER_LESSON1_JSON, **kwargs) -> dict:
    data = summary(**kwargs)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    return data


def package_published(algo: str, out_root: str = PUBLISHED_ROOT, results: str = TIGER_LESSON1_JSON) -> str:
    """Build ``out_root/<algo>/seed<N>/`` with the Lesson-2 goat and the Tiger-Lesson-1 tiger."""
    record = json.load(open(results))["algorithms"][algo]
    seed = record["seed"]
    base_dir = record["base"]["run_dir"]
    dst = os.path.join(out_root, algo, f"seed{seed}")
    if os.path.exists(dst):
        raise FileExistsError(dst)
    goat = gse._final(base_dir, "goat").path
    tiger = gse._final(record["run"]["run_dir"], "tiger").path
    if gse.sha256(goat) != record["published"]["goat"]["sha256"] or gse.sha256(tiger) != record["published"]["tiger"]["sha256"]:
        raise ValueError(f"{algo}: goat or tiger does not match {results}")
    os.makedirs(os.path.join(dst, "checkpoints"))
    shutil.copy2(goat, os.path.join(dst, "checkpoints", record["published"]["goat"]["file"]))
    shutil.copy2(tiger, os.path.join(dst, "checkpoints", record["published"]["tiger"]["file"]))
    manifest = json.load(open(os.path.join(base_dir, "manifest.json")))
    manifest["tiger_lesson"] = {
        "results": results,
        "run": record["run"]["run_dir"],
        "decision": record["decision"],
        "tiger": {"file": f"checkpoints/{record['published']['tiger']['file']}", "network": record["published"]["tiger"]["network"],
                  "sha256": record["published"]["tiger"]["sha256"], "source": tiger},
    }
    with open(os.path.join(dst, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return dst


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sm = sub.add_parser("summary")
    sm.add_argument("--out", default=TIGER_LESSON1_JSON)
    sm.add_argument("--base-root", default=GOAT2_ROOT)
    pb = sub.add_parser("publish")
    pb.add_argument("--algos", nargs="+", default=list(PUBLISHED), choices=list(PUBLISHED))
    pb.add_argument("--out-root", default=PUBLISHED_ROOT)
    pb.add_argument("--results", default=TIGER_LESSON1_JSON)
    m = sub.add_parser("matches")
    m.add_argument("--phase", choices=list(ALL_PHASES), required=True)
    m.add_argument("--workers", type=int, default=12)
    q = sub.add_parser("quality")
    v = sub.add_parser("verdict")
    v.add_argument("--out", required=True)
    for sp in (m, q, v):
        sp.add_argument("--algos", nargs="+", default=list(PUBLISHED), choices=list(PUBLISHED))
        sp.add_argument("--base-root", default=PUBLISHED_ROOT)
        sp.add_argument("--candidate-root", default=TIGER1_ROOT)
        sp.add_argument("--namespace-prefix", default="tiger1")
        sp.add_argument("--eval-dir", default=EVAL_DIR)
    args = p.parse_args(argv)
    if args.cmd == "summary":
        write_summary(args.out, base_root=args.base_root)
        print(args.out)
        return
    if args.cmd == "publish":
        for algo in args.algos:
            print(package_published(algo, args.out_root, args.results))
        return
    os.makedirs(args.eval_dir, exist_ok=True)
    roots, prefix = candidate_roots(args.base_root, args.candidate_root), args.namespace_prefix
    if args.cmd == "matches":
        run_matches(args.phase, args.algos, args.workers, os.path.join(args.eval_dir, f"matches-{args.phase}.jsonl"), roots, prefix)
    elif args.cmd == "quality":
        out = run_quality(args.algos, args.eval_dir, roots)
        with open(os.path.join(args.eval_dir, "quality.json"), "w") as f:
            json.dump(out, f, indent=1)
    elif args.cmd == "verdict":
        res = verdict(args.eval_dir, args.algos, roots=roots, prefix=prefix)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps({a: res[a]["rule"] for a in args.algos}, indent=1))


if __name__ == "__main__":
    main()
