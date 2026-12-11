"""Evaluation of the safety fine-tune against the network it started from, with the controller's methods.

    python -m training.goat_safety_eval hang --run exact-guided/ppo/seed104 exact-guided-safety/ppo/seed104 --out hang.json
    python -m training.goat_safety_eval rate --run-dir runs/exact-guided-safety/ppo/seed104 --out rows.jsonl
    python -m training.goat_safety_eval table rows.jsonl [more.jsonl ...]

``hang`` is the hang audit: greedy goat decisions in games against the capture-first tiger, the random tiger and the anchors ab1-ab3
(evaluation may use the anchors; training never does). A decision "hangs" when the move played leaves a tiger capture while a safe move
existed. ``rate`` is the campaign protocol: 200 games per anchor, competitive openings, the same game seeds, written as arena rows;
``table`` fits them on the campaign's anchor ladder. Rows are never appended to a run's own ``eval.jsonl``.

The acceptance evaluation (``docs/lesson-rules.md``) adds, for each original network and its
fine-tune playing the identical seeded games:

    python -m training.goat_safety_eval matches --phase heldout|competitive|strong --algos ppo a2c ... --workers 12
    python -m training.goat_safety_eval quality --workers 12
    python -m training.goat_safety_eval verdict --out report.json

``matches`` keeps every game's score, so ``verdict`` can bootstrap the Elo difference over whole opening seeds (a resampled seed carries both
networks' results), and apply the acceptance rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .goat_safety_finetune import PUBLISHED, CaptureTiger
from .move_quality import POSITIONS as MOVE_QUALITY_POSITIONS

TIGERS = ("capture", "random", "ab1", "ab2", "ab3")


def _final(run_dir: str, role: str):
    from .evaluation.agents import list_checkpoints
    refs = [r for r in list_checkpoints(run_dir) if r.role in (role, "both")]
    return max(refs, key=lambda r: r.step)


def _hang_task(task: tuple):
    run_dir, tiger, first, n, mode = task
    from .baghchal import encoding
    from .baghchal.safe_mask import is_safe_goat_action
    from .evaluation.anchors import make_anchor
    from .evaluation.agents import make_player
    from .evaluation.play import play_game
    from .evaluation.players import RandomPlayer
    from .exact_score import shared
    score = shared()
    goat = make_player(_final(run_dir, "goat"), "goat", mode)
    opponent = CaptureTiger() if tiger == "capture" else RandomPlayer() if tiger == "random" else make_anchor(tiger)
    out: Counter = Counter()
    for i in range(first, first + n):
        res = play_game(goat, opponent, seed=10_000 + i, opening_plies=0, max_plies=600, trace=True)
        out["games"] += 1
        out["captures"] += res.captures
        for mover, state, action in res.trace:
            if mover != "goat":
                continue
            phase = "placement" if state.phase == "placement" else "movement"
            legal = encoding.get_legal_action_ids(state)
            safe = [a for a in legal if is_safe_goat_action(state, int(a))]
            out[f"decisions_{phase}"] += 1
            if not safe:
                out[f"no_safe_{phase}"] += 1
                continue
            out[f"with_safe_{phase}"] += 1
            if is_safe_goat_action(state, int(action)):
                continue
            out[f"hang_{phase}"] += 1
            chosen = score.result_class(encoding.apply_encoded_action(state, int(action)))
            best = max(score.result_class(encoding.apply_encoded_action(state, int(a))) for a in safe)
            out[f"hang_{phase}_" + ("free" if chosen >= best else "costly")] += 1
    return run_dir, tiger, out


def hang_audit(runs: list[str], games: int, workers: int, mode: str = "greedy") -> list[dict]:
    chunk = 5
    tasks = [(r, t, g, min(chunk, games - g), mode) for r in runs for t in TIGERS for g in range(0, games, chunk)]
    total: dict = {}
    with ProcessPoolExecutor(workers) as pool:
        for run_dir, tiger, c in pool.map(_hang_task, tasks):
            total.setdefault((run_dir, tiger), Counter()).update(c)
    keys = [f"{k}_{ph}" for k in ("decisions", "no_safe", "with_safe", "hang") for ph in ("placement", "movement")]
    keys += [f"hang_{ph}_{kind}" for ph in ("placement", "movement") for kind in ("free", "costly")]
    return [{"run": r, "tiger": t, "mode": mode, **{k: 0 for k in keys}, **c} for (r, t), c in sorted(total.items())]


def _rate_task(task: tuple) -> dict:
    from .evaluation import arena
    return arena._evaluate(task)


def rate(run_dir: str, out: str, games: int, workers: int, modes: list[str], roles: list[str], anchors: list[str]) -> None:
    from .evaluation.anchors import ANCHORS
    anchors = anchors or list(ANCHORS)
    done = set()
    if os.path.exists(out):
        done = {(r["run"], r["role"], r["mode"], r["opponent"]) for r in map(json.loads, open(out))}
    tasks = []
    for role in roles:
        ref = _final(run_dir, role)
        for mode in modes:
            if "+" in mode and role != "goat":
                continue
            for anchor in anchors:
                if (ref.run_id, role, mode, anchor) not in done:
                    tasks.append((ref, role, mode, anchor, games, 600, 4, "competitive"))
    with open(out, "a") as f, ProcessPoolExecutor(workers) as pool:
        for row in pool.map(_rate_task, tasks):
            f.write(json.dumps(row) + "\n")
            f.flush()


def table(files: list[str], fit_path: str = "results/anchors.jsonl.fit.json") -> list[dict]:
    from .analysis.collect import rate_rows
    rows = [json.loads(line) for path in files for line in open(path) if line.strip()]
    rows = [r for r in rows if r["games"] == 200 and r.get("opening_namespace") == "competitive"]
    with open(fit_path) as f:
        fit = json.load(f)
    # one set of rows per (run, role, mode): the most recent file wins if a cell appears twice
    return rate_rows(rows, fit)


# ----------------------------------------------------------------------------------------------------------------------
# acceptance evaluation: matches of the original and the fine-tune over identical seeded games

ORIGINAL, FINETUNED = "runs/exact-guided", "runs/exact-guided-safety"
STRONG = ("ab5", "ab6", "exact", "az-net")
PHASES = {                       # namespace, games per pairing
    "competitive": ("competitive", 200),
    "heldout": ("safety-heldout", 400),
    "strong": ("strong-tigers", 200),
}
MATCH_CHUNK = 25


def net_dir(algo: str, variant: str) -> str:
    return os.path.join(FINETUNED if variant == "finetuned" else ORIGINAL, algo, f"seed{PUBLISHED[algo]}")


def net_player(algo: str, variant: str, role: str):
    """The network under test as ``role``: ``original``, ``finetuned`` (greedy) or ``rule`` (the original with the one-ply safety rule)."""
    from .evaluation.agents import make_player
    return make_player(_final(net_dir(algo, variant), role), role, "greedy+tactical" if variant == "rule" else "greedy")


def opponent_player(name: str, role: str):
    """The opponent playing ``role`` (the side opposite the network under test). ``exact`` is the exact-score player with no random
    moves, ``az-net`` the exact-guided AlphaZero network (seed 102), the rest are the ladder's anchors."""
    if name == "exact":
        from .exact_players import ExactScorePlayer
        from .exact_score import shared
        return ExactScorePlayer(shared(), epsilon=0.0, mode="greedy")
    if name == "az-net":
        from .evaluation.agents import make_player
        return make_player(_final(net_dir("alphazero", "original"), role), role, "greedy")
    from .evaluation.anchors import make_anchor
    return make_anchor(name)


def _match_task(task: tuple) -> tuple:
    algo, variant, role, opponent, namespace, start, n = task
    from .baghchal import encoding
    from .baghchal.safe_mask import is_safe_goat_action
    from .evaluation.arena import game_seed
    from .evaluation.play import play_game
    me = net_player(algo, variant, role)
    other = opponent_player(opponent, "tiger" if role == "goat" else "goat")
    seed = game_seed(role, opponent, namespace)
    out = {"scores": [], "captures": [], "hangs": [], "safe": []}
    for i in range(start, start + n):
        goat, tiger = (me, other) if role == "goat" else (other, me)
        r = play_game(goat, tiger, seed=seed * 1_000_003 + i, max_plies=600, opening_plies=4, trace=role == "goat")
        out["scores"].append(1.0 if r.winner == role else 0.5 if r.winner is None else 0.0)
        out["captures"].append(r.captures)
        hangs = safe_n = 0
        for ply, (mover, state, action) in enumerate(r.trace or ()):
            if ply < 4 or mover != "goat" or state.phase != "placement":   # the 4 random opening plies are not the goat's choice
                continue
            legal = encoding.get_legal_action_ids(state)
            if not any(is_safe_goat_action(state, int(a)) for a in legal):
                continue
            safe_n += 1
            hangs += not is_safe_goat_action(state, int(action))
        out["hangs"].append(hangs)
        out["safe"].append(safe_n)
    return (algo, variant, role, opponent, namespace), out


def match_plan(phase: str, algos: list[str], only_variants: tuple | None = None) -> list[tuple]:
    from .evaluation.anchors import ANCHORS
    namespace, games = PHASES[phase]
    tasks = []
    for algo in algos:
        roles = ("goat", "tiger") if phase != "strong" or algo in ("alphazero", "muzero") else ("goat",)
        for role in roles:
            variants = ["original", "finetuned"] + (["rule"] if role == "goat" and phase != "heldout" else [])
            variants = [v for v in variants if only_variants is None or v in only_variants]
            for variant in variants:
                for opponent in (STRONG if phase == "strong" else ANCHORS):
                    tasks += [(algo, variant, role, opponent, namespace, g, min(MATCH_CHUNK, games - g)) for g in range(0, games, MATCH_CHUNK)]
    return tasks


def run_matches(phase: str, algos: list[str], workers: int, out: str, only_variants: tuple | None = None) -> None:
    total: dict = {}
    with ProcessPoolExecutor(workers) as pool:
        for key, res in pool.map(_match_task, match_plan(phase, algos, only_variants)):
            cell = total.setdefault(key, {k: [] for k in res})
            for k, v in res.items():
                cell[k] += v
    with open(out, "a") as f:
        for (algo, variant, role, opponent, namespace), cell in sorted(total.items()):
            f.write(json.dumps({"algo": algo, "variant": variant, "role": role, "opponent": opponent, "namespace": namespace,
                                "games": len(cell["scores"]), **cell}) + "\n")


def load_matches(paths: list[str]) -> dict:
    cells: dict = {}
    for path in paths:
        for line in filter(str.strip, open(path)):
            r = json.loads(line)
            cells[(r["algo"], r["variant"], r["role"], r["opponent"], r["namespace"])] = r
    return cells


# ----------------------------------------------------------------------------------------------------------------------
# ratings and the paired bootstrap


def fit_rating(role: str, points: dict, games: dict, ladder: dict) -> float:
    """The maximum-likelihood Elo of an agent from its points against the anchors (the fit ``rate_agent`` makes, no interval)."""
    from .evaluation import elo
    rows = []
    for anchor in points:
        s = points[anchor] / games[anchor]
        rows.append({"goat": "agent", "tiger": anchor, "goat_score": s, "games": games[anchor]} if role == "goat"
                    else {"goat": anchor, "tiger": "agent", "goat_score": 1.0 - s, "games": games[anchor]})
    fixed = {a: float(ladder["ratings"][a]) for a in points}
    return float(elo.fit_elo(rows, fixed=fixed, role_offset=float(ladder["role_offset"]), prior_games=1.0)["ratings"]["agent"])


def paired_elo_difference(role: str, original: dict, finetuned: dict, ladder: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Elo(fine-tune) - Elo(original) with a 95% interval from a bootstrap that resamples whole opening seeds: for each anchor a game index is
    drawn with replacement and both networks' scores of that game are taken together. ``original`` and ``finetuned`` map an anchor to the
    per-game scores of the identical seeded games."""
    anchors = sorted(original)
    arrays = {a: (np.asarray(original[a], float), np.asarray(finetuned[a], float)) for a in anchors}
    games = {a: len(arrays[a][0]) for a in anchors}
    for a in anchors:
        if len(arrays[a][1]) != games[a]:
            raise ValueError("the two networks must play the same games")
    point = fit_rating(role, {a: arrays[a][1].sum() for a in anchors}, games, ladder) - \
        fit_rating(role, {a: arrays[a][0].sum() for a in anchors}, games, ladder)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        po, pf = {}, {}
        for a in anchors:
            idx = rng.integers(games[a], size=games[a])
            po[a], pf[a] = arrays[a][0][idx].sum(), arrays[a][1][idx].sum()
        draws.append(fit_rating(role, pf, games, ladder) - fit_rating(role, po, games, ladder))
    return {"difference": point, "ci_lo": float(np.percentile(draws, 2.5)), "ci_hi": float(np.percentile(draws, 97.5))}


def cell_scores(cells: dict, algo: str, variant: str, role: str, namespace: str, anchors) -> dict:
    return {a: cells[(algo, variant, role, a, namespace)]["scores"] for a in anchors}


def rated(cells: dict, ladder: dict, algo: str, variant: str, role: str, namespace: str, anchors, n_boot: int = 1000) -> dict:
    """Calibrated Elo with the campaign's interval (``rate_agent``'s parametric bootstrap) from a cell's games."""
    from .analysis import ratings as rt
    scores = {a: (float(np.sum(cells[(algo, variant, role, a, namespace)]["scores"])), len(cells[(algo, variant, role, a, namespace)]["scores"]))
              for a in anchors}
    res = rt.rate_agent(role, scores, ladder, n_boot=n_boot, rng=np.random.default_rng(0))
    return {"elo": res["rating"], "ci_lo": res["ci"][0], "ci_hi": res["ci"][1], "saturated": res["saturated"]}


# ----------------------------------------------------------------------------------------------------------------------
# move quality (training.move_quality eval on the tracked position sets)

POSITIONS = MOVE_QUALITY_POSITIONS


def quality_command(role: str, paths: list[str]) -> tuple[list[str], dict]:
    """The command line and environment of one ``training.move_quality eval`` process over ``paths``."""
    repository = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "OMP_NUM_THREADS": "1",
           "PYTHONPATH": os.pathsep.join(p for p in (repository, os.environ.get("PYTHONPATH", "")) if p)}
    return [sys.executable, "-m", "training.move_quality", "eval", POSITIONS[role], role, *paths], env
_QUALITY_LINE = re.compile(r"^(?P<path>.+?): drop (?P<drop>[\d.]+)% \[\+-(?P<half>[\d.]+)\]\s+\((?P<stages>.*)\)$")


def checkpoint_path(algo: str, variant: str, role: str) -> str:
    return _final(net_dir(algo, "finetuned" if variant == "finetuned" else "original"), role).path


def run_quality(workers: int, out_dir: str, algos: list[str], variants: tuple = ("original", "finetuned")) -> dict:
    """Class-drop rates of every original and fine-tuned network: ``{(algo, variant, role): {"drop", "half", "stages"}}``.
    ``training.move_quality`` runs one process per checkpoint (at most 12)."""
    results = {}
    for role in ("goat", "tiger"):
        keys = [(a, v) for a in algos for v in variants]
        paths = [os.path.abspath(checkpoint_path(a, v, role)) for a, v in keys]
        command, env = quality_command(role, paths)
        proc = subprocess.run(command, capture_output=True, text=True, env=env)
        with open(os.path.join(out_dir, f"quality-{role}.txt"), "w") as f:
            f.write(proc.stdout + proc.stderr)
        by_path = {}
        for line in proc.stdout.splitlines():
            m = _QUALITY_LINE.match(line.strip())
            if m:
                stages = {name.strip(): float(v) for name, v in re.findall(r"([a-z][a-z0-9 -]*?)\s+([\d.]+)%", m["stages"])}
                by_path[os.path.abspath(m["path"])] = {"drop": float(m["drop"]), "half": float(m["half"]), "stages": stages}
        for (a, v), path in zip(keys, paths):
            results[(a, v, role)] = by_path[path]
    return results


# ----------------------------------------------------------------------------------------------------------------------
# the acceptance rule


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def accept(algo: str, goat_diff: dict, tiger_diff: dict | None, hangs: dict, quality: dict) -> dict:
    """Apply the rule of safety-acceptance.md to one algorithm: (a) goat strength, (b) tiger strength (AlphaZero and MuZero), (c) hangs,
    (d) move quality. Each condition is ``{"pass": bool, ...}``; the network is accepted when all that apply pass."""
    def strength(d):
        return {"pass": bool(d["ci_hi"] >= 0 and d["difference"] >= -10), **d}
    result = {"a": strength(goat_diff)}
    result["b"] = strength(tiger_diff) if tiger_diff is not None else {"pass": True, "applies": False}
    drops = {k: v["after"] < v["before"] or v["after"] == v["before"] == 0 for k, v in hangs.items()}
    result["c"] = {"pass": all(drops.values()), "hangs": hangs}
    rise = {"goat": quality["goat"]["finetuned"]["drop"] - quality["goat"]["original"]["drop"]}
    if tiger_diff is not None:
        rise["tiger"] = quality["tiger"]["finetuned"]["drop"] - quality["tiger"]["original"]["drop"]
    result["d"] = {"pass": all(v <= 1.0 for v in rise.values()), "rise_points": rise}
    result["accepted"] = all(result[c]["pass"] for c in "abcd")
    return result


def package_round(algo: str, rnd: int, source_root: str, out_root: str, seed: int | None = None) -> str:
    """Package the network after ``rnd`` rounds of training (``rounds/round<rnd>.pt`` of a fine-tune run) as a run directory of the same
    format under ``out_root`` (``<out_root>/<algo>/seed<N>``), so that ``list_checkpoints`` and ``make_player`` read it. The source run is
    not touched; the manifest is the source's with the arm renamed to the root's name and a ``packaged_round`` entry added."""
    import shutil
    seed = PUBLISHED[algo] if seed is None else seed
    src = os.path.join(source_root, algo, f"seed{seed}")
    snapshot = os.path.join(src, "rounds", f"round{rnd}.pt")
    if not os.path.exists(snapshot):
        raise FileNotFoundError(snapshot)
    dst = os.path.join(out_root, algo, f"seed{seed}")
    if os.path.exists(dst):
        raise FileExistsError(dst)
    names = os.listdir(os.path.join(src, "checkpoints"))
    os.makedirs(os.path.join(dst, "checkpoints"))
    final = next(n for n in names if re.match(r"^(net|goat)_step\d+\.pt$", n))
    shutil.copy2(snapshot, os.path.join(dst, "checkpoints", final))
    for n in names:
        if n.startswith("tiger_step"):               # a separate tiger file (PPO, A2C) stays as published
            shutil.copy2(os.path.join(src, "checkpoints", n), os.path.join(dst, "checkpoints", n))
    manifest = json.load(open(os.path.join(src, "manifest.json")))
    manifest["arm"] = os.path.basename(os.path.normpath(out_root))
    ft = manifest["finetune"]
    ft["packaged_round"] = {"trained_rounds": rnd, "source": snapshot, "source_sha256": sha256(snapshot),
                            "of_total_rounds": len(ft["rounds"]), "source_run": src}
    ft["output_checkpoint"] = {"path": os.path.join(dst, "checkpoints", final), "sha256": sha256(os.path.join(dst, "checkpoints", final))}
    with open(os.path.join(dst, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return dst


def pct(a: int, b: int) -> float:
    return a / b if b else float("nan")


def wdl(cell: dict) -> tuple:
    s = cell["scores"]
    return int(sum(x == 1.0 for x in s)), int(sum(x == 0.5 for x in s)), int(sum(x == 0.0 for x in s))


def verdict(eval_dir: str, algos: list[str], n_boot: int, fit_path: str = "results/anchors.jsonl.fit.json", base_dir: str | None = None) -> dict:
    """Everything the acceptance rule needs, from the files ``matches``, ``hang`` and ``quality`` wrote in ``eval_dir``."""
    from .evaluation.anchors import ANCHORS
    with open(fit_path) as f:
        ladder = json.load(f)
    dirs = [d for d in (base_dir, eval_dir) if d]      # later directories overlay earlier ones: the originals' games come from the base
    cells = load_matches([os.path.join(d, f"matches-{p}.jsonl") for d in dirs for p in PHASES if os.path.exists(os.path.join(d, f"matches-{p}.jsonl"))])
    quality = {}
    for d in dirs:
        quality.update({tuple(k.split("|")): v for k, v in json.load(open(os.path.join(d, "quality.json"))).items()})
    out: dict = {}
    for algo in algos:
        roles = ("goat", "tiger") if algo in ("alphazero", "muzero") else ("goat",)
        info: dict = {"heldout": {}, "competitive": {}, "strong": {}}
        for role in ("goat", "tiger"):
            for phase in ("heldout", "competitive"):
                ns = PHASES[phase][0]
                variants = ["original", "finetuned"] + (["rule"] if role == "goat" and phase == "competitive" else [])
                info[phase][role] = {v: rated(cells, ladder, algo, v, role, ns, ANCHORS, n_boot) for v in variants}
            ns = PHASES["heldout"][0]
            info["heldout"][role]["paired"] = paired_elo_difference(
                role, cell_scores(cells, algo, "original", role, ns, ANCHORS), cell_scores(cells, algo, "finetuned", role, ns, ANCHORS),
                ladder, n_boot=2000, seed=0)
        ns = PHASES["strong"][0]
        for role in roles:
            for variant in ("original", "finetuned") + (("rule",) if role == "goat" else ()):
                for opp in STRONG:
                    c = cells[(algo, variant, role, opp, ns)]
                    w, d, l = wdl(c)
                    info["strong"].setdefault(role, {}).setdefault(variant, {})[opp] = {
                        "wins": w, "draws": d, "losses": l, "captured_per_game": float(np.mean(c["captures"])),
                        "hangs": int(sum(c["hangs"])), "placement_with_safe": int(sum(c["safe"]))}
        # hangs: the capture tiger from the hang audit, and the strongest tigers pooled
        rows = [r for d in dirs if os.path.exists(os.path.join(d, f"hang100-{algo}.json")) for r in json.load(open(os.path.join(d, f"hang100-{algo}.json")))]
        by = {}
        for r in rows:
            by[("finetuned" if "exact-guided-safety" in r["run"] else "original", r["tiger"])] = r
        hangs = {"capture": {"before": by[("original", "capture")]["hang_placement"], "after": by[("finetuned", "capture")]["hang_placement"]}}
        for key, v in hangs.items():
            n0, n1 = by[("original", key)]["with_safe_placement"], by[("finetuned", key)]["with_safe_placement"]
            v.update(decisions_before=n0, decisions_after=n1)
            v["before"], v["after"] = pct(v["before"], n0), pct(v["after"], n1)
        pooled = {v: (sum(info["strong"]["goat"][v][o]["hangs"] for o in STRONG), sum(info["strong"]["goat"][v][o]["placement_with_safe"] for o in STRONG))
                  for v in ("original", "finetuned")}
        hangs["strongest (pooled)"] = {"before": pct(*pooled["original"]), "after": pct(*pooled["finetuned"]),
                                       "decisions_before": pooled["original"][1], "decisions_after": pooled["finetuned"][1]}
        info["hang_audit"] = {t: {v: {"hangs": by[(v, t)]["hang_placement"], "with_safe": by[(v, t)]["with_safe_placement"]}
                                  for v in ("original", "finetuned")} for t in TIGERS}
        info["hang_strong_per_tiger"] = {o: {v: pct(info["strong"]["goat"][v][o]["hangs"], info["strong"]["goat"][v][o]["placement_with_safe"])
                                             for v in ("original", "finetuned")} for o in STRONG}
        q = {role: {v: quality[(algo, v, role)] for v in ("original", "finetuned")} for role in ("goat", "tiger")}
        info["quality"] = q
        tiger_diff = info["heldout"]["tiger"]["paired"] if "tiger" in roles else None
        info["rule"] = accept(algo, info["heldout"]["goat"]["paired"], tiger_diff, hangs, q)
        if algo in ("ppo", "a2c"):
            a = sha256(checkpoint_path(algo, "original", "tiger"))
            b = sha256(checkpoint_path(algo, "finetuned", "tiger"))
            info["identity"] = {"tiger_sha256_original": a, "tiger_sha256_finetuned": b, "identical": a == b}
            info["rule"]["accepted"] = bool(info["rule"]["accepted"] and a == b)
        out[algo] = info
    out["accepted_all"] = all(out[a]["rule"]["accepted"] for a in algos)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# lesson 1's goats: a tracked results file and the run directories lesson 2 starts from (the game publishes the goats after lesson 2,
# from ``runs/exact-guided-published``; see ``goat_lesson2_eval``)

GOAT_SAFETY_JSON = "results/exact-guided/goat-safety.json"
LESSON1_ROOT = "runs/exact-guided-lesson1"
FALLBACK_EVALS = {"muzero": (("round 1", "runs/exact-guided-safety-r1/_eval"), ("round 2", "runs/exact-guided-safety-r2/_eval"))}
_CHECKPOINT = re.compile(r"^(goat|tiger|net)_step(\d+)\.pt$")


def _latest_file(run_dir: str, role: str) -> tuple:
    """(path, step) of the highest-step checkpoint that plays ``role`` in a run directory, found by file name alone."""
    ckdir = os.path.join(run_dir, "checkpoints")
    found = [(int(m.group(2)), os.path.join(ckdir, n)) for n in os.listdir(ckdir) if (m := _CHECKPOINT.match(n)) and m.group(1) in (role, "net")]
    step, path = max(found)
    return path, step


def _checked(entry: dict, path: str) -> dict:
    """A manifest's record of a file as ``{path, sha256}``, after checking that the file still has that hash."""
    actual = sha256(path)
    if actual != entry["sha256"]:
        raise ValueError(f"{path} does not match the hash its manifest recorded")
    return {"path": path, "sha256": actual}


def _rounded(value, digits: int = 4):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    return value


def _history_entry(label: str, info: dict) -> dict:
    rule = info["rule"]
    return {"network": label, "accepted": bool(rule["accepted"]), "failed": [c for c in "abcd" if not rule[c]["pass"]],
            "goat_paired": info["heldout"]["goat"]["paired"], "tiger_paired": info["heldout"]["tiger"]["paired"],
            "hangs": rule["c"]["hangs"], "class_drop_rise_points": rule["d"]["rise_points"]}


def summary(eval_dir: str = "runs/exact-guided-safety/_eval", original_root: str = "runs/exact-guided", safety_root: str = "runs/exact-guided-safety",
            published_root: str = LESSON1_ROOT, fallbacks: dict | None = None, seeds: dict | None = None) -> dict:
    """The tracked record of the goat-safety fine-tunes, from the acceptance evaluation's ``verdict.json`` and the fine-tune manifests.

    For each algorithm: the source checkpoints with their hashes, the fine-tune settings and CPU time, the acceptance rule's conditions with
    their numbers, the same conditions for the network as published (the fine-tuned goat with the original tiger), the hang rates, the held-out
    paired goat Elo difference, the campaign-protocol goat ratings (original, fine-tuned and the original with the one-ply rule, which is a
    reference), the goat class-drop rates and the class-drop rate of the original tiger. The published goat is the fine-tuned network and the published tiger is the original one, so
    the tiger conditions hold by identity. A network that failed the rule as a whole (MuZero's tiger) lists the rounds that were tried."""
    seeds = seeds or PUBLISHED
    fallbacks = FALLBACK_EVALS if fallbacks is None else fallbacks
    verdicts = json.load(open(os.path.join(eval_dir, "verdict.json")))
    evaluation = {"verdict": {"path": os.path.join(eval_dir, "verdict.json"), "sha256": sha256(os.path.join(eval_dir, "verdict.json"))},
                  "games": {p: {"path": os.path.join(eval_dir, f"matches-{p}.jsonl"), "sha256": sha256(os.path.join(eval_dir, f"matches-{p}.jsonl"))}
                            for p in sorted(PHASES)}}
    out: dict = {}
    for algo, seed in seeds.items():
        v = verdicts[algo]
        safety_dir = os.path.join(safety_root, algo, f"seed{seed}")
        original_dir = os.path.join(original_root, algo, f"seed{seed}")
        manifest = json.load(open(os.path.join(safety_dir, "manifest.json")))
        ft = manifest["finetune"]
        goat_source = _checked(ft["source"], ft["source"]["checkpoint"])
        goat_fine = _checked(ft["output_checkpoint"], ft["output_checkpoint"]["path"])
        tiger_path, tiger_step = _latest_file(original_dir, "tiger")
        tiger_original = {"path": tiger_path, "sha256": sha256(tiger_path)}
        step = int(ft["source"]["step"])
        rule = v["rule"]
        goat_rise = rule["d"]["rise_points"]["goat"]
        as_published = {
            "a": rule["a"],
            "b": {"pass": True, "applies": False, "by": "identity", "tiger_sha256_original": tiger_original["sha256"],
                  "note": "the published tiger is the original network, so its strength is unchanged"},
            "c": rule["c"],
            "d": {"pass": bool(goat_rise <= 1.0), "rise_points": {"goat": goat_rise}},
        }
        as_published["accepted"] = all(as_published[c]["pass"] for c in "abcd")
        entry = {
            "seed": seed,
            "sources": {"goat_original": goat_source, "goat_finetuned": goat_fine, "tiger_original": tiger_original,
                        "goat_original_step": step, "tiger_original_step": tiger_step},
            "finetune": {"settings": ft["settings"], "trained": ft["trained"], "rounds": len(ft["rounds"]),
                         "states": {k: ft["state_counts"][k] for k in ("states", "goat", "tiger", "train", "heldout")},
                         "cpu_seconds": ft["cpu_seconds"], "wall_seconds": ft.get("wall_seconds"), "git_commit": ft.get("git_commit"),
                         "command": ft.get("command"), "manifest": {"path": os.path.join(safety_dir, "manifest.json"),
                                                                    "sha256": sha256(os.path.join(safety_dir, "manifest.json"))}},
            "published": {"run_dir": os.path.join(published_root, algo, f"seed{seed}"), "step": step,
                          "goat": {"file": f"goat_step{step}.pt", "network": "fine-tuned", "sha256": goat_fine["sha256"]},
                          "tiger": {"file": f"tiger_step{step}.pt", "network": "original", "sha256": tiger_original["sha256"]}},
            "acceptance": {"fine_tune": {**{c: rule[c] for c in "abcd"}, "accepted": bool(rule["accepted"]),
                                         "failed": [c for c in "abcd" if not rule[c]["pass"]]},
                           "as_published": as_published},
            "hangs": {"capture": rule["c"]["hangs"]["capture"], "strongest": rule["c"]["hangs"]["strongest (pooled)"],
                      "strongest_per_tiger": v["hang_strong_per_tiger"], "audit": v["hang_audit"]},
            "heldout_goat": v["heldout"]["goat"],
            "campaign_goat": v["competitive"]["goat"],
            "strongest_goat": v["strong"]["goat"],
            "class_drop_goat": v["quality"]["goat"],
            # the published tiger is the original network, so its move quality is the original's
            "class_drop_tiger": {"original": v["quality"]["tiger"]["original"]},
        }
        if algo in ("alphazero", "muzero"):
            entry["shared_finetune_tiger_not_published"] = {"heldout": v["heldout"]["tiger"], "campaign": v["competitive"]["tiger"],
                                                           "class_drop": v["quality"]["tiger"]}
        if algo in ("ppo", "a2c"):
            entry["identity"] = v["identity"]
        if not rule["accepted"] or algo in fallbacks:
            history = [_history_entry(label, json.load(open(os.path.join(d, "verdict.json")))[algo]) for label, d in fallbacks.get(algo, ())]
            history.append(_history_entry("final (round 3)", v))
            entry["fine_tune_history"] = {
                "rounds": history,
                "safety_only_variant": "not run",
                "decision": "the shared fine-tune failed the rule at condition (b); the published goat is the final fine-tuned network and the published tiger is the original, "
                            "so (b) holds by identity, as for PPO and A2C"}
        out[algo] = entry
    return {
        "generated_by": "python -m training.goat_safety_eval summary",
        "rule": {"a": "held-out paired goat Elo difference: 95% interval not entirely below 0 and point estimate at least -10",
                 "b": "the same for the tiger (AlphaZero and MuZero; holds by identity for a tiger that is the original)",
                 "c": "hang rate falls against the capture tiger and against the strongest tigers",
                 "d": "goat class-drop rate rises by at most 1 point"},
        "protocol": {"heldout": "400 games per anchor and role, openings namespace safety-heldout, identical seeded games, paired bootstrap over opening seeds",
                     "campaign": "200 games per anchor, competitive openings, greedy, 7 anchors, 4 random opening plies",
                     "strongest": "200 games each against ab5, ab6, the exact-score tiger and the exact-guided AlphaZero tiger network"},
        "evaluation": evaluation,
        "algorithms": _rounded(out),
    }


def write_summary(path: str = GOAT_SAFETY_JSON, **kwargs) -> dict:
    data = summary(**kwargs)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    return data


def package_published(algo: str, original_root: str, safety_root: str, out_root: str, seed: int | None = None, results: str = GOAT_SAFETY_JSON) -> str:
    """The run directory of the network the game publishes: the fine-tuned goat and the original tiger, in the format ``list_checkpoints`` reads.

    ``goat_step<step>.pt`` is the fine-tuned goat checkpoint and ``tiger_step<step>.pt`` the original tiger's (for AlphaZero and MuZero, whose one
    network plays both sides, the fine-tuned and the original network checkpoint). The manifest is the original run's with the arm kept as
    ``exact-guided`` and a ``goat_finetune`` block that names the safety run, the results file and both files' hashes. The sources are not touched."""
    import shutil
    seed = PUBLISHED[algo] if seed is None else seed
    safety_dir = os.path.join(safety_root, algo, f"seed{seed}")
    original_dir = os.path.join(original_root, algo, f"seed{seed}")
    dst = os.path.join(out_root, algo, f"seed{seed}")
    if os.path.exists(dst):
        raise FileExistsError(dst)
    safety = json.load(open(os.path.join(safety_dir, "manifest.json")))
    ft = safety["finetune"]
    original_manifest_path = os.path.join(original_dir, "manifest.json")
    if sha256(original_manifest_path) != safety["source_manifest_sha256"]:
        raise ValueError("the original run's manifest is not the one the fine-tune started from")
    goat = _checked(ft["output_checkpoint"], ft["output_checkpoint"]["path"])
    goat_source = _checked(ft["source"], ft["source"]["checkpoint"])
    step = int(ft["source"]["step"])
    tiger_path, tiger_step = _latest_file(original_dir, "tiger")
    if tiger_step != step:
        raise ValueError("the original goat and tiger files are from different steps")
    os.makedirs(os.path.join(dst, "checkpoints"))
    shutil.copy2(goat["path"], os.path.join(dst, "checkpoints", f"goat_step{step}.pt"))
    shutil.copy2(tiger_path, os.path.join(dst, "checkpoints", f"tiger_step{step}.pt"))
    manifest = json.load(open(original_manifest_path))
    manifest["arm"] = "exact-guided"
    manifest["goat_finetune"] = {
        "safety_run": safety_dir, "results": results, "step": step,
        "goat": {"file": f"checkpoints/goat_step{step}.pt", "network": "fine-tuned", "sha256": goat["sha256"], "source": goat["path"],
                 "original_sha256": goat_source["sha256"]},
        "tiger": {"file": f"checkpoints/tiger_step{step}.pt", "network": "original", "sha256": sha256(tiger_path), "source": tiger_path},
        "note": "the goat was given a short extra lesson on not leaving goats to be captured; the tiger is the original network of the arm"}
    with open(os.path.join(dst, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return dst


def sample_states(count: int, seed: int = 0) -> list:
    """Positions from random games (any side to move), each as a live ``GameState``."""
    from .baghchal import encoding, rules
    rng = np.random.default_rng(seed)
    states = []
    while len(states) < count:
        state = rules.create_initial_state()
        for _ in range(int(rng.integers(0, 80))):
            legal = encoding.get_legal_action_ids(state)
            if state.status != "playing" or not legal:
                break
            state = encoding.apply_encoded_action(state, int(legal[int(rng.integers(len(legal)))]))
        if state.status == "playing":
            states.append(state)
    return states


def check_published(run_dir: str, original_dir: str, safety_dir: str, positions: int = 200, seed: int = 0) -> dict:
    """What the evaluation sees in a published run directory: the goat plays as the fine-tuned network and the tiger as the original, exactly.

    Over ``positions`` random positions it compares the policy logits and the greedy move of each role with those of the network it must
    equal, and (to show the files differ) the published goat with the original goat."""
    import torch
    from .algorithms import common
    from .baghchal import encoding
    from .evaluation.agents import list_checkpoints, make_player
    refs = list_checkpoints(run_dir)

    def pick(root: str, role: str):
        return max((r for r in list_checkpoints(root) if r.role in (role, "both")), key=lambda r: r.step)

    published = {role: max((r for r in refs if r.role in (role, "both")), key=lambda r: r.step) for role in ("goat", "tiger")}
    expected = {"goat": pick(safety_dir, "goat"), "tiger": pick(original_dir, "tiger")}
    original_goat = pick(original_dir, "goat")
    states = sample_states(positions, seed)
    obs = torch.from_numpy(np.stack([encoding.encode_state(s) for s in states]).astype(np.float32))

    def logits(ref):
        with torch.no_grad():
            return common.load_checkpoint(ref.path, "cpu").policy(obs).numpy()

    def moves(ref, role):
        player = make_player(ref, role, "greedy")
        rng = np.random.default_rng(0)
        out = []
        for s in states:
            if s.current == role:
                out.append(int(player.act(s, encoding.get_legal_action_ids(s), rng)))
        return out

    result = {"positions": positions, "arm": sorted({r.arm for r in refs})}
    for role in ("goat", "tiger"):
        result[role] = {"file": os.path.basename(published[role].path),
                        "max_logit_difference_to_expected": float(np.max(np.abs(logits(published[role]) - logits(expected[role])))),
                        "same_greedy_moves_as_expected": moves(published[role], role) == moves(expected[role], role),
                        "greedy_moves_compared": len(moves(expected[role], role))}
    result["goat"]["max_logit_difference_to_original_goat"] = float(np.max(np.abs(logits(published["goat"]) - logits(original_goat))))
    result["goat"]["same_greedy_moves_as_original"] = moves(published["goat"], "goat") == moves(original_goat, "goat")
    return result


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hang")
    h.add_argument("--run", nargs="+", required=True, help="run directories under runs/")
    h.add_argument("--games", type=int, default=20)
    h.add_argument("--workers", type=int, default=8)
    h.add_argument("--mode", default="greedy")
    h.add_argument("--out", required=True)
    r = sub.add_parser("rate")
    r.add_argument("--run-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--games", type=int, default=200)
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--modes", nargs="+", default=["greedy"])
    r.add_argument("--roles", nargs="+", default=["goat", "tiger"])
    r.add_argument("--anchors", nargs="+", default=None)
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    m = sub.add_parser("matches")
    m.add_argument("--phase", choices=sorted(PHASES), required=True)
    m.add_argument("--algos", nargs="+", default=list(PUBLISHED))
    m.add_argument("--workers", type=int, default=12)
    m.add_argument("--out-dir", default="runs/exact-guided-safety/_eval")
    m.add_argument("--variants", nargs="+", default=None, choices=["original", "finetuned", "rule"])
    q = sub.add_parser("quality")
    q.add_argument("--algos", nargs="+", default=list(PUBLISHED))
    q.add_argument("--out-dir", default="runs/exact-guided-safety/_eval")
    q.add_argument("--variants", nargs="+", default=["original", "finetuned"], choices=["original", "finetuned"])
    pk = sub.add_parser("package")
    pk.add_argument("--algo", required=True, choices=list(PUBLISHED))
    pk.add_argument("--round", type=int, required=True)
    pk.add_argument("--source-root", default="runs/exact-guided-safety")
    pk.add_argument("--out-root", required=True)
    sm = sub.add_parser("summary", help="write the tracked results file of the goat-safety fine-tunes (never edit it by hand)")
    sm.add_argument("--eval-dir", default="runs/exact-guided-safety/_eval")
    sm.add_argument("--out", default=GOAT_SAFETY_JSON)
    pb = sub.add_parser("publish", help="build the run directories of lesson 1's networks (the fine-tuned goat with the original tiger), "
                                        "which lesson 2 starts from")
    pb.add_argument("--algos", nargs="+", default=list(PUBLISHED), choices=list(PUBLISHED))
    pb.add_argument("--out-root", default=LESSON1_ROOT)
    pb.add_argument("--positions", type=int, default=200)
    v = sub.add_parser("verdict")
    v.add_argument("--algos", nargs="+", default=list(PUBLISHED))
    v.add_argument("--eval-dir", default="runs/exact-guided-safety/_eval")
    v.add_argument("--n-boot", type=int, default=1000)
    v.add_argument("--out", required=True)
    v.add_argument("--base-dir", default=None, help="a directory whose games, hangs and quality are used where --eval-dir has none (the originals)")
    for sp in (m, q, v):
        sp.add_argument("--finetuned-root", default=None, help="runs root of the 'finetuned' variant (default runs/exact-guided-safety)")
    for sp in (h, r):
        sp.add_argument("--finetuned-root", default=None)
    args = p.parse_args(argv)
    if getattr(args, "finetuned_root", None):
        global FINETUNED
        FINETUNED = args.finetuned_root
    if args.cmd == "hang":
        rows = hang_audit([os.path.join("runs", r) for r in args.run], args.games, args.workers, args.mode)
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)
        for row in rows:
            dp, wp = row["decisions_placement"], max(row["with_safe_placement"], 1)
            print(f"{os.path.relpath(row['run'], 'runs'):38s} vs {row['tiger']:7s} placement hangs {row['hang_placement']:3d}/{wp:4d} "
                  f"= {row['hang_placement'] / wp:6.1%}  movement {row['hang_movement']}/{row['with_safe_movement']}  "
                  f"goats lost/game {row['captures'] / row['games']:.2f}")
    elif args.cmd == "matches":
        os.makedirs(args.out_dir, exist_ok=True)
        run_matches(args.phase, args.algos, args.workers, os.path.join(args.out_dir, f"matches-{args.phase}.jsonl"),
                    tuple(args.variants) if args.variants else None)
    elif args.cmd == "quality":
        os.makedirs(args.out_dir, exist_ok=True)
        res = run_quality(1, args.out_dir, args.algos, tuple(args.variants))
        with open(os.path.join(args.out_dir, "quality.json"), "w") as f:
            json.dump({"|".join(k): v for k, v in res.items()}, f, indent=1)
    elif args.cmd == "verdict":
        with open(args.out, "w") as f:
            json.dump(verdict(args.eval_dir, args.algos, args.n_boot, base_dir=args.base_dir), f, indent=1)
    elif args.cmd == "summary":
        write_summary(args.out, eval_dir=args.eval_dir)
        print(args.out)
    elif args.cmd == "publish":
        for algo in args.algos:
            dst = package_published(algo, ORIGINAL, "runs/exact-guided-safety", args.out_root)
            seed = PUBLISHED[algo]
            print(dst, json.dumps(check_published(dst, os.path.join(ORIGINAL, algo, f"seed{seed}"),
                                                  os.path.join("runs/exact-guided-safety", algo, f"seed{seed}"), args.positions)))
    elif args.cmd == "package":
        print(package_round(args.algo, args.round, args.source_root, args.out_root))
    elif args.cmd == "rate":
        rate(args.run_dir, args.out, args.games, args.workers, args.modes, args.roles, args.anchors)
    else:
        for r in table(args.files):
            print(f"{r['run']:40s} {r['role']:5s} {r['mode']:16s} {r['rating']:6.0f} [{r['ci_lo']:.0f}, {r['ci_hi']:.0f}]")


if __name__ == "__main__":
    main()
