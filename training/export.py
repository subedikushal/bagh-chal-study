"""Export the trained agents to the browser game.

    python -m training.export --runs runs --results results --out public/models

For every algorithm the *representative chain* of the arm (the seed whose mean of goat and tiger rating is the median
over seeds) is exported: its final goat and tiger policy heads as ONNX (``observation`` [batch, 54] -> ``logits`` [batch,
650]; the browser plays the masked argmax, exactly the "greedy" mode that the evaluation rates), each verified against PyTorch and
checksummed. With ``--goat-lessons results/exact-guided/goat-lesson2.json`` (the exact-guided arm) each goat is instead the one in
``runs/exact-guided-published``, after its two extra lessons; with ``--tiger-lessons results/exact-guided/tiger-lesson1.json`` each
tiger is also the one in ``runs/exact-guided-published``, after its extra lesson. ``registry.json`` lists the learners with their measured strength (mean over seeds, and the shipped checkpoint's
own rating) and the alpha-beta reference players of the calibration ladder (searched in the browser, no model file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

import numpy as np
import torch

from .algorithms import DISPLAY_NAMES, common
from .baghchal import encoding, rules
from .evaluation.agents import list_checkpoints
from .analysis import tables

OBSERVATION_SCHEMA = "baghchal-observation"
ACTION_SCHEMA = "baghchal-action"
# Published weights smaller than this in magnitude are set to exactly zero (see ``flush_small_weights``).
SMALL_WEIGHT = 1e-30

SUMMARY = {
    "a2c": "Advantage actor-critic policy network: plays its most likely move, with no lookahead.",
    "ppo": "Proximal policy optimisation network: plays its most likely move, with no lookahead.",
    "alphazero": "The policy head of a self-play AlphaZero network: plays its most likely move (the search that trained it is not run in the browser).",
    "muzero": "The policy head of a self-play MuZero network: plays its most likely move (the model and search that trained it are not run in the browser).",
}
# What the exact-guided arm of each algorithm uses the solved game for is read from its ``EXACT_GUIDED`` argv, so these texts follow
# the arm's settings: the teaching labels are named only for an algorithm taught by the exact score, and a training opponent only for
# one that plays the exact-score player (``--exact-opponent-weight``) or its trap player (``--trap-frac``).
EXACT_GUIDED_SUMMARY_TEMPLATE = {
    "ppo": "PPO network trained with the solved game {uses}: plays its most likely move, with no lookahead.",
    "a2c": "A2C network trained with the solved game {uses}: plays its most likely move, with no lookahead.",
    "alphazero": "The policy head of an AlphaZero network trained with the solved game {uses}: plays its most likely move (the search that trained it is not run in the browser).",
    "muzero": "The policy head of a MuZero network trained with the solved game {uses}: plays its most likely move (the model and search that trained it are not run in the browser).",
}


def _exact_guided_use(algorithm: str) -> tuple[str, bool, bool]:
    """What the solved game is to ``algorithm`` in the exact-guided arm: the rewards or the search's leaf values, whether it
    supplies teaching labels, whether it supplies a training opponent."""
    from ops.matrix import EXACT_GUIDED, MODEL_FREE

    argv = EXACT_GUIDED[algorithm]

    def value(flag: str) -> str | None:
        return argv[argv.index(flag) + 1] if flag in argv else None

    teaches = value("--teaching-oracle") == "exact-score"
    opponent = float(value("--exact-opponent-weight") or 0) > 0 or float(value("--trap-frac") or 0) > 0
    return ("rewards" if algorithm in MODEL_FREE else "search leaf values"), teaches, opponent


def exact_guided_summary(algorithm: str) -> str:
    """The registry summary of an exact-guided network: it claims a teacher or an opponent only if the arm has one."""
    shaping, teaches, opponent = _exact_guided_use(algorithm)
    uses = " and ".join((["as its teacher"] if teaches else []) + (["as one of its opponents"] if opponent else []))
    uses = uses or ("to shape its rewards" if shaping == "rewards" else "to value the leaves of its search")
    return EXACT_GUIDED_SUMMARY_TEMPLATE[algorithm].format(uses=uses)


def exact_guided_notes(algorithm: str) -> str:
    """The registry notes of an exact-guided network: what comes from the exact solution of the game, for this algorithm."""
    shaping, teaches, opponent = _exact_guided_use(algorithm)
    items = [shaping, *(["teaching labels"] if teaches else []), *(["one training opponent"] if opponent else [])]
    names = items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"
    return f"Trained in the exact-guided arm: {names} come from the exact solution of the game; the network does not consult it when playing."


RATED_ARMS = ("competitive", "exact-guided")
PUBLISHED_RUNS = "exact-guided-published"
GOAT_LESSON = "The goat was then given two short extra lessons, on not leaving goats to be captured and on avoiding the tiger's double threats"
TIGER_LESSON = "the tiger was given a short extra lesson on avoiding late-placement traps, rejecting trap captures, creating double threats and converting winning positions"


def goat_lesson_summary(algorithm: str, with_tiger: bool = False) -> str:
    """The registry summary of a published network whose goat (and optionally tiger) had extra lessons."""
    tail = f"; {TIGER_LESSON}." if with_tiger else "; the tiger is the original network."
    return f"{exact_guided_summary(algorithm)} {GOAT_LESSON}{tail}"


def goat_lesson_notes(algorithm: str, results: str, tiger_results: Optional[str] = None) -> str:
    """The registry notes of such a network: the arm's notes, then the extra lessons and the tracked results files."""
    if tiger_results:
        return f"{exact_guided_notes(algorithm)} {GOAT_LESSON} (results in {results}); {TIGER_LESSON} (results in {tiger_results})."
    return f"{exact_guided_notes(algorithm)} {GOAT_LESSON} (the results are in {results}); the tiger is the original network."


def _published_goats(goat_lessons: str) -> dict:
    return json.loads(Path(goat_lessons).read_text())["algorithms"]
UNIT = {"a2c": "agent steps", "ppo": "agent steps", "alphazero": "searched decisions", "muzero": "searched decisions"}


def chain_scores(ratings: list[dict], algorithm: str, arm: str = "exact-guided", mode: str = "greedy") -> dict[int, float]:
    """seed -> mean of the final goat and tiger rating of the chain (policy play)."""
    final: dict[tuple, dict] = {}
    for r in ratings:
        if r["arm"] == arm and r["algorithm"] == algorithm and r["mode"] == mode:
            k = (r["seed"], r["role"])
            if k not in final or r["step"] > final[k]["step"]:
                final[k] = r
    seeds = sorted({s for s, _ in final})
    return {s: float(np.mean([final[(s, role)]["rating"] for role in ("goat", "tiger")]))
            for s in seeds if (s, "goat") in final and (s, "tiger") in final}


def representative_seed(ratings: list[dict], algorithm: str, arm: str = "exact-guided") -> int:
    """The chain closest to the median of the chain scores (the lower seed on ties)."""
    scores = chain_scores(ratings, algorithm, arm)
    if not scores:
        raise ValueError(f"no rated {algorithm} chains in arm {arm!r}")
    median = float(np.median(list(scores.values())))
    return min(scores, key=lambda s: (abs(scores[s] - median), s))


def export_onnx(policy: torch.nn.Module, path: str, opset: int = 13, flush: bool = True) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    policy.eval()
    dummy = torch.zeros(1, encoding.OBSERVATION_DIM, dtype=torch.float32)
    # dynamo=False: the TorchScript exporter supports dynamic_axes without onnxscript
    torch.onnx.export(policy, (dummy,), path, input_names=["observation"], output_names=["logits"],
                      dynamic_axes={"observation": {0: "batch"}, "logits": {0: "batch"}}, opset_version=opset, dynamo=False)
    if flush:
        flush_small_weights(path)


def flush_small_weights(path: str, below: float = SMALL_WEIGHT) -> int:
    """Set every float32 initializer value with ``0 < |x| < below`` to exactly 0 in the ONNX file at ``path`` and return how many
    values were set. This covers the denormal numbers (smaller than ``np.finfo(np.float32).tiny``) and the normal ones just above them.
    A product of a weight that small and an activation below 1 is itself denormal, and arithmetic on denormal numbers is very slow on
    x86, so zeroing only the denormal weights does not remove the slowdown. Weights below 1e-30 change no logit by more than float32
    precision. The file is rewritten only if it held any, so a file without them is left byte for byte as exported."""
    import onnx
    from onnx import TensorProto, numpy_helper

    model = onnx.load(path)
    limit = np.float32(below)
    flushed = 0
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT:
            continue
        weights = numpy_helper.to_array(tensor)
        small = (weights != 0) & (np.abs(weights) < limit)
        if small.any():
            weights = np.where(small, np.float32(0), weights).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(weights, tensor.name))
            flushed += int(small.sum())
    if flushed:
        onnx.save(model, path)
    return flushed


def parity_max_diff(policy: torch.nn.Module, onnx_path: str, samples: int = 64, seed: int = 0) -> float:
    """Largest absolute logit difference between PyTorch and ONNX Runtime on observations of random positions."""
    import onnxruntime as ort

    rng = np.random.default_rng(seed)
    obs = []
    while len(obs) < samples:
        state = rules.create_initial_state()
        for _ in range(int(rng.integers(0, 80))):
            legal = encoding.get_legal_action_ids(state)
            if state.status != "playing" or not legal:
                break
            state = encoding.apply_encoded_action(state, int(legal[int(rng.integers(len(legal)))]))
        obs.append(encoding.encode_state(state))
    x = np.stack(obs).astype(np.float32)
    with torch.no_grad():
        expected = policy(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]).run(["logits"], {"observation": x})[0]
    return float(np.max(np.abs(expected - got)))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def final_checkpoint(run_dir: str, role: str):
    """The checkpoint of ``role`` (or of both roles) with the highest step in a chain's run directory."""
    return max((r for r in list_checkpoints(run_dir) if r.role in (role, "both")), key=lambda r: r.step)


def export_chain(run_dir: str, algorithm: str, out_dir: str, goat_dir: Optional[str] = None,
                 tiger_dir: Optional[str] = None) -> dict:
    """Export the final goat and tiger policies of one chain; returns paths (relative to ``out_dir``), checksums and parity.
    With ``goat_dir`` / ``tiger_dir`` each role comes from that run directory instead (the published checkpoints after extra lessons)."""
    artifacts, checksums, steps, parity = {}, {}, [], 0.0
    for role in ("goat", "tiger"):
        src = goat_dir if role == "goat" and goat_dir else tiger_dir if role == "tiger" and tiger_dir else run_dir
        ref = final_checkpoint(src, role)
        ckpt = common.load_checkpoint(ref.path, "cpu")
        rel = os.path.join(algorithm, f"{role}.onnx")
        path = os.path.join(out_dir, rel)
        export_onnx(ckpt.policy, path)
        parity = max(parity, parity_max_diff(ckpt.policy, path))
        artifacts[role], checksums[role] = rel.replace(os.sep, "/"), _sha256(path)
        steps.append(ref.step)
    return {"artifacts": artifacts, "checksums": checksums, "steps": int(min(steps)), "parityMaxDiff": parity}


def _rating(row: Optional[dict], mean: str = "mean") -> dict:
    return {"elo": int(round(row[mean])), "lo": int(round(row["ci_lo"])), "hi": int(round(row["ci_hi"]))}


def reference_descriptors(fit: dict, depths=(1, 2, 3, 4, 5, 6)) -> list[dict]:
    """The alpha-beta anchors as opponents. Their rating is the same in both roles by construction of the ladder."""
    out = []
    for d in depths:
        name = f"ab{d}"
        elo = fit["ratings"][name]
        lo, hi = fit.get("ci95", {}).get(name, (elo, elo))
        rating = {"elo": int(round(elo)), "lo": int(round(lo)), "hi": int(round(hi))}
        out.append({"algorithmId": f"alphabeta-{d}", "displayName": f"Alpha-beta, depth {d}", "family": "search",
                    "strategy": "alphabeta", "depth": d,
                    "summary": f"Fixed-depth alpha-beta search, {d} {'ply' if d == 1 else 'plies'} ahead, with a hand-written evaluation. "
                                   "No learning.",
                    "ratings": {"goat": dict(rating), "tiger": dict(rating)}})
    return out


def build_registry(runs: str, results: str, out_dir: str, arm: str = "exact-guided", goat_lessons: Optional[str] = None,
                   tiger_lessons: Optional[str] = None) -> dict:
    """The registry of ``arm``. With ``goat_lessons`` (exact-guided arm only) each goat comes from ``<runs>/exact-guided-published``
    with its campaign-protocol rating; with ``tiger_lessons`` each tiger also comes from ``<runs>/exact-guided-published`` with its
    campaign-protocol rating."""
    if (goat_lessons or tiger_lessons) and arm != "exact-guided":
        raise ValueError("the extra-lesson networks belong to the exact-guided arm")
    published = _published_goats(goat_lessons) if goat_lessons else None
    tiger_published = _published_goats(tiger_lessons) if tiger_lessons else None
    with open(os.path.join(results, "anchors.jsonl.fit.json")) as f:
        fit = json.load(f)
    if arm not in RATED_ARMS:
        raise ValueError(f"unknown arm {arm!r}; the arms are {', '.join(RATED_ARMS)}")
    from ops.matrix import COMPETITIVE
    algorithms = COMPETITIVE
    ratings = competitive_ratings(Path(runs), fit, arm)
    report = Path(runs) / arm
    (report / "ratings.json").write_text(json.dumps(ratings, indent=2) + "\n")
    if arm == "exact-guided":
        # The exact-guided arm is compared with the competitive arm it shares seeds and budgets with: for each algorithm and role,
        # the difference of the two arms' mean ratings (``tables.final_table``), not a difference of paired seeds.
        baseline = json.loads((Path(runs) / "competitive" / "ratings.json").read_text())
        prior = {(r["algorithm"], r["role"]): r["mean"] for r in tables.final_table(baseline, "competitive")}
        comparison = [{**row, "competitive_mean": prior[row["algorithm"], row["role"]],
                       "change": row["mean"] - prior[row["algorithm"], row["role"]]}
                      for row in tables.final_table(ratings, arm)]
        (report / "role-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    finals = tables.final_table(ratings, arm, "greedy")
    entries = []
    for algorithm in algorithms:
        seed = representative_seed(ratings, algorithm, arm)
        run_dir = os.path.join(runs, arm, algorithm, f"seed{seed}")
        with open(os.path.join(run_dir, "manifest.json")) as f:
            manifest = json.load(f)
        with open(os.path.join(run_dir, "done.json")) as f:
            done = json.load(f)
        if published and tiger_published:
            pub_dir = _published_both_dir(runs, algorithm, seed, published[algorithm], tiger_published[algorithm])
            exported = export_chain(run_dir, algorithm, out_dir, goat_dir=pub_dir, tiger_dir=pub_dir)
        elif published:
            goat_dir = _published_goat_dir(runs, algorithm, seed, run_dir, published[algorithm])
            exported = export_chain(run_dir, algorithm, out_dir, goat_dir=goat_dir)
        else:
            exported = export_chain(run_dir, algorithm, out_dir)
        n_seeds = len(chain_scores(ratings, algorithm, arm))
        typical = {}
        own = {}
        for role in ("goat", "tiger"):
            typical[role] = _rating(next(r for r in finals if r["algorithm"] == algorithm and r["role"] == role))
            row = max((r for r in ratings if r["arm"] == arm and r["algorithm"] == algorithm and r["seed"] == seed
                       and r["role"] == role and r["mode"] == "greedy"), key=lambda r: r["step"])
            own[role] = {"elo": int(round(row["rating"])), "lo": int(round(row["ci_lo"])), "hi": int(round(row["ci_hi"]))}
        selection = f"Representative chain: seed {seed}, the median of {n_seeds} seeds by the mean of its goat and tiger rating."
        if published:
            goat = published[algorithm]["campaign_goat"]["finetuned"]
            own["goat"] = {"elo": int(round(goat["elo"])), "lo": int(round(goat["ci_lo"])), "hi": int(round(goat["ci_hi"]))}
            if tiger_published:
                tiger = tiger_published[algorithm]["campaign_tiger"]["finetuned"]
                own["tiger"] = {"elo": int(round(tiger["elo"])), "lo": int(round(tiger["ci_lo"])), "hi": int(round(tiger["ci_hi"]))}
            typical = {role: dict(own[role]) for role in own}
            selection += (" The ratings are this network's own: both the goat and the tiger after their extra lessons."
                          if tiger_published else
                          " The ratings are this network's own: the goat after its extra lessons, the tiger as originally trained.")
        metadata = {
            "algorithmId": algorithm, "displayName": DISPLAY_NAMES[algorithm],
            "artifacts": exported["artifacts"], "checksums": exported["checksums"],
            "observationSchema": OBSERVATION_SCHEMA, "actionSchema": ACTION_SCHEMA,
            "training": {"seed": seed, "stepsPerRole": exported["steps"], "unit": UNIT[algorithm],
                         "hyperparameters": manifest.get("hyperparameters", {}), "status": done.get("status", "ok")},
            "checkpointRatings": own,
            "selection": selection,
            "createdAt": done.get("finished_at", manifest.get("started_at", "")),
            "framework": f"pytorch {torch.__version__}",
            "onnxParityMaxDiff": exported["parityMaxDiff"],
        }
        if arm in RATED_ARMS:
            metadata["training"]["hyperparameters"] = {**metadata["training"]["hyperparameters"], "reward": arm}
        if arm == "exact-guided":
            metadata["notes"] = goat_lesson_notes(algorithm, goat_lessons, tiger_lessons) if published else exact_guided_notes(algorithm)
        commit = manifest.get("environment", {}).get("git_commit")
        if commit:
            metadata["gitCommit"] = commit
        entries.append({"algorithmId": algorithm, "displayName": DISPLAY_NAMES[algorithm], "family": "reinforcement-learning",
                        "strategy": "policy",
                        "summary": (goat_lesson_summary(algorithm, with_tiger=bool(tiger_published)) if published else exact_guided_summary(algorithm)) if arm == "exact-guided" else SUMMARY[algorithm],
                        "ratings": typical, "metadata": metadata})
    entries += reference_descriptors(fit)
    return {"algorithms": entries}


def _published_goat_dir(runs: str, algorithm: str, seed: int, run_dir: str, record: dict) -> str:
    """The run directory of the published goat, checked against the results file: the seed, the fine-tuned goat's hash and the original tiger's."""
    if record["seed"] != seed:
        raise ValueError(f"{algorithm}: the goat-lessons file is for seed {record['seed']}, the representative chain is seed {seed}")
    goat_dir = os.path.join(runs, PUBLISHED_RUNS, algorithm, f"seed{seed}")
    for label, directory, role in (("goat", goat_dir, "goat"), ("tiger", goat_dir, "tiger"), ("tiger", run_dir, "tiger")):
        if _sha256(final_checkpoint(directory, role).path) != record["published"][label]["sha256"]:
            raise ValueError(f"{algorithm}: the {role} in {directory} is not the {record['published'][label]['network']} network the goat-lessons file records")
    return goat_dir


def _published_both_dir(runs: str, algorithm: str, seed: int, goat_record: dict, tiger_record: dict) -> str:
    """The published run directory when both goat and tiger had extra lessons, verified against both results files."""
    if goat_record["seed"] != seed or tiger_record["seed"] != seed:
        raise ValueError(f"{algorithm}: lessons seed mismatch for representative chain seed {seed}")
    pub_dir = os.path.join(runs, PUBLISHED_RUNS, algorithm, f"seed{seed}")
    if _sha256(final_checkpoint(pub_dir, "goat").path) != goat_record["published"]["goat"]["sha256"]:
        raise ValueError(f"{algorithm}: the goat in {pub_dir} does not match the goat-lessons record")
    if _sha256(final_checkpoint(pub_dir, "tiger").path) != tiger_record["published"]["tiger"]["sha256"]:
        raise ValueError(f"{algorithm}: the tiger in {pub_dir} does not match the tiger-lessons record")
    return pub_dir


def competitive_ratings(runs: Path, fit: dict, arm: str = "competitive") -> list[dict]:
    """Use only measured final-checkpoint scores from the complete four-algorithm cohort of ``arm``. Both arms are evaluated with the
    competitive opening cohort and trained with the competitive reward; an exact-guided chain also records the exact potential."""
    from ops.matrix import COMPETITIVE, SEEDS
    from .analysis.collect import rate_rows
    from .evaluation.anchors import ANCHORS

    rows = []
    for algo in COMPETITIVE:
        for seed in SEEDS:
            directory = runs / arm / algo / f"seed{seed}"
            done = json.loads((directory / "done.json").read_text())
            manifest = json.loads((directory / "manifest.json").read_text())
            if (done["status"] != "ok" or manifest["reward"] != "competitive"
                    or (arm == "exact-guided" and manifest.get("potential") != "exact")):
                raise ValueError(f"incomplete {arm} chain: {directory}")
            refs = list_checkpoints(str(directory))
            final = {role: max((r for r in refs if r.role in (role, "both")), key=lambda r: r.step)
                     for role in ("goat", "tiger")}
            hashes = {role: _sha256(ref.path) for role, ref in final.items()}
            cohort = [r for r in map(json.loads, (directory / "eval.jsonl").read_text().splitlines())
                      if r["arm"] == arm and r["algorithm"] == algo and r["seed"] == seed
                      and r["mode"] == "greedy" and r["games"] == 200 and r["step"] == final[r["role"]].step
                      and r["checkpoint_sha256"] == hashes[r["role"]] and r["opening_namespace"] == "competitive"
                      and r["max_plies"] == 600 and r["opening_plies"] == 4]
            expected = {(role, anchor) for role in final for anchor in ANCHORS}
            if len(cohort) != len(expected) or {(r["role"], r["opponent"]) for r in cohort} != expected:
                raise ValueError(f"incomplete final evaluations: {directory}")
            rows.extend(cohort)
    return rate_rows(rows, fit)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Export the trained agents and the opponent registry to the browser game")
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="public/models")
    p.add_argument("--arm", choices=RATED_ARMS, default="exact-guided")
    p.add_argument("--goat-lessons", default=None,
                   help="results/exact-guided/goat-lesson2.json: publish the goats after their extra lessons")
    p.add_argument("--tiger-lessons", default=None,
                   help="results/exact-guided/tiger-lesson1.json: publish the tigers after their extra lesson")
    p.add_argument("--references-only", action="store_true", help="publish measured search opponents during retraining")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary)
        if args.references_only:
            fit = json.loads((Path(args.results) / "anchors.jsonl.fit.json").read_text())
            registry = {"algorithms": reference_descriptors(fit)}
        else:
            registry = build_registry(args.runs, args.results, str(stage), args.arm,
                                      goat_lessons=args.goat_lessons, tiger_lessons=args.tiger_lessons)
        for path in stage.glob("*/*.onnx"):
            target = out / path.relative_to(stage)
            target.parent.mkdir(exist_ok=True)
            path.replace(target)
        index = stage / "registry.json"
        index.write_text(json.dumps(registry, indent=2) + "\n")
        index.replace(out / index.name)
    print(f"[export] {len(registry['algorithms'])} opponents -> {os.path.join(args.out, 'registry.json')}")


if __name__ == "__main__":
    main()
