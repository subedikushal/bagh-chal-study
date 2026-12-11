"""The computing cost of every algorithm and role, beside its playing strength: ``results/compute/cost.json``.

    python -m training.analysis.compute_cost --arms competitive exact-guided

For each arm, algorithm and role the file records three kinds of cost and the strength they bought.

* **Training cost per seed and its median**: CPU hours, wall-clock hours, and the chain's peak memory. A chain is one process, so
  its totals come from ``done.json``; they are split between the two roles afterwards. PPO and A2C alternate 50k-step phases
  per role, so a role gets the share of the chain's time that its ``phase`` events cover. AlphaZero and MuZero train one network
  for both roles from one stream of games, so the chain's total is split in proportion to each role's searched decisions
  (an approximation, and the file says so).
* **Work per training decision**, as plain counts: network evaluations per decision (1 for PPO and A2C, ``sims`` for AlphaZero's
  search on the real board, ``sims`` steps of the learned model for MuZero), the decisions per role, and the products. The exact-guided
  arm adds what its teacher spent, from ``done.json``.
* **Play-time cost per move** of the published network: parameters and multiply-adds counted from the ONNX graph, and the measured
  median latency of one forward pass (onnxruntime, CPU, one thread, a fixed set of positions of seeded games), beside the machine.
  For AlphaZero and MuZero it also counts what a move would cost with the training search (not timed).

An arm whose chains or ratings are incomplete is reported as ``"incomplete"`` with the reasons and no medians for the algorithms that
lack seeds; nothing is averaged over a partial set. The exit code is then 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

from ..export import SMALL_WEIGHT

SCHEMA = "baghchal-compute-cost/1"
ROLES = ("goat", "tiger")
MODEL_FREE = ("ppo", "a2c")
SEARCH = ("alphazero", "muzero")
POSITIONS_PER_ROLE = 300
LATENCY_REPEATS = 5
LATENCY_WARMUP = 50
# Teaching counters copied from ``done.json`` for the exact-guided arm: the exact-score player's CPU seconds and what it labelled.
TEACHING_FIELDS = ("oracle_cpu_seconds", "auxiliary_cpu_seconds", "candidate_states", "informative_states", "transition_queries",
                   "auxiliary_examples", "auxiliary_updates")
NO_MACS = {"Relu", "Tanh", "Add", "Sub", "Mul", "Div", "Concat", "Reshape", "Flatten", "Squeeze", "Unsqueeze", "ReduceMin", "ReduceMax",
           "Identity", "Constant", "Clip", "Sigmoid", "Cast", "Shape", "Gather", "Slice", "Transpose", "Neg", "Sqrt", "Where"}
FLOAT_TYPES = {1, 10, 11}                                           # onnx TensorProto FLOAT, FLOAT16, DOUBLE


# --------------------------------------------------------------------------------------------------------------------------------
# Statistics and small helpers


def median(values) -> Optional[float]:
    values = [v for v in values if v is not None]
    return float(statistics.median(values)) if values else None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _events(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass                                                # a half-written last line of a running chain
    return out


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------------------------
# Training cost of one chain


def phase_role_times(events: list[dict]) -> dict[str, float]:
    """Seconds of the chain's clock covered by each role's ``phase`` events. ``elapsed_s`` is the clock at the end of a phase, so a
    phase covers the time since the previous phase event (or since the start)."""
    times = {role: 0.0 for role in ROLES}
    previous = 0.0
    for e in events:
        if e.get("type") == "phase":
            times[e["role"]] += float(e["elapsed_s"]) - previous
            previous = float(e["elapsed_s"])
    return times


def split_by_weights(total: float, weights: dict[str, float]) -> dict[str, float]:
    """``total`` shared between the roles in proportion to ``weights``."""
    whole = sum(weights.values())
    if whole <= 0:
        raise ValueError(f"nothing to split by: {weights}")
    return {role: total * weights[role] / whole for role in ROLES}


def chain_cost(run_dir: Path, algorithm: str) -> dict:
    """The recorded cost of one finished chain, split by role. Raises ``ValueError`` naming what is missing."""
    done = _read_json(run_dir / "done.json")
    if done is None:
        raise ValueError("no done.json (chain unfinished)")
    if done.get("status") != "ok":
        raise ValueError(f"done.json status is {done.get('status')!r}")
    for key in ("cpu_time_s", "training_wall_time_s", "max_rss_kib", "steps"):
        if done.get(key) is None:
            raise ValueError(f"done.json has no {key}")
    decisions = {role: int(done["steps"][role]) for role in ROLES}
    if algorithm in MODEL_FREE:
        events_path = run_dir / "events.jsonl"
        if not events_path.exists():
            raise ValueError("no events.jsonl")
        times = phase_role_times(_events(events_path))
        if min(times.values()) <= 0:
            raise ValueError("phase events do not cover both roles")
        weights, basis = times, "phase-time"
    else:
        weights, basis = {role: float(decisions[role]) for role in ROLES}, "searched-decisions"
    cpu = split_by_weights(float(done["cpu_time_s"]), weights)
    wall = split_by_weights(float(done["training_wall_time_s"]), weights)
    return {
        "split_basis": basis, "share": {role: weights[role] / sum(weights.values()) for role in ROLES},
        "cpu_hours": {**{role: cpu[role] / 3600 for role in ROLES}, "total": float(done["cpu_time_s"]) / 3600},
        "wall_hours": {**{role: wall[role] / 3600 for role in ROLES}, "total": float(done["training_wall_time_s"]) / 3600},
        "peak_rss_mib": float(done["max_rss_kib"]) / 1024,
        "decisions": decisions,
        "rl_updates": done.get("rl_updates"),
        "teaching": done.get("teaching"),
    }


def _chain_sims(run_dir: Path) -> Optional[int]:
    manifest = _read_json(run_dir / "manifest.json") or {}
    sims = (manifest.get("cli") or {}).get("sims") or (manifest.get("hyperparameters") or {}).get("sims")
    return int(sims) if sims else None


def _chain_hidden(run_dir: Path) -> int:
    manifest = _read_json(run_dir / "manifest.json") or {}
    return int((manifest.get("hyperparameters") or {}).get("hidden") or (manifest.get("cli") or {}).get("hidden") or 256)


# --------------------------------------------------------------------------------------------------------------------------------
# Counting an ONNX graph


def count_onnx(path) -> dict:
    """Parameters (float initializers) and multiply-adds for a batch of one, read from the graph. Gemm and MatMul against a weight
    matrix are the only layers that multiply; the element-wise operators the networks use are not counted. An operator that would
    multiply and is not handled raises, so a new architecture cannot be silently undercounted."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path)).graph
    init = {i.name: i for i in graph.initializer}
    params = sum(int(np.prod(i.dims)) for i in graph.initializer if i.data_type in FLOAT_TYPES)
    tiny = np.finfo(np.float32).tiny
    denormal = small = 0
    limit = np.float32(SMALL_WEIGHT)
    for i in graph.initializer:
        if i.data_type == 1:
            w = numpy_helper.to_array(i)
            denormal += int(np.count_nonzero((w != 0) & (np.abs(w) < tiny)))
            small += int(np.count_nonzero((w != 0) & (np.abs(w) < limit)))
    macs, counted = 0, {}
    for node in graph.node:
        if node.op_type == "Gemm":
            weight = init[node.input[1]]
            trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
            k, n = (weight.dims[1], weight.dims[0]) if trans_b else (weight.dims[0], weight.dims[1])
            macs += int(k) * int(n)
        elif node.op_type == "MatMul":
            weights = [init[i] for i in node.input if i in init and len(init[i].dims) == 2]
            if len(weights) != 1:
                raise ValueError(f"MatMul {node.name!r} has no single weight matrix to count")
            macs += int(weights[0].dims[0]) * int(weights[0].dims[1])
        elif node.op_type not in NO_MACS:
            raise ValueError(f"cannot count the multiply-adds of a {node.op_type} node in {path}")
        counted[node.op_type] = counted.get(node.op_type, 0) + 1
    return {"parameters": params, "multiply_adds": macs, "operators": counted, "denormal_weights": denormal, "small_weights": small}


def count_module(module, *example_inputs) -> dict:
    """``count_onnx`` of a PyTorch module exported with the repository's exporter settings."""
    import torch

    module.eval()
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        path = os.path.join(tmp, "m.onnx")
        torch.onnx.export(module, tuple(example_inputs), path, opset_version=13, dynamo=False)
        return count_onnx(path)


def search_forward_counts(algorithm: str, hidden: int) -> dict:
    """What the training search spends per move, counted: the full network's forward pass (policy and value heads) for AlphaZero; for
    MuZero the representation+prediction pass at the root and the dynamics+prediction pass at each simulation."""
    import torch

    from ..algorithms import muzero
    from ..algorithms.alphazero import PolicyValueNet
    from ..algorithms.common import ACT_COUNT, OBS_DIM

    if algorithm == "alphazero":
        return {"evaluation": count_module(PolicyValueNet(hidden=hidden), torch.zeros(1, OBS_DIM))}
    if algorithm != "muzero":
        raise ValueError(f"{algorithm} has no training search")
    net = muzero.MuZeroNet(hidden=hidden)

    class Root(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net.predict(self.net.represent(x))

    class Step(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, latent, onehot):
            nxt, reward = self.net.dynamics(latent, onehot)
            logits, value = self.net.predict(nxt)
            return logits, value, reward, nxt

    return {"root": count_module(Root(net), torch.zeros(1, OBS_DIM)),
            "step": count_module(Step(net), torch.zeros(1, hidden), torch.zeros(1, ACT_COUNT))}


# --------------------------------------------------------------------------------------------------------------------------------
# Measured latency


def machine_info() -> dict:
    import onnxruntime

    cpu = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    try:
        usable = len(os.sched_getaffinity(0))
    except AttributeError:
        usable = os.cpu_count()
    return {"cpu_model": cpu, "logical_cores": os.cpu_count(), "usable_cores": usable, "platform": platform.platform(),
            "python": platform.python_version(), "onnxruntime": onnxruntime.__version__,
            "threads_used": 1, "execution_provider": "CPUExecutionProvider"}


def positions_for_latency(per_role: int = POSITIONS_PER_ROLE, seed: int = 0) -> dict[str, np.ndarray]:
    """``per_role`` observations of positions in which that role is to move, taken from uniformly random games seeded ``seed``,
    ``seed + 1``, ... (every third ply of each game). The same call always returns the same positions."""
    from ..baghchal import encoding, rules

    found: dict[str, list] = {role: [] for role in ROLES}
    game = 0
    while min(len(v) for v in found.values()) < per_role:
        rng = np.random.default_rng(seed + game)
        state, ply = rules.create_initial_state(), 0
        while state.status == "playing":
            legal = encoding.get_legal_action_ids(state)
            if not legal:
                break
            if ply % 3 == 0 and len(found[state.current]) < per_role:
                found[state.current].append(encoding.encode_state(state))
            state = encoding.apply_encoded_action(state, int(legal[int(rng.integers(len(legal)))]))
            ply += 1
        game += 1
    return {role: np.stack(v).astype(np.float32) for role, v in found.items()}


def measure_latency(onnx_path, observations: np.ndarray, repeats: int = LATENCY_REPEATS, warmup: int = LATENCY_WARMUP,
                    flush_denormals: bool = False) -> dict:
    """Milliseconds of one forward pass (batch of one, ``session.run`` only) on one CPU thread. Each position is run ``repeats`` times
    and keeps its median; the result is the median and the 95th percentile over positions. ``flush_denormals`` sets the processor's
    flush-to-zero and denormals-are-zero flags for the calling thread (``torch.set_flush_denormal``; with one intra-op thread onnxruntime
    runs on that thread, whereas its own ``session.set_denormal_as_zero`` option measurably does nothing there). A network with
    many weights below the smallest normal float (denormal numbers), or just above it, runs far slower than its size predicts, and
    ``training.export`` sets such weights to zero. The latency of the file as given and with the flags set are both recorded, as a check."""
    import onnxruntime as ort
    import torch

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    batches = [observations[i:i + 1] for i in range(len(observations))]
    if flush_denormals and not torch.set_flush_denormal(True):
        raise RuntimeError("this CPU cannot flush denormals")
    try:
        for i in range(warmup):
            session.run(None, {name: batches[i % len(batches)]})
        per_position = []
        for x in batches:
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter_ns()
                session.run(None, {name: x})
                times.append((time.perf_counter_ns() - t0) / 1e6)
            per_position.append(statistics.median(times))
    finally:
        if flush_denormals:
            torch.set_flush_denormal(False)
    return {"median_ms": float(np.median(per_position)), "p95_ms": float(np.percentile(per_position, 95)),
            "positions": len(batches), "repeats_per_position": repeats, "denormals_flushed": flush_denormals}


# --------------------------------------------------------------------------------------------------------------------------------
# Which ONNX files the browser plays for an arm


def trained_small_weights(run_dir: Path, role: str) -> dict:
    """The weights of the exported graph of the chain's final policy for ``role`` that the exporter sets to zero, counted on the
    graph as exported without that step."""
    from ..algorithms import common
    from ..export import export_onnx, final_checkpoint

    policy = common.load_checkpoint(final_checkpoint(str(run_dir), role).path, "cpu").policy
    with tempfile.TemporaryDirectory() as scratch:
        export_onnx(policy, os.path.join(scratch, "raw.onnx"), flush=False)
        counts = count_onnx(os.path.join(scratch, "raw.onnx"))
    return {"denormal": counts["denormal_weights"], "below_limit": counts["small_weights"]}


PUBLISHED_RUNS = "exact-guided-published"


def checkpoint_run(arm: str, algorithm: str, seed: int, role: str, runs: Path, onnx_path: Path, scratch: Path) -> Path:
    """The run directory whose final ``role`` checkpoint ``onnx_path`` was exported from: the arm's own chain, or, for an exact-guided goat,
    the published run (the goat after its extra lesson) when exporting that checkpoint reproduces the file byte for byte."""
    from ..export import export_onnx, final_checkpoint
    from ..algorithms import common

    own = runs / arm / algorithm / f"seed{seed}"
    published = runs / PUBLISHED_RUNS / algorithm / f"seed{seed}"
    if arm == "exact-guided" and published.is_dir():
        candidate = scratch / f"published-{role}.onnx"
        export_onnx(common.load_checkpoint(final_checkpoint(str(published), role).path, "cpu").policy, str(candidate))
        if _sha256(candidate) == _sha256(onnx_path):
            return published
    return own


def published_networks(arm: str, algorithm: str, seed: int, runs: Path, models: Path, scratch: Path) -> tuple[dict[str, Path], str]:
    """The ONNX files of ``algorithm``'s representative chain of ``arm``. The published ones when ``registry.json`` lists exactly that
    chain of that arm and the files match its checksums; otherwise the chain's final checkpoints exported to ``scratch`` with
    ``training.export`` (the same export the registry is made from). Returns the paths by role and where they came from."""
    registry = _read_json(models / "registry.json") or {}
    for entry in registry.get("algorithms", []):
        meta = entry.get("metadata") or {}
        training = meta.get("training") or {}
        if (entry.get("algorithmId") == algorithm and training.get("seed") == seed
                and (training.get("hyperparameters") or {}).get("reward") == arm):
            paths = {role: models / meta["artifacts"][role] for role in ROLES}
            if all(p.exists() and _sha256(p) == meta["checksums"][role] for role, p in paths.items()):
                return paths, "published (public/models, matches the registry's checksums)"
    from ..export import export_chain

    exported = export_chain(str(runs / arm / algorithm / f"seed{seed}"), algorithm, str(scratch / arm))
    return {role: scratch / arm / exported["artifacts"][role] for role in ROLES}, \
        "exported from the representative chain's final checkpoints (the registry does not hold this arm)"


# --------------------------------------------------------------------------------------------------------------------------------
# Strength


def strength_rows(ratings: list[dict], arm: str, algorithm: str) -> dict[str, dict[int, dict]]:
    """role -> seed -> the final greedy rating row of the chain."""
    from .tables import _finals

    out: dict[str, dict[int, dict]] = {role: {} for role in ROLES}
    for (algo, role, seed), row in _finals(ratings, arm, "greedy").items():
        if algo == algorithm:
            out[role][seed] = row
    return out


# --------------------------------------------------------------------------------------------------------------------------------
# One algorithm of one arm


def algorithm_report(arm: str, algorithm: str, seeds: tuple[int, ...], runs: Path, ratings: Optional[list[dict]],
                     models: Path, scratch: Path, positions: dict[str, np.ndarray], latency: bool = True) -> dict:
    problems: list[str] = []
    chains: dict[int, dict] = {}
    for seed in seeds:
        try:
            chains[seed] = chain_cost(runs / arm / algorithm / f"seed{seed}", algorithm)
        except (ValueError, KeyError, OSError) as e:
            problems.append(f"seed {seed}: {e}")
    rated = strength_rows(ratings, arm, algorithm) if ratings is not None else {role: {} for role in ROLES}
    if ratings is None:
        problems.append("ratings.json missing")
    else:
        for role in ROLES:
            for seed in seeds:
                if seed not in rated[role]:
                    problems.append(f"seed {seed}: no {role} rating")
    complete = not problems
    family = "search" if algorithm in SEARCH else "model-free"

    sims = None
    if algorithm in SEARCH:
        found = {s: _chain_sims(runs / arm / algorithm / f"seed{s}") for s in chains}
        if len(set(found.values())) != 1 or None in found.values():
            problems.append(f"simulations per decision differ or are unrecorded across chains: {found}")
            complete = False
        else:
            sims = next(iter(found.values()))
    per_decision = {"model-free": {"network_evaluations": 1, "root_evaluations": 0,
                                   "meaning": "one look at the board: the policy (and critic) forward pass for the learner's own decision"},
                    "search": {"network_evaluations": sims, "root_evaluations": 1,
                               "meaning": ("sims network evaluations through search on the real board, plus one at the root"
                                           if algorithm == "alphazero" else
                                           "sims steps of the learned model (dynamics+prediction), plus one representation+prediction at the root")}
                    }[family]

    roles: dict[str, dict] = {}
    for role in ROLES:
        per_seed = {}
        for seed, c in chains.items():
            d = c["decisions"][role]
            evaluations = None if per_decision["network_evaluations"] is None else d * per_decision["network_evaluations"]
            entry = {"cpu_hours": c["cpu_hours"][role], "wall_hours": c["wall_hours"][role], "decisions": d,
                     "network_evaluations": evaluations,
                     "network_evaluations_with_root": None if evaluations is None else evaluations + d * per_decision["root_evaluations"]}
            teaching = (c["teaching"] or {}).get(role)
            if teaching:
                entry["exact_teacher"] = {k: teaching[k] for k in TEACHING_FIELDS if k in teaching}
            per_seed[str(seed)] = entry
        keys = ("cpu_hours", "wall_hours", "decisions", "network_evaluations", "network_evaluations_with_root")
        med = {k: median(e[k] for e in per_seed.values()) for k in keys} if complete else None
        teacher = [e["exact_teacher"] for e in per_seed.values() if "exact_teacher" in e]
        teacher_median = ({k: median(t.get(k) for t in teacher) for k in TEACHING_FIELDS} if complete and teacher else None)
        ratings_by_seed = {str(s): {"rating": r["rating"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "step": r["step"]}
                           for s, r in sorted(rated[role].items())}
        roles[role] = {
            "training": {"per_seed": per_seed, "median": med, "exact_teacher_median": teacher_median},
            "strength": {"per_seed": ratings_by_seed, "median": median(r["rating"] for r in rated[role].values()) if complete else None},
        }

    report = {
        "status": "complete" if complete else "incomplete", "problems": problems, "family": family,
        "seeds": list(seeds),
        "chain": {
            "split_basis": next(iter(chains.values()))["split_basis"] if chains else None,
            "per_seed": {str(s): {"cpu_hours": c["cpu_hours"]["total"], "wall_hours": c["wall_hours"]["total"],
                                  "peak_rss_mib": c["peak_rss_mib"], "rl_updates": c["rl_updates"],
                                  "cpu_share": c["share"]} for s, c in chains.items()},
            "median": ({"cpu_hours": median(c["cpu_hours"]["total"] for c in chains.values()),
                        "wall_hours": median(c["wall_hours"]["total"] for c in chains.values()),
                        "peak_rss_mib": median(c["peak_rss_mib"] for c in chains.values())} if complete else None),
        },
        "work_per_decision": {**per_decision, "simulations": sims},
        "roles": roles, "representative_seed": None,
    }
    if not complete:
        return report

    from ..export import representative_seed

    seed = representative_seed(ratings, algorithm, arm)
    report["representative_seed"] = seed
    paths, source = published_networks(arm, algorithm, seed, runs, models, scratch)
    counts = {role: count_onnx(paths[role]) for role in ROLES}
    hidden = _chain_hidden(runs / arm / algorithm / f"seed{seed}")
    search = search_forward_counts(algorithm, hidden) if algorithm in SEARCH else None
    for role in ROLES:
        trained = trained_small_weights(checkpoint_run(arm, algorithm, seed, role, runs, paths[role], scratch), role)
        play = {"network": f"seed {seed}: {source}", "parameters": counts[role]["parameters"],
                "multiply_adds_per_move": counts[role]["multiply_adds"], "operators": counts[role]["operators"],
                "denormal_weights": counts[role]["denormal_weights"], "small_weights": counts[role]["small_weights"],
                "zeroed_at_export": {"denormal": trained["denormal"], "below_limit": trained["below_limit"], "limit": SMALL_WEIGHT},
                "latency": measure_latency(paths[role], positions[role]) if latency else None,
                "latency_denormals_flushed": measure_latency(paths[role], positions[role], flush_denormals=True) if latency else None}
        if search:
            play["with_training_search"] = _search_move_cost(algorithm, sims, search)
        roles[role]["play_time"] = play
    return report


def _search_move_cost(algorithm: str, sims: int, counts: dict) -> dict:
    """Counted, not timed: the cost of a move if the network were played with the search that trained it."""
    if algorithm == "alphazero":
        one = counts["evaluation"]["multiply_adds"]
        return {"simulations": sims, "network_forward_passes": sims, "multiply_adds_per_forward_pass": one,
                "multiply_adds_per_move": sims * one,
                "formula": "sims x one forward pass of the policy+value network", "root_evaluation_not_counted": 1}
    root, step = counts["root"]["multiply_adds"], counts["step"]["multiply_adds"]
    return {"simulations": sims, "network_forward_passes": 1 + sims, "root_multiply_adds": root, "step_multiply_adds": step,
            "multiply_adds_per_move": root + sims * step,
            "formula": "representation+prediction once, plus sims x (dynamics+prediction); the dynamics input is counted dense "
                       "(latent and the 650-way one-hot action)"}


# --------------------------------------------------------------------------------------------------------------------------------
# The exact-guided arm's one-time costs


def one_time_costs(results: Path) -> dict:
    """What the exact-guided arm spent once, shared by its four algorithms, from the tracked records in ``results/``."""
    out: dict = {}
    fit = _read_json(results / "exact-values" / "manifest.json")
    if fit:
        layers = {k: {"seconds": v.get("seconds"), "positions": v.get("n"), "source": v.get("source")} for k, v in fit["layers"].items()}
        total = sum(v["seconds"] or 0 for v in layers.values())
        out["value_fit"] = {
            "layer_seconds": layers, "total_seconds": round(total, 1), "total_hours": total / 3600,
            "torch_threads": (fit.get("fit") or {}).get("torch_threads"),
            "workers": (fit.get("fit") or {}).get("workers"),
            "note": "Elapsed seconds per fitted layer, as recorded by exact_values.fit_values; processor time is not recorded, so "
                    "this is wall-clock time with torch_threads threads (the documented command also passes --workers 8 for the "
                    "label search, which the manifest does not record). The time to sample the fitted positions is not recorded.",
        }
    else:
        out["value_fit"] = None
    build = _read_json(results / "tablebase" / "build.json")
    if build:
        out["tablebase_build"] = {
            "wall_seconds": build.get("wall_seconds"), "cpu_seconds": build.get("cpu_seconds"), "threads": build.get("threads"),
            "peak_memory_gb": build.get("peak_memory_gb"), "cpu_model": build.get("cpu"),
            "note": "results/tablebase/build.json: a fresh rebuild, checked byte-identical to the table in use "
                    f"(identical_to_table: {build.get('identical_to_table')}). It is the only build time on record.",
        }
    else:
        out["tablebase_build"] = None
    return out


# --------------------------------------------------------------------------------------------------------------------------------
# The file


METHOD = {
    "role_split": {
        "ppo": "model-free: the chain's CPU and wall time are split by the time its 'phase' events cover for each role (phases alternate "
               "50k decisions per role; events.jsonl)",
        "a2c": "same as ppo",
        "alphazero": "search: one network is trained for both roles from one stream of games, so the chain's total is split in proportion to "
                     "each role's searched decisions (done.json steps). This is an approximation: goat and tiger decisions are assumed to "
                     "cost the same, and games with a random side are not told apart.",
        "muzero": "same as alphazero",
    },
    "cpu_hours": "processor time of the whole chain process (done.json cpu_time_s), one BLAS thread; includes the exact-score reward and "
                 "teacher in the exact-guided arm. Chains shared the machine with others, so times carry contention noise.",
    "peak_rss_mib": "per chain (done.json max_rss_kib), not per role",
    "decisions": "model-free: the learner's sampled decisions (done.json steps). Search: searched decisions of the role (done.json steps); "
                 "moves of a random side are not searched and not counted.",
    "network_evaluations": "decisions x network_evaluations per decision. A search leaf that ends the game needs no evaluation, so these are upper "
                           "bounds; the opponent's moves (model-free pools) and the learner's gradient updates are not included.",
    "play_time": "the published policy network as the browser plays it: one forward pass for a batch of one, no search. Multiply-adds are "
                 "dense Gemm/MatMul counts of the ONNX graph (parameters: float initializers). For AlphaZero and MuZero the published file "
                 "holds the policy head only.",
    "latency": f"onnxruntime CPU provider, 1 intra-op thread, batch 1, session.run only; {POSITIONS_PER_ROLE} positions per role "
               f"(role to move) from seeded uniformly random games; each position {LATENCY_REPEATS} runs, median per position; median and p95 over positions",
    "denormals": (f"The exporter sets every nonzero weight smaller than {SMALL_WEIGHT:g} in magnitude to exactly zero (training.export.flush_small_weights), because "
                  "arithmetic on denormal numbers (nonzero values below the smallest normal float32) is very slow on x86 and a weight that small "
                  "times an activation below 1 is denormal even when the weight itself is not. The AlphaZero and MuZero networks had tens of thousands of such weights and PPO and A2C none. "
                  "'denormal_weights' counts the denormal weights and 'small_weights' those below the limit (denormal ones included) in the file measured; "
                  "'latency' is that file as it is, 'latency_denormals_flushed' the same file with the thread's flush-to-zero flags set, kept as a check: "
                  "the two should agree when the file has no small weights left. The competitive arm's networks are exported by the same exporter for this measurement, so they carry the same zeroing. "
                  "Why those weights are small was not established. How a browser's WebAssembly engine treats denormals depends on the engine and the CPU and was not measured."),
    "medians": "over the seeds of the arm (the mean of the middle two for an even count); only computed for a complete algorithm",
    "strength": "final greedy rating of each chain and role from runs/<arm>/ratings.json (Elo on the anchor ladder)",
}


def build(arms: list[str], runs: Path, results: Path, models: Path, latency: bool = True, seeds: Optional[tuple[int, ...]] = None,
          algorithms: Optional[tuple[str, ...]] = None) -> dict:
    from ops.matrix import COMPETITIVE, SEEDS

    seeds = seeds or SEEDS
    algorithms = algorithms or COMPETITIVE
    positions = positions_for_latency() if latency else {role: np.zeros((1, 54), np.float32) for role in ROLES}
    # Without latency there are no real positions to fingerprint, so the digest is null rather than the hash of placeholders.
    digest = hashlib.sha256(b"".join(positions[role].tobytes() for role in ROLES)).hexdigest() if latency else None
    machine = machine_info()
    if hasattr(os, "getloadavg"):
        machine["load_average_at_start"] = [round(x, 2) for x in os.getloadavg()]
    doc = {"schema": SCHEMA, "arms_requested": arms, "machine_for_latency": machine,
           "latency_positions": {"per_role": POSITIONS_PER_ROLE, "sha256": digest}, "method": METHOD, "arms": {}}
    with tempfile.TemporaryDirectory() as scratch:
        for arm in arms:
            ratings_path = runs / arm / "ratings.json"
            ratings = _read_json(ratings_path)
            problems = [] if ratings is not None else [f"{ratings_path} is missing or unreadable"]
            report = {a: algorithm_report(arm, a, seeds, runs, ratings, models, Path(scratch), positions, latency) for a in algorithms}
            problems += [f"{a}: {p}" for a, r in report.items() for p in r["problems"]]
            arm_doc = {"status": "complete" if not problems else "incomplete", "problems": problems, "algorithms": report}
            if arm == "exact-guided":
                arm_doc["one_time_costs"] = one_time_costs(results)
            doc["arms"][arm] = arm_doc
    return doc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Computing cost per algorithm and role, beside playing strength")
    p.add_argument("--arms", nargs="+", default=["competitive", "exact-guided"], choices=("competitive", "exact-guided"))
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--models", default="public/models")
    p.add_argument("--out", default="results/compute/cost.json")
    p.add_argument("--no-latency", action="store_true", help="skip the timing (the counts are still made)")
    args = p.parse_args(argv)
    doc = build(args.arms, Path(args.runs), Path(args.results), Path(args.models), latency=not args.no_latency)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    incomplete = {arm: d["problems"] for arm, d in doc["arms"].items() if d["status"] != "complete"}
    for arm, problems in incomplete.items():
        print(f"arm {arm!r} is INCOMPLETE ({len(problems)} problems), no medians for its unfinished algorithms:", file=sys.stderr)
        for problem in problems[:12]:
            print(f"  {problem}", file=sys.stderr)
        if len(problems) > 12:
            print(f"  ... and {len(problems) - 12} more (see {out})", file=sys.stderr)
    print(f"wrote {out}")
    return 2 if incomplete else 0


if __name__ == "__main__":
    sys.exit(main())
