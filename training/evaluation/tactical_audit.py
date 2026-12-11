"""Unassisted goat safety audits on shared positions and policy trajectories.

Position files are immutable, hash-addressed inputs. Development and held-out
partitions split whole board-symmetry groups. Games supplying positions use
fixed reference players, never the policies being measured. Neither audit
changes the policy's legal action mask.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..algorithms.common import load_checkpoint
from ..baghchal import encoding, rules
from ..baghchal.safe_mask import safe_goat_action_mask
from ..tablebase import masks, state_from_masks
from .agents import list_checkpoints
from .anchors import make_anchor
from .arena import game_seed
from .play import play_match, summarize
from .players import GreedyPolicy


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def position_row(state: rules.GameState) -> dict:
    tigers, goats, _ = masks(state)
    return {"tigers": tigers, "goats": goats, "captured": state.goats_captured,
            "placed": state.goats_placed_total, "phase": state.phase, "side": state.current}


def position_state(row: dict) -> rules.GameState:
    state = state_from_masks(row["tigers"], row["goats"], 0 if row["side"] == "goat" else 1, row["captured"])
    # Historical common-position files contain movement states only.
    state.phase = row.get("phase", "movement")
    state.goats_placed_total = row.get("placed", rules.TOTAL_GOATS)
    return state


def symmetry_group(row: dict) -> str:
    """Canonical identity under the square's eight rotations/reflections."""
    boards = []
    for reflect in (False, True):
        for turns in range(4):
            transformed = []
            for mask in (row["tigers"], row["goats"]):
                result = 0
                for i in range(25):
                    if not (mask >> i & 1):
                        continue
                    r, c = divmod(i, 5)
                    if reflect:
                        c = 4 - c
                    for _ in range(turns):
                        r, c = c, 4 - r
                    result |= 1 << (5 * r + c)
                transformed.append(result)
            boards.append(tuple(transformed))
    identity = (min(boards), row["captured"], row.get("placed", 20), row.get("phase", "movement"), row["side"])
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def build_positions(*, namespace: str, per_phase: int, games: int, split: str,
                    source_goat: str = "ab1", source_tiger: str = "random", excluded: set[str] | None = None) -> list[dict]:
    if not namespace or split not in ("development", "heldout") or per_phase <= 0 or games <= 0:
        raise ValueError("declare a namespace, partition, positive phase count, and game budget")
    pool = {"placement": {}, "movement": {}}
    excluded = excluded or set()
    goat, tiger = make_anchor(source_goat), make_anchor(source_tiger)
    results = play_match(goat, tiger, games, seed=game_seed("goat", f"{source_goat}-{source_tiger}", namespace), trace=True)
    for result in results:
        for mover, state, _ in result.trace:
            if mover != "goat" or not encoding.get_legal_action_ids(state):
                continue
            row = position_row(state)
            group = symmetry_group(row)
            # Select a representative per symmetry group before assigning the partition.
            partition = "heldout" if int(group[:8], 16) % 2 else "development"
            if group not in excluded and partition == split:
                pool[state.phase].setdefault(group, {**row, "symmetry_group": group})
    rng = np.random.default_rng(game_seed("goat", split, namespace))
    out = []
    for phase in pool:
        keys = sorted(pool[phase])
        if len(keys) < per_phase:
            raise ValueError(f"{phase}: only {len(keys)} distinct groups, need {per_phase}; increase source games")
        indices = rng.choice(len(keys), size=per_phase, replace=False)
        out.extend({**pool[phase][keys[int(i)]], "split": split} for i in indices)
    return out


class TacticalCounters:
    def __init__(self):
        self.phases = {phase: Counter() for phase in ("placement", "movement")}

    def observe(self, state, logits: np.ndarray, action: int | None = None) -> int:
        legal = encoding.get_legal_action_mask(state).astype(bool)
        ids = np.flatnonzero(legal)
        if logits.shape != (encoding.ACTION_COUNT,) or not np.isfinite(logits[ids]).all():
            raise ValueError("policy must return finite legal logits with the canonical action shape")
        safe = safe_goat_action_mask(state, legal).astype(bool)
        greedy = int(ids[np.argmax(logits[ids])])
        choice = greedy if action is None else action
        if not legal[choice]:
            raise ValueError("audit received an illegal decision")
        p = np.exp(logits[ids].astype(np.float64) - logits[ids].max())
        p /= p.sum()
        unsafe_mass = float(p[~safe[ids]].sum())
        count = self.phases[state.phase]
        count.update(states=1, no_safe=int(not safe.any()), all_safe=int(np.array_equal(safe, legal)),
                     unsafe_choices=int(not safe[choice]), unsafe_mass_sum=unsafe_mass)
        if safe.any():
            count.update(eligible=1, avoidable_unsafe_choices=int(not safe[choice]),
                         eligible_unsafe_mass_sum=unsafe_mass)
        return greedy

    def summary(self) -> dict:
        result = {}
        for phase, count in self.phases.items():
            n, eligible = count["states"], count["eligible"]
            result[phase] = {**dict(count), "states": n, "eligible": eligible,
                             "no_safe": count["no_safe"], "all_safe": count["all_safe"],
                             "unsafe_greedy_rate": count["avoidable_unsafe_choices"] / eligible if eligible else None,
                             "no_safe_fraction": count["no_safe"] / n if n else None,
                             "mean_unsafe_mass": count["unsafe_mass_sum"] / n if n else None,
                             "eligible_mean_unsafe_mass": count["eligible_unsafe_mass_sum"] / eligible if eligible else None}
        return result


class AuditedGoat(GreedyPolicy):
    def __init__(self, policy):
        super().__init__(policy, "goat", goat_mask="legal")
        self.audit = TacticalCounters()

    def act(self, state, legal_ids, rng):
        obs = torch.from_numpy(encoding.encode_state(state)).unsqueeze(0)
        with torch.no_grad():
            logits = self.policy(obs)[0].cpu().numpy()
        return self.audit.observe(state, logits)


def evaluate(ref, positions: list[dict], *, positions_hash: str, opponents: list[str], games: int,
             namespace: str, tablebase=None, frozen_tigers: list[str] | None = None) -> list[dict]:
    policy = load_checkpoint(ref.path).policy
    shared = TacticalCounters()
    exact = Counter()
    inference_seconds = 0.
    for row in positions:
        state = position_state(row)
        if state.current != "goat" or state.status != "playing":
            raise ValueError("common audit positions must be live goat decisions")
        with torch.no_grad():
            start = time.perf_counter()
            logits = policy(torch.from_numpy(encoding.encode_state(state)).unsqueeze(0))[0].cpu().numpy()
            inference_seconds += time.perf_counter() - start
        action = shared.observe(state, logits)
        if tablebase is not None and state.phase == "movement":
            from .exact import ORDER, mover_outcome

            before = tablebase.value(state)
            if before is not None:
                exact.update(moves=1)
                if before.result != "loss":
                    after, _ = mover_outcome(state, action, tablebase)
                    exact.update(eligible=1, blunders=int(ORDER[after] < ORDER[before.result]))
                    safe = safe_goat_action_mask(state, encoding.get_legal_action_mask(state))
                    legal_count = len(encoding.get_legal_action_ids(state))
                    informative = 0 < int(safe.sum()) < legal_count
                    if informative:
                        safe_preserves = any(ORDER[mover_outcome(state, int(a), tablebase)[0]] >= ORDER[before.result]
                                             for a in np.flatnonzero(safe))
                        exact.update(informative_eligible=1, informative_forced_value_loss=int(not safe_preserves))
    meta = {"run": ref.run_id, "arm": ref.arm, "algorithm": ref.algorithm, "seed": ref.seed,
            "step": ref.step, "mode": "greedy+legal", "training_goat_mask": ref.goat_mask, "goat_mask": "legal",
            "checkpoint_sha256": sha256_file(ref.path), "evaluator_sha256": sha256_file(__file__)}
    partitions = {row.get("split", "historical") for row in positions}
    if not positions or len(partitions) != 1:
        raise ValueError("audit positions must form one nonempty declared partition")
    rows = [{**meta, "cohort": "common", "positions_sha256": positions_hash, "positions_partition": partitions.pop(),
             "phases": shared.summary(), "exact": dict(exact),
             "inference_ms_per_position": 1000 * inference_seconds / len(positions)}]
    matches = [(opponent, make_anchor(opponent), {}) for opponent in opponents] if games else []
    for path in frozen_tigers or []:
        checkpoint = load_checkpoint(path)
        if checkpoint.meta.get("role") not in ("tiger", "both"):
            raise ValueError(f"frozen opponent is not a tiger checkpoint: {path}")
        name = f"frozen-{checkpoint.meta['algorithm']}-s{checkpoint.meta['seed']}-step{checkpoint.step}"
        matches.append((name, GreedyPolicy(checkpoint.policy, "tiger"), {"opponent_checkpoint_sha256": sha256_file(path)}))
    if matches and games <= 0:
        raise ValueError("frozen-opponent evaluations require a positive game budget")
    for opponent, tiger, provenance in matches:
        player = AuditedGoat(policy)
        results = play_match(player, tiger, games, seed=game_seed("goat", opponent, namespace), trace=tablebase is not None)
        trajectory_exact = exact_trajectories(results, tablebase) if tablebase is not None else {}
        rows.append({**meta, "cohort": "trajectory", "opponent": opponent, "opening_namespace": namespace,
                     "phases": player.audit.summary(), "end_counts": dict(Counter(r.end for r in results)),
                     "exact": trajectory_exact, **provenance, **summarize(results, "goat")})
    return rows


def exact_trajectories(results, tablebase) -> dict:
    """Placement survival/entry value and movement blunders on unassisted games."""
    from .exact import ORDER, mover_outcome

    counts = Counter()
    entries = Counter()
    for result in results:
        if result.phase2_entry_ply is None:
            counts.update(placement_losses=int(result.winner == "tiger"))
        else:
            counts.update(entry_positions=1)
            # The trace contains pre-move states; derive entry from the last placement move.
            _, before, action = result.trace[result.phase2_entry_ply - 1]
            entry = encoding.apply_encoded_action(before, action)
            value = tablebase.value(entry)
            if value is None:
                counts.update(entry_uncovered=1)
            else:
                goat_value = value.result if entry.current == "goat" else {"win": "loss", "loss": "win", "draw": "draw"}[value.result]
                entries[f"{entry.goats_captured}/{goat_value}"] += 1
        for mover, state, action in result.trace:
            if mover != "goat" or state.phase != "movement":
                continue
            counts.update(movement_moves=1)
            value = tablebase.value(state)
            if value is None:
                continue
            counts.update(covered_moves=1)
            if value.result != "loss":
                after, _ = mover_outcome(state, action, tablebase)
                counts.update(eligible_moves=1, blunders=int(ORDER[after] < ORDER[value.result]))
    n, eligible = counts["movement_moves"], counts["eligible_moves"]
    return {**dict(counts), "games": len(results), "entry_value_counts": dict(entries),
            "blunders_per_move": counts["blunders"] / n if n else None,
            "blunders_per_eligible_move": counts["blunders"] / eligible if eligible else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("positions")
    build.add_argument("--namespace", required=True)
    build.add_argument("--split", required=True, choices=("development", "heldout"))
    build.add_argument("--per-phase", type=int, default=100)
    build.add_argument("--games", type=int, default=100)
    build.add_argument("--source-goat", default="ab1")
    build.add_argument("--source-tiger", default="random")
    build.add_argument("--exclude", nargs="*", default=[])
    build.add_argument("--out", required=True)
    audit = sub.add_parser("evaluate")
    audit.add_argument("--run-dir", required=True)
    audit.add_argument("--positions", required=True)
    audit.add_argument("--out", required=True)
    audit.add_argument("--opponents", nargs="+", default=["ab4r"])
    audit.add_argument("--games", type=int, default=0, help="0 audits the common set only")
    audit.add_argument("--opening-namespace", required=True)
    audit.add_argument("--steps", nargs="+", type=int, help="default: final goat checkpoint")
    audit.add_argument("--tablebase")
    audit.add_argument("--frozen-tigers", nargs="+", default=[], help="explicit frozen tiger checkpoint paths; hashes are recorded")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    protected = [output]
    if args.action == "positions":
        protected += [Path(str(output) + ".manifest.json"), Path(str(output) + ".generator.py")]
    if any(path.exists() for path in protected):
        parser.error(f"refusing to overwrite audit artifact or sidecar {output}")
    if args.action == "positions":
        excluded = {symmetry_group(row) for path in args.exclude
                    for row in map(json.loads, filter(str.strip, Path(path).read_text().splitlines()))}
        rows = build_positions(namespace=args.namespace, per_phase=args.per_phase, games=args.games, split=args.split,
                               source_goat=args.source_goat, source_tiger=args.source_tiger, excluded=excluded)
        with output.open("x") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        source_path = Path(str(output) + ".generator.py")
        with source_path.open("x") as f:
            f.write(Path(__file__).read_text())
        with Path(str(output) + ".manifest.json").open("x") as f:
            json.dump({"cli": vars(args), "positions_sha256": sha256_file(output),
                       "generator_sha256": sha256_file(source_path), "generator_source": str(source_path),
                       "excluded_inputs": {path: sha256_file(path) for path in args.exclude}}, f, indent=2)
    else:
        positions = [json.loads(line) for line in Path(args.positions).read_text().splitlines() if line.strip()]
        refs = [r for r in list_checkpoints(args.run_dir) if r.role in ("goat", "both")]
        chosen = [r for r in refs if r.step in args.steps] if args.steps else [max(refs, key=lambda r: r.step)]
        if args.steps and set(args.steps) != {r.step for r in chosen}:
            parser.error("requested audit checkpoints are missing")
        tb = None
        if args.tablebase:
            from ..tablebase import Tablebase

            tb = Tablebase(args.tablebase)
        rows = [row for ref in chosen for row in evaluate(ref, positions, positions_hash=sha256_file(args.positions),
                opponents=args.opponents, games=args.games, namespace=args.opening_namespace, tablebase=tb,
                frozen_tigers=args.frozen_tigers)]
        if tb is not None:
            for row in rows:
                row["tablebase_sha256"] = sha256_file(args.tablebase)
        with output.open("x") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"wrote {len(rows)} rows to {output}; SHA-256 {sha256_file(output)}")


if __name__ == "__main__":
    main()
