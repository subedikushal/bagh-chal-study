"""Co-evolutionary self-play for the model-free learners (PPO and A2C).

One *chain* = (algorithm, seed). A chain owns a goat learner and a tiger
learner that train against each other and only each other (no cross-algorithm
contamination). Training alternates in short phases: the goat learner trains
``--phase-steps`` agent steps against a pool built from the tiger learner
(latest policy 0.5, a uniformly drawn earlier snapshot 0.3, uniform random 0.2;
the opponent is drawn once per episode), then the tiger learner does the same
against the goat learner. Every phase ends with a dense checkpoint of both
learners; every checkpoint is kept, and the *final* checkpoint is the reported
model (no in-training model selection).

    python -m training.cotrain --algorithm ppo --seed 100 --steps-per-role 2000000 \
        --out runs/competitive/ppo/seed100
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import time
from datetime import datetime, timezone

import numpy as np
import torch

from .algorithms import a2c as a2c_mod
from .algorithms import common
from .algorithms import ppo as ppo_mod
from .baghchal.environment import BaghChalEnv
from .baghchal.opponents import RandomOpponent
from .baghchal.reward import SAFE_GOAT_WEIGHT, CompetitiveReward, RewardModel
from .baghchal.safe_mask import GOAT_MASK_MODES
from .exact_players import MODES as EXACT_OPPONENT_MODES
from .exact_values import DEFAULT_VALUES
from .experiment_log import make_run_logger
from .loops import ActorCriticLoop
from .pools import AlphaBetaOpponent, StochasticPolicyOpponent, build_role_pool
from .safety_teaching import MODES, ORACLES, ROLES as TEACHING_ROLES, SafetyTeacher, TeachingConfig

ROLES = ("goat", "tiger")
ALGORITHMS = ("ppo", "a2c")
#: Learning rates chosen once, before the campaign, with the same budget for every
#: algorithm: {1e-4, 3e-4, 1e-3} x {goat, tiger} x 2 held-out seeds, 150k steps vs a
#: random opponent, highest mean win rate over roles and seeds (seeds 1-2; the
#: campaign uses seeds >= 100).
DEFAULT_LR = {"ppo": 1e-3, "a2c": 1e-3}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Co-evolutionary self-play for PPO and A2C")
    p.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps-per-role", type=int, default=2_000_000)
    p.add_argument("--phase-steps", type=int, default=50_000)
    p.add_argument("--max-plies", type=int, default=600)
    p.add_argument("--goat-mask", default="legal", choices=GOAT_MASK_MODES)
    p.add_argument("--reward", default="shaped", choices=["shaped", "sparse", "competitive"])
    p.add_argument("--potential", choices=("board", "exact"), default="board",
                   help="shaping potential of the competitive reward: the board score, or the exact score of --exact-values")
    p.add_argument("--exact-values", default=DEFAULT_VALUES, help="values directory of the exact score (--potential exact)")
    p.add_argument("--lr", type=float, default=None, help="learning rate (default: per-algorithm, see DEFAULT_LR)")
    p.add_argument("--hidden", type=int, default=128, help="width of the policy and critic MLPs (a capacity control uses 256)")
    p.add_argument("--horizon", type=int, default=512, help="rollout length for PPO/A2C")
    p.add_argument("--pool-weights", type=float, nargs=3, default=(0.5, 0.3, 0.2),
                   metavar=("LATEST", "SNAPSHOT", "RANDOM"))
    p.add_argument("--anchor-depths", type=int, nargs="*", default=[],
                   help="add alpha-beta opponents of these depths to the training pool (anchor-curriculum arm)")
    p.add_argument("--anchor-weight", type=float, default=0.0, help="share of episodes played against the alpha-beta anchors")
    p.add_argument("--exact-opponent-weight", type=float, default=0.0,
                   help="share of episodes played against the exact-score opponent (--potential exact; PPO/A2C)")
    p.add_argument("--exact-opponent-epsilon", type=float, default=0.1, help="the exact-score opponent's random-move rate")
    p.add_argument("--exact-opponent-mode", choices=EXACT_OPPONENT_MODES, default="greedy",
                   help="the exact-score opponent plays the best score (greedy) or narrows the other side's replies (trap)")
    p.add_argument("--probe-games", type=int, default=20, help="greedy games vs random after each phase (monitoring only)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True, help="run directory")
    p.add_argument("--arm", default=None, help="explicit experiment arm recorded in the manifest")
    p.add_argument("--protocol-hash", default=None, help="SHA-256 of the frozen campaign configuration")
    p.add_argument("--teaching", choices=MODES, default="ordinary")
    p.add_argument("--teaching-coefficient", type=float, default=0.1)
    p.add_argument("--teaching-candidates", type=int, default=64)
    p.add_argument("--teaching-batch-size", type=int, default=16)
    p.add_argument("--withdrawal-fraction", type=float, default=0.2)
    p.add_argument("--teaching-oracle", choices=ORACLES, default="one-ply-capture", help="how the taught set of a state is labelled")
    p.add_argument("--teaching-margin", type=float, default=0.02, help="exact-score oracle: the taught moves score within this of the best")
    p.add_argument("--teaching-updates", type=int, default=1, help="auxiliary updates per rollout")
    p.add_argument("--teaching-symmetric", action="store_true", help="show each taught state under a random board symmetry")
    p.add_argument("--teaching-roles", choices=TEACHING_ROLES, default="goat", help="teach the goat only, or both roles")
    args = p.parse_args(argv)
    try:
        teaching_config(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.steps_per_role <= 0 or args.phase_steps <= 0 or args.horizon <= 0:
        p.error("decision budget, phase steps, and horizon must be positive")
    if args.potential == "exact" and args.reward != "competitive":
        p.error("--potential exact requires --reward competitive")
    if not 0.0 <= args.exact_opponent_weight < 1.0:
        p.error("--exact-opponent-weight must lie in [0, 1)")
    if not 0.0 <= args.exact_opponent_epsilon <= 1.0:
        p.error("--exact-opponent-epsilon must lie in [0, 1]")
    if args.exact_opponent_weight > 0 and args.potential != "exact":
        p.error("--exact-opponent-weight above 0 requires --potential exact")
    if args.teaching != "ordinary" and args.goat_mask != "legal":
        p.error("safety teaching requires the plain legal mask")
    if args.protocol_hash and not re.fullmatch(r"[0-9a-f]{64}", args.protocol_hash):
        p.error("protocol hash must be a SHA-256 hex digest")
    if bool(args.anchor_depths) != (args.anchor_weight > 0):
        p.error("--anchor-depths and --anchor-weight must be given together")
    if args.anchor_weight + args.exact_opponent_weight >= 1.0:
        p.error("--anchor-weight and --exact-opponent-weight must sum to less than 1")
    return args


def teaching_config(args) -> TeachingConfig:
    return TeachingConfig(args.teaching, args.teaching_coefficient, args.teaching_candidates,
                          args.teaching_batch_size, args.withdrawal_fraction, args.teaching_oracle, args.teaching_margin,
                          args.teaching_updates, args.teaching_symmetric, args.teaching_roles, args.exact_values)


def make_learner(algorithm: str, seed: int, device: str, lr: float | None = None, hidden: int = 128):
    torch.manual_seed(seed)
    lr = DEFAULT_LR[algorithm] if lr is None else lr
    if algorithm == "ppo":
        return ppo_mod.PPO(device=device, seed=seed, lr=lr, hidden=hidden)
    return a2c_mod.A2C(device=device, seed=seed, lr=lr, hidden=hidden)


def policy_of(algorithm: str, learner) -> torch.nn.Module:
    return learner.actor


def opponent_of(algorithm: str, learner, role: str, args: argparse.Namespace, snapshot: bool = False):
    return StochasticPolicyOpponent(
        policy_of(algorithm, learner), role, mode="sample", device=args.device,
        goat_mask=args.goat_mask if role == "goat" else "legal", snapshot=snapshot,
    )


def build_reward(args: argparse.Namespace, role: str):
    if args.reward == "sparse":
        return None
    if args.reward == "competitive":
        if args.potential == "exact":
            from .exact_score import ExactReward

            return ExactReward(role, values=args.exact_values)
        return CompetitiveReward(role)
    return RewardModel(role=role, gamma=0.99, shaping_scale=1.0, blunder_scale=0.0)


#: The teaching options that a manifest's command line lists only when they differ from these defaults.
TEACHING_DEFAULTS = {"teaching_oracle": "one-ply-capture", "teaching_margin": 0.02, "teaching_updates": 1,
                     "teaching_symmetric": False, "teaching_roles": "goat"}


def cli_record(args: argparse.Namespace) -> dict:
    """The command line as a manifest records it: the potential options appear only when the potential is exact, the exact-score
    values when either the potential or the teaching oracle is, each teaching option only when it differs from its default, and
    the exact-score opponent's options only when it is used; the search learners' symmetric-training and trap-game options appear only
    when set."""
    exact_values = args.potential == "exact" or args.teaching_oracle == "exact-score"
    return {k: v for k, v in vars(args).items()
            if (k != "potential" or args.potential == "exact") and (k != "exact_values" or exact_values)
            and (k not in TEACHING_DEFAULTS or v != TEACHING_DEFAULTS[k])
            and (not k.startswith("exact_opponent_") or vars(args).get("exact_opponent_weight", 0.0) > 0)
            and (k != "symmetric_training" or v) and (k != "trap_frac" or v > 0)
            and (k != "trap_epsilon" or vars(args).get("trap_frac", 0.0) > 0)}


def competitive_fields(args: argparse.Namespace) -> dict:
    """The competitive reward's settings for a manifest or checkpoint; the exact potential adds its own and drops the placement
    credit, and the default (board) potential adds nothing."""
    if args.reward != "competitive":
        return {}
    if args.potential != "exact":
        return {"safe_goat_weight": SAFE_GOAT_WEIGHT, "placement_defense": True, "tactical_board": True}
    from .exact_score import shared

    return {"safe_goat_weight": SAFE_GOAT_WEIGHT, "placement_defense": False, "tactical_board": True,
            "potential": "exact", "exact_values": shared(args.exact_values).signature()}


def probe_vs_random(policy, role: str, games: int, seed: int, args: argparse.Namespace) -> dict:
    """Greedy play vs a uniform-random opponent (a sanity signal during training, not a metric)."""
    wins = losses = draws = 0
    for g in range(games):
        env = BaghChalEnv(
            agent_role=role,
            opponent=RandomOpponent(np.random.default_rng(seed * 7919 + g)),
            max_plies=args.max_plies,
            seed=seed * 104729 + g,
            goat_mask=args.goat_mask,
            adjudicate_draws=getattr(args, "reward", None) == "competitive",
        )
        obs, info = env.reset()
        while True:
            legal = np.flatnonzero(info["action_mask"])
            with torch.no_grad():
                logits = policy(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            action = int(legal[int(np.argmax(logits[legal]))])
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        winner = {"tigers-win": "tiger", "goats-win": "goat"}.get(info["status"])
        if winner == role:
            wins += 1
        elif winner is None:
            draws += 1
        else:
            losses += 1
    return {"games": games, "wins": wins, "draws": draws, "losses": losses}


def checkpoint_meta(args, role: str, learner, step: int, t_start: float, cpu_start: float = 0.) -> dict:
    return {
        "algorithm": args.algorithm,
        "role": role,
        "seed": args.seed,
        "timesteps": int(step),
        "goat_mask": args.goat_mask,
        "reward": args.reward,
        **competitive_fields(args),
        "hyperparameters": learner.hyperparameters(),
        "hidden": learner.hidden,
        "cpu_seconds": round(time.process_time() - cpu_start, 1),
        "wall_seconds": round(time.time() - t_start, 1),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "framework": f"pytorch {torch.__version__}",
        "git_commit": common.git_commit(),
        "teaching": teaching_config(args).as_dict(),
        "protocol_hash": args.protocol_hash,
    }


def teaching_snapshot(loops) -> dict | None:
    """The goat teacher's counts, or the counts of each role's teacher when both roles are taught."""
    if loops["tiger"].teacher is not None:
        return {role: loops[role].teacher.snapshot() for role in ROLES}
    return loops["goat"].teacher.snapshot() if loops["goat"].teacher else None


def main(argv=None) -> None:
    args = parse_args(argv)
    out = args.out
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"refusing to overwrite nonempty run directory: {out}")
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    t_start = time.time()
    cpu_start = time.process_time()
    algorithm = args.algorithm
    config = teaching_config(args)
    withdrawal_step = config.active_until(args.steps_per_role)

    seeds = {"goat": args.seed * 1000 + 1, "tiger": args.seed * 1000 + 2}
    learners = {r: make_learner(algorithm, seeds[r], args.device, args.lr, args.hidden) for r in ROLES}
    pool_rng = np.random.default_rng(args.seed * 1000 + 3)
    envs, loops = {}, {}
    for role in ROLES:
        envs[role] = BaghChalEnv(
            agent_role=role,
            opponent=RandomOpponent(np.random.default_rng(seeds[role] + 10)),
            max_plies=args.max_plies,
            seed=seeds[role],
            reward_model=build_reward(args, role),
            goat_mask=args.goat_mask,
            adjudicate_draws=getattr(args, "reward", None) == "competitive",
        )
        # goat teacher streams S+21..23, tiger teacher S+28..30 (as in selfplay): the two must not overlap
        teacher = (SafetyTeacher(config, seeds[role] + (20 if role == "goat" else 26), withdrawal_step)
                   if config.mode != "ordinary" and (role == "goat" or config.roles == "both") else None)
        loops[role] = ActorCriticLoop(learners[role], envs[role], horizon=args.horizon, teacher=teacher)

    manifest = {
        "kind": "cotrain",
        "arm": args.arm or os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(out)))),
        "algorithm": algorithm,
        "seed": args.seed,
        "steps_per_role": args.steps_per_role,
        "phase_steps": args.phase_steps,
        "max_plies": args.max_plies,
        "goat_mask": args.goat_mask,
        "reward": args.reward,
        **competitive_fields(args),
        "pool_weights": list(args.pool_weights),
        "anchor_depths": list(args.anchor_depths),
        "anchor_weight": args.anchor_weight,
        "hyperparameters": {r: learners[r].hyperparameters() for r in ROLES},
        **({"exact_opponent": {"weight": args.exact_opponent_weight, "epsilon": args.exact_opponent_epsilon,
                               "mode": args.exact_opponent_mode}} if args.exact_opponent_weight > 0 else {}),
        "teaching": config.as_dict(),
        "withdrawal_step": withdrawal_step,
        "protocol_hash": args.protocol_hash,
        "cli": cli_record(args),
    }
    logger = make_run_logger(os.path.dirname(os.path.abspath(out)), "", os.path.basename(os.path.normpath(out)), manifest)
    # RunLogger lives in <parent>/<name>; point it at exactly ``out``.
    assert logger is not None and os.path.abspath(logger.run_dir) == os.path.abspath(out)

    anchors = [AlphaBetaOpponent(d) for d in args.anchor_depths]
    exact = None
    if args.exact_opponent_weight > 0:
        from .exact_players import ExactScorePlayer
        from .exact_score import shared

        exact = ExactScorePlayer(shared(args.exact_values), args.exact_opponent_epsilon, args.exact_opponent_mode)
    snapshots = {r: [] for r in ROLES}
    phase_targets = set(range(args.phase_steps, args.steps_per_role, args.phase_steps)) | {args.steps_per_role}
    if args.protocol_hash and 0 < withdrawal_step < args.steps_per_role:
        phase_targets.add(withdrawal_step)  # save the common pre-withdrawal checkpoint in B/U/T
    try:
        for phase, target in enumerate(sorted(phase_targets), 1):
            for role in ROLES:
                other = "tiger" if role == "goat" else "goat"
                latest = opponent_of(algorithm, learners[other], other, args)
                pool = build_role_pool(latest, snapshots[other], pool_rng, tuple(args.pool_weights), anchors, args.anchor_weight,
                                       exact, args.exact_opponent_weight)
                envs[role].opponent = pool
                loops[role].reset_episode()

                def on_event(kind, _role=role, **fields):
                    logger.event(kind, role=_role, phase=phase, **fields)

                stats = loops[role].run(target - learners[role].steps, on_event)
                logger.event("phase", role=role, phase=phase, pool_size=len(pool.opponents), **stats)
            for role in ROLES:
                learner = learners[role]
                step = learner.steps
                path = os.path.join(out, "checkpoints", f"{role}_step{step}.pt")
                meta = checkpoint_meta(args, role, learner, step, t_start, cpu_start)
                meta['rl_updates'] = loops[role].rl_updates
                if loops[role].teacher is not None:
                    meta['teaching_counts'] = loops[role].teacher.snapshot()
                common.save_checkpoint(
                    path, policy_of(algorithm, learner), step,
                    meta, critic=getattr(learner, "critic", None),
                )
                logger.event("checkpoint", role=role, phase=phase, steps=step, path=path)
                if args.probe_games:
                    res = probe_vs_random(policy_of(algorithm, learner), role, args.probe_games, args.seed + phase, args)
                    logger.event("probe", role=role, phase=phase, steps=step, opponent="random", **res)
                snapshots[role].append(opponent_of(algorithm, learner, role, args, snapshot=True))
        logger.finish(status="ok", steps={r: learners[r].steps for r in ROLES},
                      training_wall_time_s=time.time() - t_start,
                      cpu_time_s=time.process_time() - cpu_start, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      teaching=teaching_snapshot(loops))
    except BaseException as exc:
        logger.finish(status="error", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
