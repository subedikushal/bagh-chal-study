"""Self-play driver for the search algorithms (AlphaZero, MuZero).

One chain = (algorithm, seed). A single network plays *both* roles against
itself with MCTS; every ply is a training sample for the side that moved. The
budget is ``--steps-per-role`` agent decisions (searches) per role, so it is
comparable to the model-free learners' per-role environment steps; the wall
clock and CPU cost per step is logged so curves can also be drawn against
compute. Dense checkpoints every ``--checkpoint-steps`` (per role), all kept.

    python -m training.selfplay --algorithm alphazero --seed 100 \
        --steps-per-role 300000 --out runs/competitive/alphazero/seed100
"""

from __future__ import annotations

import argparse
import os
import re
import resource
import time
import types
from datetime import datetime, timezone

import torch

from .algorithms import common
from .cotrain import cli_record, probe_vs_random
from .exact_values import DEFAULT_VALUES
from .experiment_log import make_run_logger
from .extension_teaching import BothRoles, SearchTeacher
from .safety_teaching import MODES, ORACLES, ROLES, TeachingConfig

ALGORITHMS = ("alphazero", "muzero")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AlphaZero / MuZero self-play")
    p.add_argument("--algorithm", required=True, choices=ALGORITHMS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps-per-role", type=int, default=300_000)
    p.add_argument("--sims", type=int, default=40)
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--reward", default="shaped", choices=["shaped", "sparse", "competitive"],
                   help="shaped: leaf value = network + role potential (value initialisation == potential shaping); "
                        "sparse: canonical terminal-only targets")
    p.add_argument("--potential", choices=("board", "exact"), default="board",
                   help="shaping potential of the competitive reward: the board score, or the exact score of --exact-values")
    p.add_argument("--exact-values", default=DEFAULT_VALUES, help="values directory of the exact score (--potential exact)")
    p.add_argument("--random-frac", type=float, default=0.2, help="fraction of games where one role plays uniform-random")
    p.add_argument("--symmetric-training", action="store_true",
                   help="train each sample under a random one of the 8 board symmetries (MuZero: one per unroll)")
    p.add_argument("--trap-frac", type=float, default=0.0,
                   help="fraction of games where one random side plays the exact score's trap player (needs --potential exact); only the searching side is trained")
    p.add_argument("--trap-epsilon", type=float, default=0.1, help="the trap player's random-move rate")
    p.add_argument("--games-per-iter", type=int, default=8)
    p.add_argument("--train-steps-per-iter", type=int, default=25)
    p.add_argument("--checkpoint-steps", type=int, default=25_000, help="per-role step interval between checkpoints")
    p.add_argument("--max-plies", type=int, default=600)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--unroll", type=int, default=5, help="MuZero unroll steps")
    p.add_argument("--probe-games", type=int, default=20, help="greedy policy-head games vs random per checkpoint (monitoring only)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument('--arm', default=None)
    p.add_argument('--protocol-hash', default=None)
    p.add_argument('--teaching', choices=MODES, default='ordinary')
    p.add_argument('--teaching-coefficient', type=float, default=.1)
    p.add_argument('--teaching-candidates', type=int, default=64)
    p.add_argument('--teaching-batch-size', type=int, default=16)
    p.add_argument('--teaching-block-size', type=int, default=512)
    p.add_argument('--withdrawal-fraction', type=float, default=.2)
    p.add_argument('--teaching-oracle', choices=ORACLES, default='one-ply-capture', help='how the taught set of a searched root is labelled')
    p.add_argument('--teaching-margin', type=float, default=.02, help='exact-score oracle: the taught moves score within this of the best')
    p.add_argument('--teaching-updates', type=int, default=1, help='auxiliary updates per block')
    p.add_argument('--teaching-symmetric', action='store_true', help='show each taught root under a random board symmetry')
    p.add_argument('--teaching-roles', choices=ROLES, default='goat', help='teach the goat roots, or the roots of both roles')
    args = p.parse_args(argv)
    try:
        teaching_config(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.potential == "exact" and args.reward != "competitive":
        p.error("--potential exact requires --reward competitive")
    if not 0.0 <= args.trap_frac <= 1.0:
        p.error("--trap-frac must lie in [0, 1]")
    if args.trap_frac > 0 and args.potential != "exact":
        p.error("--trap-frac requires --potential exact")
    if args.random_frac + args.trap_frac > 1.0:
        p.error("--random-frac plus --trap-frac must not exceed 1")
    if not 0.0 <= args.trap_epsilon <= 1.0:
        p.error("--trap-epsilon must lie in [0, 1]")
    if min(args.steps_per_role, args.sims, args.games_per_iter, args.train_steps_per_iter,
           args.checkpoint_steps, args.teaching_block_size) <= 0:
        p.error('budgets, search simulations, iteration sizes and block/checkpoint sizes must be positive')
    if args.protocol_hash and not re.fullmatch(r'[0-9a-f]{64}', args.protocol_hash):
        p.error('protocol hash must be SHA-256 hex')
    return args


def teaching_config(args):
    return TeachingConfig(args.teaching, args.teaching_coefficient, args.teaching_candidates,
                          args.teaching_batch_size, args.withdrawal_fraction, args.teaching_oracle, args.teaching_margin,
                          args.teaching_updates, args.teaching_symmetric, args.teaching_roles, args.exact_values)


def make_teacher(args, config, withdrawal):
    """The search teacher of a run: none when ordinary, one goat teacher, or a goat and a tiger teacher for roles both."""
    if config.mode == 'ordinary':
        return None
    goat = SearchTeacher(config, args.seed * 1000 + 21, withdrawal, args.teaching_block_size)
    if config.roles == 'goat':
        return goat
    return BothRoles(goat, SearchTeacher(config, args.seed * 1000 + 28, withdrawal, args.teaching_block_size, 'tiger'))


def make_agent(args: argparse.Namespace):
    common_kw = dict(
        seed=args.seed, sims=args.sims, c_puct=args.c_puct, random_frac=args.random_frac, reward=args.reward, lr=args.lr, batch_size=args.batch_size,
        buffer_size=args.buffer_size, hidden=args.hidden, device=args.device,
        **({"potential": "exact", "exact_values": args.exact_values} if args.potential == "exact" else {}),
        **({"symmetric_training": True} if args.symmetric_training else {}),
        **({"trap_frac": args.trap_frac, "trap_epsilon": args.trap_epsilon} if args.trap_frac > 0 else {}),
    )
    if args.algorithm == "alphazero":
        from .algorithms.alphazero import AlphaZero

        return AlphaZero(**common_kw)
    from .algorithms.muzero import MuZero

    return MuZero(unroll_steps=args.unroll, **common_kw)


def main(argv=None) -> None:
    args = parse_args(argv)
    out = args.out
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f'refusing to overwrite nonempty run directory: {out}')
    os.makedirs(os.path.join(out, "checkpoints"), exist_ok=True)
    t_start = time.time()
    cpu_start = time.process_time()
    agent = make_agent(args)
    config = teaching_config(args)
    withdrawal = config.active_until(args.steps_per_role)
    teacher = make_teacher(args, config, withdrawal)
    manifest = {
        "kind": "selfplay", "algorithm": args.algorithm, "seed": args.seed,
        "steps_per_role": args.steps_per_role, "max_plies": args.max_plies, "goat_mask": "legal", "reward": args.reward,
        "hyperparameters": agent.hyperparameters(),
        "cli": cli_record(args),
        **agent._exact_fields(),
        'arm':args.arm or os.path.basename(os.path.dirname(os.path.dirname(os.path.normpath(out)))),
        'protocol_hash':args.protocol_hash, 'teaching':config.as_dict(), 'withdrawal_step':withdrawal,
        'supervision':{'objective':'root-safe-set-mass', 'priority':'root-prior-unsafe-mass',
                       'block_size':args.teaching_block_size, 'auxiliary_max_grad_norm':.5,
                       'query_scope':'real searched goat and tiger roots' if config.roles == 'both' else 'real searched goat roots', 'update_timing':'between real decisions'},
    }
    logger = make_run_logger(os.path.dirname(os.path.abspath(out)), "", os.path.basename(os.path.normpath(out)), manifest)
    assert logger is not None and os.path.abspath(logger.run_dir) == os.path.abspath(out)
    probe_args = types.SimpleNamespace(max_plies=args.max_plies, goat_mask="legal", reward=args.reward)
    next_ckpt = args.checkpoint_steps
    loss = None
    rl_updates = 0

    def metadata(counters, kind):
        return {'seed':args.seed, 'timesteps':min(counters.values()), 'role':'both',
                'goat_mask':'legal', 'reward':args.reward, 'hyperparameters':agent.hyperparameters(),
                'cpu_seconds':round(time.process_time()-cpu_start,1), 'wall_seconds':round(time.time()-t_start,1),
                'created_at':datetime.now(timezone.utc).isoformat(), 'framework':f'pytorch {torch.__version__}',
                'git_commit':common.git_commit(), 'protocol_hash':args.protocol_hash, 'checkpoint_kind':kind,
                'role_steps':dict(counters), 'teaching':config.as_dict(), 'rl_updates':rl_updates,
                **({'teaching_counts':teacher.snapshot()} if teacher else {})}

    def on_decision(state, obs, legal, searched, counters):
        if teacher:
            teacher.on_decision(state, obs, legal, searched, counters, agent)
        if state.current == 'goat' and searched and counters['goat'] == withdrawal:
            path = os.path.join(out, 'checkpoints', 'pre_withdrawal.pt')
            agent.save(path, min(counters.values()), metadata(counters, 'pre-withdrawal'))
            logger.event('withdrawal_checkpoint', steps=dict(counters), path=path,
                         teaching=teacher.snapshot() if teacher else None)
    try:
        it = 0
        while min(agent.steps.values()) < args.steps_per_role:
            it += 1
            observer = on_decision if args.protocol_hash or teacher else None
            games = [agent.play_game(args.max_plies, on_decision=observer) for _ in range(args.games_per_iter)]
            for _ in range(args.train_steps_per_iter):
                metrics = agent.train_step()
                if metrics is not None:
                    loss = metrics
                    rl_updates += 1
            done_steps = min(agent.steps.values())
            logger.event(
                "iteration", iteration=it, steps=dict(agent.steps), buffer=len(agent.buffer),
                loss=None if loss is None else round(loss["loss"], 6),
                policy_loss=None if loss is None else round(loss["policy_loss"], 6),
                value_loss=None if loss is None else round(loss["value_loss"], 6),
                goat_wins=sum(g.winner == "goat" for g in games), tiger_wins=sum(g.winner == "tiger" for g in games),
                draws=sum(g.winner is None for g in games), mean_plies=sum(g.plies for g in games) / len(games),
                steps_per_s=round(sum(agent.steps.values()) / max(1e-9, time.time() - t_start), 1),
                cpu_seconds=round(time.process_time(), 1),
                rl_updates=rl_updates,
                **({'teaching':teacher.snapshot()} if teacher else {}),
            )
            if done_steps >= next_ckpt or done_steps >= args.steps_per_role:
                path = os.path.join(out, "checkpoints", f"net_step{done_steps}.pt")
                meta = metadata(agent.steps, 'final' if done_steps >= args.steps_per_role else 'curve')
                agent.save(path, done_steps, meta)
                logger.event("checkpoint", steps=done_steps, path=path)
                if args.probe_games:
                    for role in ("goat", "tiger"):
                        res = probe_vs_random(agent.policy, role, args.probe_games, args.seed + it, probe_args)
                        logger.event("probe", role=role, steps=done_steps, opponent="random", **res)
                while next_ckpt <= done_steps:
                    next_ckpt += args.checkpoint_steps
        logger.finish(status="ok", steps=dict(agent.steps), teaching=teacher.snapshot() if teacher else None,
                      rl_updates=rl_updates, cpu_time_s=time.process_time()-cpu_start,
                      training_wall_time_s=time.time()-t_start, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except BaseException as exc:
        logger.finish(status="error", error=repr(exc))
        raise


if __name__ == "__main__":
    main()
