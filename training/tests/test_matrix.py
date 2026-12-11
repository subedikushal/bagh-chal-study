"""``ops.matrix``: the chains of both arms."""

from __future__ import annotations

import pytest

from ops import matrix


def test_both_arms_cover_the_four_algorithms_and_eight_seeds():
    assert matrix.ARMS == ("competitive", "exact-guided")
    assert matrix.COMPETITIVE == ("ppo", "a2c", "alphazero", "muzero") and matrix.SEEDS == tuple(range(100, 108))
    for arm in matrix.ARMS:
        for algorithm in matrix.COMPETITIVE:
            chain = matrix.Chain(arm, algorithm, 103)
            assert chain.run_dir == f"runs/{arm}/{algorithm}/seed103" and chain.name == f"bagh-{arm}-{algorithm}-s103"


def test_an_unknown_arm_or_algorithm_is_an_error():
    with pytest.raises(ValueError, match="unknown arm"):
        matrix.Chain("main", "ppo", 100).argv()
    with pytest.raises(ValueError, match="no dqn chains"):
        matrix.Chain("exact-guided", "dqn", 100).argv()


def test_search_chains_state_their_learning_rate_explicitly():
    for arm in matrix.ARMS:
        for algorithm in ("alphazero", "muzero"):
            argv = matrix.Chain(arm, algorithm, 100).argv()
            assert argv[argv.index("--lr") + 1] == f"{matrix.SEARCH_LR[algorithm]:g}"


def test_search_chains_run_to_the_full_budget():
    argv = matrix.Chain("competitive", "muzero", 100).argv()
    assert argv[argv.index("--steps-per-role") + 1] == "300000"


EXACT_GUIDED_ALGORITHMS = ("ppo", "a2c", "alphazero", "muzero")
EXACT_VALUES_FROM_THE_REPOSITORY_ROOT = "runs/exact-guided/source/results/exact-values"
COMPETITIVE_ARGV = {
    "ppo": ["-m", "training.cotrain", "--algorithm", "ppo", "--seed", "100", "--steps-per-role", "2000000", "--phase-steps", "50000",
            "--out", "runs/competitive/ppo/seed100", "--reward", "competitive"],
    "a2c": ["-m", "training.cotrain", "--algorithm", "a2c", "--seed", "100", "--steps-per-role", "2000000", "--phase-steps", "50000",
            "--out", "runs/competitive/a2c/seed100", "--reward", "competitive"],
    "alphazero": ["-m", "training.selfplay", "--algorithm", "alphazero", "--seed", "100", "--steps-per-role", "300000",
                  "--checkpoint-steps", "15000", "--out", "runs/competitive/alphazero/seed100", "--reward", "competitive",
                  "--lr", "0.0003"],
    "muzero": ["-m", "training.selfplay", "--algorithm", "muzero", "--seed", "100", "--steps-per-role", "300000",
               "--checkpoint-steps", "15000", "--out", "runs/competitive/muzero/seed100", "--reward", "competitive",
               "--lr", "0.0003"],
}


def _contains(argv: list[str], flags: list[str]) -> bool:
    return any(argv[i:i + len(flags)] == flags for i in range(len(argv) - len(flags) + 1))


def test_exact_guided_chain_argv():
    model_free = ("--reward competitive --potential exact --teaching targeted --teaching-oracle exact-score --teaching-margin 0.02 "
                  "--teaching-coefficient 1.0 --withdrawal-fraction 0 --teaching-candidates 256 --teaching-batch-size 128 "
                  "--teaching-updates 4 --teaching-symmetric --teaching-roles both --exact-opponent-weight 0.25 "
                  "--exact-opponent-epsilon 0.1 --exact-opponent-mode greedy").split()
    alphazero = ("--reward competitive --potential exact --symmetric-training --teaching targeted --teaching-oracle exact-score "
                 "--teaching-margin 0.02 --teaching-coefficient 1.0 --withdrawal-fraction 0 --teaching-candidates 128 "
                 "--teaching-batch-size 64 --teaching-block-size 256 --teaching-updates 4 --teaching-roles both "
                 "--trap-frac 0.25 --trap-epsilon 0.1").split()
    muzero = "--reward competitive --potential exact --symmetric-training".split()    # its teaching candidate failed the rule
    expected = {"ppo": model_free, "a2c": model_free, "alphazero": alphazero, "muzero": muzero}
    assert set(matrix.EXACT_GUIDED) == set(EXACT_GUIDED_ALGORITHMS)
    for algorithm in EXACT_GUIDED_ALGORITHMS:
        chain = matrix.Chain("exact-guided", algorithm, 100)
        argv = chain.argv()
        assert chain.run_dir == f"runs/exact-guided/{algorithm}/seed100" and chain.name == f"bagh-exact-guided-{algorithm}-s100"
        assert matrix.EXACT_GUIDED[algorithm] == expected[algorithm]
        assert _contains(argv, matrix.EXACT_GUIDED[algorithm])
        assert argv.count("--reward") == 1
        assert _contains(argv, ["--exact-values", EXACT_VALUES_FROM_THE_REPOSITORY_ROOT])
        assert _contains(argv, ["--out", chain.run_dir]) and _contains(argv, ["--seed", "100"])
        assert not any(a.startswith("--anchor") for a in argv)
    for algorithm in ("ppo", "a2c", "muzero"):
        assert not any(a.startswith("--trap") for a in matrix.Chain("exact-guided", algorithm, 100).argv())
    for algorithm in ("ppo", "a2c", "alphazero", "muzero"):
        flags = matrix.EXACT_GUIDED[algorithm]
        assert "--hidden" not in flags and ("--teaching-symmetric" in flags) == (algorithm in ("ppo", "a2c"))
        assert ("--teaching" in flags) == (algorithm != "muzero") and ("--teaching-oracle" in flags) == (algorithm != "muzero")
    assert matrix.EXACT_GUIDED["ppo"] == matrix.EXACT_GUIDED["a2c"] and matrix.EXACT_GUIDED["ppo"][-1] == "greedy"
    assert [a for a in matrix.Chain("exact-guided", "alphazero", 100).argv() if a.startswith("--trap")] == ["--trap-frac", "--trap-epsilon"]


def test_exact_guided_chains_keep_the_competitive_budgets():
    for algorithm in EXACT_GUIDED_ALGORITHMS:
        competitive = matrix.Chain("competitive", algorithm, 103)
        exact = matrix.Chain("exact-guided", algorithm, 103)
        budget = ["--steps-per-role", str(matrix.STEPS_PER_ROLE[exact.family]),
                  *(["--phase-steps", "50000"] if exact.family == "model_free" else ["--checkpoint-steps", "15000"])]
        assert _contains(exact.argv(), budget) and _contains(competitive.argv(), budget)
        if exact.family == "search":
            assert _contains(exact.argv(), ["--lr", f"{matrix.SEARCH_LR[algorithm]:g}"])


def test_every_exact_guided_flag_is_accepted_by_the_cli_it_goes_to(tmp_path):
    from training import cotrain, selfplay

    for algorithm in EXACT_GUIDED_ALGORITHMS:
        argv = matrix.Chain("exact-guided", algorithm, 101).argv()
        assert argv[:2] == ["-m", f"training.{'selfplay' if algorithm in matrix.SEARCH else 'cotrain'}"]
        module = selfplay if algorithm in matrix.SEARCH else cotrain
        args = module.parse_args(argv[2:])
        assert args.algorithm == algorithm and args.seed == 101
        assert args.reward == "competitive" and args.potential == "exact"
        if algorithm != "muzero":
            assert args.teaching == "targeted" and args.teaching_oracle == "exact-score" and args.teaching_roles == "both"
            assert args.teaching_updates == 4
        assert args.exact_values == EXACT_VALUES_FROM_THE_REPOSITORY_ROOT
        if module is cotrain:
            assert args.teaching_symmetric and args.exact_opponent_weight == 0.25 and args.exact_opponent_epsilon == 0.1
            assert args.exact_opponent_mode == "greedy"
            assert args.teaching_candidates == 256 and args.teaching_batch_size == 128
        elif algorithm == "muzero":
            assert args.symmetric_training and args.teaching == "ordinary" and not args.teaching_symmetric
            assert args.trap_frac == 0.0 and selfplay.make_teacher(args, selfplay.teaching_config(args), 0) is None
        else:
            assert args.symmetric_training and args.teaching_candidates == 128 and args.teaching_batch_size == 64
            assert args.teaching_block_size == 256 and not args.teaching_symmetric
            assert (args.trap_frac, args.trap_epsilon) == ((0.25, 0.1) if algorithm == "alphazero" else (0.0, 0.1))


def test_the_competitive_arm_argv_is_unchanged():
    for algorithm, argv in COMPETITIVE_ARGV.items():
        assert matrix.Chain("competitive", algorithm, 100).argv() == argv
