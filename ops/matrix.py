"""The experiment matrix: which chains exist, where they write, how to launch them.

Arms
  competitive   PPO, A2C, AlphaZero and MuZero x 8 seeds (100-107), trained without the solver: the competitive reward (the game's
                result plus the board score) for PPO and A2C, and the board score added to the search value for AlphaZero and MuZero
  exact-guided  the same algorithms, seeds and budgets, trained with the solver: the rewards, the teaching labels and the training
                opponents of each algorithm are the ones its ``EXACT_GUIDED`` argv names (PPO and A2C meet the exact-score player in 25%
                of their episodes, AlphaZero plays 25% of its self-play games against its trap player, MuZero meets neither of those
                exact-score players; both search learners play one side uniformly at random in 20% of their games); the networks never
                consult the solver when playing

Both arms are run, evaluated and exported by ``ops.competitive_campaign --arm <arm>``. Every chain is one process (single BLAS
thread). Run directories are ``runs/<arm>/<algorithm>/seed<seed>/`` and contain manifest.json, events.jsonl, checkpoints/ (all
kept) and done.json.
"""

from __future__ import annotations

from dataclasses import dataclass

MODEL_FREE = ("ppo", "a2c")
SEARCH = ("alphazero", "muzero")
COMPETITIVE = ("ppo", "a2c", *SEARCH)
SEEDS = tuple(range(100, 108))

STEPS_PER_ROLE = {"model_free": 2_000_000, "search": 300_000}
PHASE_STEPS = 50_000
SEARCH_CHECKPOINT_STEPS = 15_000
RUN_ROOT = "runs"
# The learning rates are fixed settings of both arms: these for the search learners, cotrain.DEFAULT_LR for the model-free ones.
SEARCH_LR = {"alphazero": 3e-4, "muzero": 3e-4}

# Where the jobs of the exact-guided arm read the values of the exact score. The jobs run in the repository root and the campaign
# copies results/exact-values into its source snapshot before the first job starts, so every chain reads the same copy.
EXACT_VALUES = f"{RUN_ROOT}/exact-guided/source/results/exact-values"
# The extra argv of the exact-guided arm, per algorithm. The lists were settled from the paired candidate results (seeds 100-103,
# results/exact-guided/candidates.json, the rule in docs/competitive-training.md): PPO and A2C are taught, meet the exact-score player
# in 25% of their episodes and keep 128-wide networks; AlphaZero is taught and plays the trap player in 25% of its self-play games;
# MuZero is not taught (its goat's interval lay entirely below zero) and has only the exact potential and symmetric training.
_EXACT_TEACHING = ("--teaching targeted --teaching-oracle exact-score --teaching-margin 0.02 --teaching-coefficient 1.0 "
                   "--withdrawal-fraction 0").split()
_EXACT_POTENTIAL = ["--reward", "competitive", "--potential", "exact"]
_PPO_A2C = [
    *_EXACT_POTENTIAL, *_EXACT_TEACHING,
    *"--teaching-candidates 256 --teaching-batch-size 128 --teaching-updates 4 --teaching-symmetric --teaching-roles both".split(),
    *"--exact-opponent-weight 0.25 --exact-opponent-epsilon 0.1 --exact-opponent-mode greedy".split(),
]
_ALPHAZERO = [
    *_EXACT_POTENTIAL, "--symmetric-training", *_EXACT_TEACHING,
    *"--teaching-candidates 128 --teaching-batch-size 64 --teaching-block-size 256 --teaching-updates 4 --teaching-roles both".split(),
    *"--trap-frac 0.25 --trap-epsilon 0.1".split(),
]
_MUZERO = [*_EXACT_POTENTIAL, "--symmetric-training"]
EXACT_GUIDED: dict[str, list[str]] = {
    "ppo": list(_PPO_A2C), "a2c": list(_PPO_A2C), "alphazero": list(_ALPHAZERO), "muzero": list(_MUZERO),
}
ARMS = ("competitive", "exact-guided")


@dataclass(frozen=True)
class Chain:
    arm: str
    algorithm: str
    seed: int

    @property
    def family(self) -> str:
        return "search" if self.algorithm in SEARCH else "model_free"

    @property
    def name(self) -> str:
        return f"bagh-{self.arm}-{self.algorithm}-s{self.seed}"

    @property
    def run_dir(self) -> str:
        return f"{RUN_ROOT}/{self.arm}/{self.algorithm}/seed{self.seed}"

    def argv(self) -> list[str]:
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}; the arms are {', '.join(ARMS)}")
        if self.algorithm not in COMPETITIVE:
            raise ValueError(f"the {self.arm} arm has no {self.algorithm} chains")
        if self.arm == "exact-guided":
            extra = [*EXACT_GUIDED[self.algorithm], "--exact-values", EXACT_VALUES]
        else:
            extra = ["--reward", "competitive"]
        if self.family == "search":
            if self.arm == "competitive":
                return [
                    "-m", "training.selfplay", "--algorithm", self.algorithm, "--seed", str(self.seed),
                    "--steps-per-role", str(STEPS_PER_ROLE["search"]),
                    "--checkpoint-steps", str(SEARCH_CHECKPOINT_STEPS), "--out", self.run_dir,
                    *extra, "--lr", f"{SEARCH_LR[self.algorithm]:g}",
                ]
            return [
                "-m", "training.selfplay", "--algorithm", self.algorithm, "--seed", str(self.seed),
                "--steps-per-role", str(STEPS_PER_ROLE["search"]),
                "--checkpoint-steps", str(SEARCH_CHECKPOINT_STEPS), "--out", self.run_dir,
                "--lr", f"{SEARCH_LR[self.algorithm]:g}", *extra,
            ]
        return [
            "-m", "training.cotrain", "--algorithm", self.algorithm, "--seed", str(self.seed),
            "--steps-per-role", str(STEPS_PER_ROLE["model_free"]), "--phase-steps", str(PHASE_STEPS),
            "--out", self.run_dir, *extra,
        ]
