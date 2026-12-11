# Training, evaluation and rating code

Python (PyTorch, CPU) code that trains PPO, A2C, AlphaZero and MuZero on Bagh-Chal in two arms (without and with the exact solver of the game), rates every final goat and tiger on a calibrated ladder, gives the published networks their extra lessons and exports them to the browser game. The React game in `src/` is documented in the [root README](../README.md); how to regenerate every result is in [`docs/reproducing.md`](../docs/reproducing.md); what the two arms train with and what they reached is in [`docs/competitive-training.md`](../docs/competitive-training.md). This file describes the code under `training/`, `native/` and `ops/`.

## Setup

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r training/requirements.txt
.venv/bin/python -m pytest training/tests -q     # the C++ core builds itself on first use (needs g++)
```

Run everything with one BLAS thread per process (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`); the campaign runs many single-thread processes rather than a few multi-thread ones (the networks are small and the game engine dominates).

## Layout

| Path | Contents |
|---|---|
| `training/baghchal/` | game core: `rules.py` mirrors `src/game/rules.ts`, `encoding.py` mirrors `src/game/encoding.ts`, `environment.py` (Gymnasium environment), `opponents.py`, `reward.py` (the board score and the rewards built on it), `safe_mask.py` (goat action masks), `symmetry.py` (the 8 board symmetries) |
| `training/algorithms/` | `ppo.py`, `a2c.py` (masked model-free learners), `alphazero.py`, `muzero.py`, `search.py` (two-player MCTS), `selfplay_base.py`, `common.py` (networks, masking, checkpoint I/O) |
| `training/cotrain.py`, `loops.py`, `pools.py` | driver of the PPO and A2C chains: alternating role phases against a pool of opponents |
| `training/selfplay.py` | driver of the AlphaZero and MuZero chains |
| `training/exact_score.py`, `exact_values.py`, `placement.py` | the exact score of the arm with the solver: the movement table, exact placement search from 14 goats placed, and the fitted values before that |
| `training/safety_teaching.py`, `extension_teaching.py`, `exact_players.py` | the teacher (taught set of moves from the exact score) for PPO/A2C and for the search learners, and the exact-score training opponents |
| `training/evaluation/` | game runner, anchors, Elo fit, ladder calibration, arena, exact (tablebase) metrics |
| `training/analysis/` | ratings of every chain on the ladder, seed-level statistics, compute cost |
| `training/goat_safety_finetune.py`, `tiger_finetune.py` and the `*_eval.py` beside them | the extra lessons of the published networks and their acceptance evaluations |
| `training/move_quality.py` | the class-drop rate on the tracked position sets (`results/move-quality/`), one condition of the lessons' rules |
| `training/export.py`, `guide_data.py`, `published_head_to_head.py` | ONNX export and the browser opponent registry, the Documentation page's numbers, and the published goats against the published tigers |
| `training/tablebase.py`, `native/tablebase.cpp` | exact solver of the movement phase and its Python reader |
| `native/baghchal.cpp`, `training/native.py` | C++ rule engine and alpha-beta search (the anchors), differential-tested against the Python engine |
| `ops/` | the chains of both arms (`matrix.py`), the campaign runner, the settings comparison, the result collector and the timed tablebase build |

## Protocol

*Chains.* A chain is `(arm, algorithm, seed)` with seeds 100–107; it trains a goat and a tiger of one algorithm that only ever face each other or the arm's fixed opponents (no cross-algorithm contamination). The rating anchors are never training opponents.

| | model-free (PPO, A2C) | search (AlphaZero, MuZero) |
|---|---|---|
| driver | `training.cotrain` | `training.selfplay` |
| training data | alternating 50k-step phases per role; the learner's opponent is drawn once per episode from {the other learner's latest policy 0.5, an earlier snapshot 0.3, uniform random 0.2} | self-play with MCTS on both sides (one shared network), Dirichlet noise, temperature schedule, 20% of games one side plays uniformly at random |
| budget per role | 2,000,000 agent steps | 300,000 searched decisions (40 simulations each) for the role that is behind; the network is shared, so the other role has made more |
| learning rate | 1e-3 (`cotrain.DEFAULT_LR`) | 3e-4 (`ops/matrix.py`, `SEARCH_LR`) |
| checkpoints | every phase (50k), all kept | every 15k decisions, all kept |
| reported model | final checkpoint (no in-training selection) | final checkpoint |

*Arms* (`ops/matrix.py`). Without the solver (`competitive`): the game's result plus the board score of `baghchal/reward.py` as reward potential for PPO and A2C, and added to the learned value in the search of AlphaZero and MuZero. With the solver (`exact-guided`): the exact score replaces the board score; PPO, A2C and AlphaZero are also taught by it, PPO and A2C meet the exact-score player in 25% of their episodes, and AlphaZero plays 25% of its self-play games against the trap-setting exact-score player; MuZero has the exact score only. The networks never consult the solver when they play. *Masks.* Every network trains and plays under the plain legal mask. *Game.* 600-ply cap; truncation in a live position is a time limit (learners bootstrap); threefold repetition is a draw.

## Commands

```bash
# one chain: python -c "from ops.matrix import Chain; print(Chain('competitive', 'ppo', 100).argv())" prints its command line
.venv/bin/python -m training.cotrain --algorithm ppo --seed 100 --steps-per-role 2000000 --phase-steps 50000 --out runs/competitive/ppo/seed100 --reward competitive

# an arm: train, evaluate and export every chain under pm2 (one process, 16 single-thread workers)
pm2 start .venv/bin/python --name bagh-competitive --interpreter none --no-autorestart -- -m ops.competitive_campaign --workers 16

# calibrate the anchor ladder
.venv/bin/python -m training.evaluation.calibrate --games 200 --workers 8 --out runs/anchors.jsonl
.venv/bin/python -m training.evaluation.calibrate --fit runs/anchors.jsonl

# the exact movement-phase table (~10 min, ~5 GB RAM), built and verified independently
g++ -O3 -march=native -std=c++17 -fopenmp -DTB_MAIN -o native/tb_build native/tablebase.cpp
native/tb_build runs/tablebase/movement.tb --threads 8 --verify
```

The complete sequence, including the arm with the solver and the extra lessons, is in [`docs/reproducing.md`](../docs/reproducing.md).

## Evaluation harness

* **Game runner** (`evaluation/play.py`): the first 4 plies are random and depend only on the game seed (the arena derives the seeds from the role and the opponent, so every network meets the same openings against a given anchor and comparisons between networks are paired), threefold repetition is a draw, 600-ply cap, optional move traces. Games are never repeated, so N games are N different games.
* **Anchors** (`evaluation/anchors.py`): `random` and fixed-depth alpha-beta `ab1..ab6` (C++, `native/baghchal.cpp`, differential-tested against the Python engine on 240k positions). The round-robin calibration fits **role-aware Elo** (`evaluation/elo.py`): anchors are role-independent, the fit estimates the goat-side offset, `random` = 0. Networks are rated against the fixed ladder (`analysis/ratings.py`) with bootstrap intervals and a `saturated` flag when a network takes at least 97% of the points from the strongest anchor it meets.
* **Arena** (`evaluation/arena.py`): every final network × role against `random` and `ab1..ab6`, 200 greedy games each, with identical openings for every network.
* **Exact analysis** (`native/tablebase.cpp`, `tablebase.py`, `evaluation/exact.py`): every movement-phase position in which the tigers are not trapped (all goats placed, at most 4 captured; 704,092,428 of the table's 705,743,500 positions) is solved to win/draw/loss with distance to the end. The values assume no move limit and no repetition rule; at phase-2 entry they also hold under the evaluation rules (the longest forced win, 137 plies, ends long before the cap). `evaluation/exact.py` also gives the perfect movement-phase player.

## Encodings (the cross-language contract)

Both languages implement the same schemas, and the shared JSON fixtures in `fixtures/` (generated from TypeScript by `npm run fixtures` and `.venv/bin/python scripts/generate_alphabeta_fixtures.py`) are consumed by **both** test suites to prove parity:

- **`baghchal-observation`** — 54 floats, written in fixed grid order:
  - `[0..24]` tiger occupancy (1.0 if a tiger is on cell `row*5+col`),
  - `[25..49]` goat occupancy,
  - `[50]` side to move (0 = goats, 1 = tigers),
  - `[51]` phase (0 = placement, 1 = movement),
  - `[52]` `goatsPlacedTotal / 20`,
  - `[53]` `goatsCaptured / 5`.
- **`baghchal-action`** — 650 discrete actions:
  - `0..24` — placement: id = destination cell index,
  - `25 + origin*25 + destination` — move or capture between two cells.
  - `decodeAction` maps an id back to geometry (1-step = move, 2-step aligned = capture with midpoint). Parity legality (which diagonals exist) is enforced by the engine, not the decoder: a decoded-but-illegal action is rejected by `isLegalMove` / `apply_move`.

The fixtures cover the hard cases: final placement, valid and invalid diagonals, captures, a trapped tiger, all tigers trapped, the fifth capture, occupied destinations, board edges, and a decoded-but-illegal diagonal jump. The alpha-beta fixtures pin the browser's TypeScript search to the native search that defines the anchors.

## Action masks

`baghchal/safe_mask.py`: `legal` (default) and `tactical` (exact one-ply safety: no move after which a tiger has a capture). Every network of both arms trains and plays under the legal mask; the tactical check is used by the goats' extra lessons and their evaluations. The browser plays every network under the legal mask.

## Export to the browser game

```bash
make models     # the arm with the solver, after the extra lessons; make competitive-models exports the arm without it
```

For each algorithm the *representative chain* of the arm is exported: the seed whose mean of the final goat and tiger rating is closest to the median of the eight seeds (`export.representative_seed`). Writing `public/models/` again from the same checkpoints yields the same bytes. The command writes

* `public/models/<algorithm>/{goat,tiger}.onnx` — the final policy of each role (input `observation` `[batch, 54]`, output `logits` `[batch, 650]`; PyTorch and ONNX Runtime outputs are compared and the largest difference is stored),
* `public/models/registry.json` — descriptors and ratings for all exported opponents. The browser offers the entries enabled in `public/opponents.json`.

A registry entry is either a network (`strategy: "policy"`) or an alpha-beta search (`strategy: "alphabeta"`):

```jsonc
{
  "algorithmId": "ppo", "displayName": "PPO", "family": "reinforcement-learning", "strategy": "policy",
  "summary": "…",
  "ratings": { "goat": {"elo": 960, "lo": 937, "hi": 984}, "tiger": {…} },   // the published network's own rating
  "metadata": {
    "artifacts": {"goat": "ppo/goat.onnx", "tiger": "ppo/tiger.onnx"}, "checksums": {"goat": "<sha256>", "tiger": "<sha256>"},
    "observationSchema": "baghchal-observation", "actionSchema": "baghchal-action",
    "training": {"seed": 104, "stepsPerRole": 2000000, "unit": "agent steps", "hyperparameters": {…}},
    "checkpointRatings": {"goat": {…}, "tiger": {…}}, "notes": "how the network was trained",
    "selection": "Representative chain: seed 104, the median of 8 seeds …", "createdAt": "…", "framework": "pytorch …"
  }
}
// alpha-beta entries carry "family": "search", "depth": 1..6 and the anchor's own rating in both roles, no metadata
```

All ratings are Elo on the scale of the calibrated ladder (uniform random play = 0) and are computed by the export from the arm's evaluation rows, `results/exact-guided/*.json` (the lessons) and `results/anchors.jsonl.fit.json`; nothing in the registry is typed by hand. The browser validates the registry structurally (`src/computer/registry.ts`), verifies the SHA-256 of every model before it creates a session, plays the masked argmax of the network under the legal mask, and re-validates every move with the rule engine.
