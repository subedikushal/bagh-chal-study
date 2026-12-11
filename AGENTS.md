# Repository Agent Instructions

## 1. Project Overview

Bagh-Chal: a browser-based implementation of the traditional Nepali tiger-and-goat game, and the code, results and report of a study that trains PPO, A2C, AlphaZero and MuZero on it twice, without and with an exact solver of the game. Three parts share one contract:

- **Frontend** (`src/`): React 19, TypeScript, Vite, plain CSS and Vitest. Local two-player games and a configurable computer lineup. The default lineup is PPO, A2C, AlphaZero and MuZero. The registry includes alpha-beta search at depths 1–6 and publishes the four learned opponents of the arm trained with the solver after their extra lessons. The picker shows each opponent's measured Elo for its side.
- **Research** (`training/`, `native/`, `ops/`): PyTorch (CPU) implementations of the four algorithms with legal-action masking, a Gymnasium environment that mirrors the TypeScript rules, a C++ alpha-beta and exact movement-phase solver, the exact score built on it, and a calibrated role-aware Elo evaluation.
- **Report** (`report/`): the LaTeX report, its TikZ diagrams and `report/scripts/report_figures.py`, which computes every data figure and every number of the text from tracked files.

Training has two arms with the same algorithms, seeds (100–107) and budgets. The competitive arm trains without the solved game. The exact-guided arm uses the solved game as its reward or search value and, where each algorithm's settings say so, as its teacher and as a training opponent: PPO and A2C meet the exact-score player in 25% of their episodes, AlphaZero plays 25% of its self-play games against the trap-setting exact-score player and trains only on its own searched moves, and MuZero meets neither of those exact-score players. The exact score teaches PPO, A2C and AlphaZero; MuZero has the exact potential and symmetric training only and is not taught. The browser publishes the exact-guided arm's networks; they never consult the solver when playing, and the registry notes, `docs/competitive-training.md` and the Documentation page say how they were trained.

## 2. Repository Structure

- `src/game/`: pure rule engine, no React. `board.ts` (5×5 graph; diagonal adjacency only when `(row + col) % 2 === 0`), `rules.ts` (legal moves, `applyMove`, win/draw detection: traps, goat stall, threefold repetition), `encoding.ts` (canonical observation/action), `serialization.ts` (the shapes behind `fixtures/`), `reducer.ts` (`APPLY_MOVE` / `UNDO` / `RESTART`, threefold-repetition draw).
- `src/computer/`: framework-independent players. `registry.ts` validates exported descriptors and `playableOpponents.ts` applies the publisher's allowlist from `public/opponents.json`. `strength.ts` provides role-specific ratings and the default opponent. `playerFactory.ts` constructs players from the ONNX and alpha-beta implementations.
- `src/components/`: `Game.tsx` coordinates setup and play. Board rendering, pre-game controls and dialogs live in `board/`, `setup/` and `dialogs/`. `StatusPanel.tsx` displays the turn and game controls. `src/hooks/useComputerTurn.ts` handles asynchronous computer turns.
- `src/guide/`: the Documentation page (`guide/index.html`, served at `/guide/`), with a contents sidebar. Every number it shows comes from `guide-data.json`, which `training/guide_data.py` computes from the training code and the published networks.
- `training/`: Python package. `baghchal/` (game core: `rules.py` mirrors `rules.ts`, `encoding.py` mirrors `encoding.ts`, `environment.py`, `opponents.py`, `reward.py`, `safe_mask.py`), `algorithms/` (PPO, A2C, AlphaZero, MuZero, `search.py`), `cotrain.py` + `loops.py` + `pools.py` (PPO and A2C chains), `selfplay.py` (AlphaZero and MuZero chains), `exact_score.py` + `exact_values.py` + `placement.py` (the exact score and its tracked value fit in `results/exact-values/`), `safety_teaching.py` + `extension_teaching.py` + `exact_players.py` (teacher and exact-score opponents), `evaluation/` (game runner, anchors, Elo, calibration, arena, exact metrics), `analysis/` (ratings, statistics, compute cost), the extra lessons (`goat_safety_finetune.py`, `tiger_finetune.py` and their `*_eval.py`, `move_quality.py`), `export.py` (ONNX + registry), `guide_data.py`, `tablebase.py`, `native.py`, `tests/`.
- `native/`: `baghchal.cpp` (C++ engine and alpha-beta, builds on first use), `tablebase.cpp` (exact movement-phase solver, `tb_build`), `placement.cpp` (exact placement search).
- `ops/`: `matrix.py` (the 64 chains of both arms and the exact-guided arm's options), `competitive_campaign.py` (train, evaluate and export an arm), `candidate_intervals.py` (the settings comparison), `collect_results.py`, `tablebase_build.py`.
- `report/`: `report.tex`, `refs.bib`, `diagrams/` (TikZ sources and PDFs), `figs/` (data figures with their CSVs), `generated/` (numbers and tables), `scripts/report_figures.py`.
- `public/models/`: generated registry and evaluated browser policies of the exact-guided arm.
- `fixtures/`: cross-language JSON fixtures consumed by **both** test suites (`scripts/generate-fixtures.ts`, `scripts/generate_alphabeta_fixtures.py`).
- `results/`: tracked raw evaluation rows, ratings, manifests and lesson results (see `results/README.md`); `runs/` (gitignored, about 4.8 GB): checkpoints and event logs.
- `docs/`: `competitive-training.md` (both arms, results, lessons), `reproducing.md`, `lesson-rules.md`.

## 3. Environment and Dependencies

- Node.js (npm, `package-lock.json`); Python 3.12 in `.venv/` (torch 2.13.0+cpu, gymnasium 1.3.0, onnx 1.22.0, onnxruntime 1.28.0); g++ for the native core; a TeX installation with `latexmk` for the report. Training is CPU-bound.
- Setup: `make setup` (or `npm ci` and `python3.12 -m venv .venv && .venv/bin/pip install -r training/requirements.txt`).

## 4. Canonical Commands

All commands run from the repository root; `make help` lists the shortcuts.

- Dev server / preview / build: `npm run dev` (5173), `npm run preview` (4173), `npm run build` (`tsc -b` + Vite).
- Tests: `make test` (both), `npm test -- <path>` (focused TS), `.venv/bin/python -m pytest training/tests/<file> -q` (focused Python). Lint: `npm run lint` (oxlint), `make lint-py` (ruff). There is no formatter configured.
- Fixtures: `make fixtures` after any change to `src/game/encoding.ts`, `src/game/rules.ts` or the native search.
- Report: `make report` regenerates the report's figures and numbers from `results/` and builds `report/report.pdf`; `make diagrams` rebuilds the TikZ diagrams; `make verify` recomputes the settings comparison and every number of the report and diffs them against the tracked files.
- Training cost and strength of both arms: `make compute-cost` writes `results/compute/cost.json` (needs `runs/`).
- Export the browser opponents with `make models` after the exact-guided chains, their final evaluations and the extra lessons finish (`make competitive-models` exports the solver-free arm instead). Either then runs `make guide-data`, which recomputes the Documentation page's numbers; run that alone after changing the reward, the search or `results/exact-values/`. `make exact-values` refits the exact score's placement values from the tracked positions in `results/exact-values/`.
- The published goats had two short extra lessons (`training/goat_safety_finetune.py`, measured by `training/goat_safety_eval.py` and `training/goat_lesson2_eval.py`) and the published tigers one (`training/tiger_finetune.py`, measured by `training/tiger_lesson_eval.py`, whose `publish` builds `runs/exact-guided-published/`). Their acceptance rules are in `docs/lesson-rules.md`; `docs/reproducing.md` has the commands.
- Train one arm: `.venv/bin/python -m ops.competitive_campaign --arm {competitive,exact-guided} --workers 16` (under pm2, see `docs/reproducing.md`, level 5). One chain: `python -c "from ops.matrix import Chain; print(Chain('competitive', 'ppo', 100).argv())"` prints its command line.

## 5. Architecture and Execution Flow

- **Cross-language contract.** The observation (54 floats) and action (650 ids) schemas (`baghchal-observation`, `baghchal-action`) are implemented identically in TypeScript and Python and pinned by `fixtures/`. `rules.py` is a faithful mirror of `rules.ts`; the native search is pinned to the TypeScript search by `fixtures/alphabeta.json`.
- **Training.** Both roles co-train by self-play and only against their own algorithm's agents and the arm's fixed opponents. PPO and A2C chains alternate 50k-step phases per role; the learner's opponent is drawn once per episode from {the other learner's latest policy 0.5, an earlier snapshot 0.3, uniform random 0.2} (in the exact-guided arm the exact-score player takes 25% of episodes). AlphaZero and MuZero play both sides with MCTS through one shared network; in 20% of their games one side, chosen at random, plays uniformly random moves and only the searched side is trained on. The competitive arm uses the board score (`training/baghchal/reward.py`) as reward potential and search value; the exact-guided arm uses the exact score (`training/exact_score.py`) instead, as the teaching oracle for PPO, A2C and AlphaZero, and as an opponent as described above. The rating anchors are never training opponents. Every checkpoint is kept; the final checkpoint is the reported model (no in-training selection). Evaluation is post hoc against the anchor ladder.
- **Results.** From `results/exact-guided/role-comparison.json` (eight-seed mean Elo, goat / tiger, `mean`; change from the competitive arm's `competitive_mean`): PPO 739 / 634 (+569 / +355), A2C 807 / 674 (+737 / +387), AlphaZero 868 / 658 (+281 / +84), MuZero 778 / 566 (+632 / +113). The published seeds are PPO 104, A2C 104, AlphaZero 102 and MuZero 101 (`public/models/registry.json`, whose ratings are each published network's own, after its lessons). The 32 exact-guided chains took 221 CPU hours and the 32 competitive chains 244 (`results/compute/cost.json`). `docs/competitive-training.md` has the tables.
- **Evaluation to the report.** `runs/` → (`calibrate`, `arena`, `export` for the ratings) → `ops.collect_results` → `results/` → `report/scripts/report_figures.py` (with `src/guide/guide-data.json`) → `report/generated/`, `report/figs/` → `report/report.pdf`.
- **Publish.** `training/export.py` picks the representative chain per algorithm (the seed closest to the median of the arm's mean final goat/tiger ratings), writes the ONNX policies (input `observation` `[batch, 54]`, output `logits` `[batch, 650]`), checks PyTorch/ONNX parity, computes checksums, and writes `public/models/registry.json` with the ratings from the evaluation rows and the alpha-beta references. Nothing in the registry is typed by hand.
- **Browser.** The app offers validated registry entries enabled in `public/opponents.json`. Networks encode the state, verify the model checksum and play the masked argmax of validated logits. Alpha-beta searches to a fixed depth in the page. The TypeScript engine revalidates every action.
- **Game state.** Immutable states plus snapshot history; in computer mode an undo pops two states.

## 6. Implementation Conventions

- **Legal-action masking everywhere.** Learners mask illegal actions; the browser masks logits before the argmax; the engine re-validates the result. Every network of both arms trains and plays under the plain legal mask; the `tactical` goat mask is used only by the goats' extra lessons and their evaluations.
- **Registry-driven opponents.** New opponent types plug in through `registerPlayerFactory`; the selector never changes.
- **Ratings are per role.** The UI orders and preselects opponents by their measured rating for the computer's side.
- **Safe async computer turns.** `useComputerTurn` aborts superseded turns and discards late results before dispatching moves.
- **Evaluation is paired and never repeats a game.** `evaluation/play.py` seeds a random 4-ply opening from the game seed only, declares threefold repetition a draw, caps games at 600 plies. Win rate against `random` is not comparable across roles; report calibrated Elo.
- **No in-training model selection.** Every checkpoint is kept; the final one is reported.
- **Report numbers are generated.** Every number in `report/report.tex` is a `\V{key}` macro written by `report/scripts/report_figures.py`; never type a number into the text.
- **Long jobs under pm2** with `autorestart: false`. pm2 may be shared with other projects: only touch apps whose names start with `bagh-`.

## 7. Testing and Validation

- TypeScript: Vitest (`src/**/*.test.{ts,tsx}`), including `src/computer/onnx/realModel.integration.test.ts` (loads every exported network, checks registry checksums and legal play; skips itself if the models are absent).
- Python: pytest under `training/tests/` (`test_fixtures.py` enforces cross-language parity; `test_native.py` is the differential test of the C++ engine; `test_regressions.py` pins earlier defects; `test_matrix.py` and `test_exact_campaign.py` pin the arms' command lines; `test_competitive_unchanged.py` pins short seeded chains on the recording machine and is skipped elsewhere).
- Full validation: `make test lint lint-py build`, and `make verify` when anything under `report/`, `results/` or `src/guide/guide-data.json` changed. Report exactly which commands were run and their outcomes.

## 8. Reproducibility

- **Seeds.** Every chain is `(arm, algorithm, seed)` with seeds 100–107; all randomness derives from `--seed`. The same seed gives identical event streams on the same machine with one BLAS thread (`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`). Cross-machine bit-reproducibility is not claimed.
- **Provenance.** Every run has `manifest.json` (configuration, hyperparameters, environment incl. git commit), append-only `events.jsonl` and `done.json`; a run directory without `done.json` did not finish. The manifests' git commits refer to the development repository; `results/<arm>/source-sha256.json` identifies the trained source.
- **Evaluation determinism.** Games are seeded and openings depend only on the game seed, so results are exactly repeatable.
- **Generated values.** `make verify` regenerates the report's numbers and the settings comparison from `results/` and diffs them against the tracked files.

## 9. Data, Results, and Generated Artifacts

- Do not hand-edit: `fixtures/`, `public/models/` (registry and models), `report/generated/`, `report/figs/`, `results/exact-guided/candidates.json`, `src/guide/guide-data.json`. Regenerate them with the commands above.
- `results/` holds the raw rows: append or replace them only by running the evaluations and `ops.collect_results`.
- Gitignored and regenerable: `runs/`, `native/*.so`, `native/tb_build`, `dist/`, `node_modules/`, `.venv/`, `.tmp/`, the report's LaTeX build files.

## 10. Constraints and Do-Not Rules

- Keep `training/baghchal/rules.py` and `src/game/rules.ts` in lockstep: a change to one needs the same change in the other plus regenerated fixtures.
- Do not describe an opponent as stronger than its measured rating; the registry is generated, not written.
- Do not add training logic to the React app.
- Do not rely on the torch GPU build.
- Do not label the current state with a version or a "new/old pipeline" name in code, data or docs: the repository describes one state.

## 11. Definition of Done

- The requested behaviour is implemented, and the relevant focused tests and the full suites pass (`make test`).
- `npm run lint`, `make lint-py` and `npm run build` pass.
- If the rules or encodings changed, both languages were updated, fixtures regenerated, both suites pass.
- If models or ratings changed, `make models` was run and `make verify` passes.
- Experiment-related changes remain rerunnable from explicit inputs, configuration, seeds and preserved raw results.
- No unrelated modifications.
