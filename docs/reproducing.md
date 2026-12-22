# Reproducing the results

Every rating, table and figure of the study is derived from files in this repository, at five levels of effort. Each level starts from the outputs of the one below it, so you can stop at the depth you need. `make help` lists the shortcuts used here.

| Level | You need | Time | What you get |
|---|---|---|---|
| 1. Check the code | Node, Python | minutes | both test suites pass (the rule engines agree across languages, the training loops run, the browser search matches the native one) |
| 2. Recompute the report's numbers and figures | `results/` (tracked, 13 MB) | about a minute | `report/generated/` and `report/figs/`, checked to match exactly; with LaTeX, `report/report.pdf` |
| 3. Rebuild the browser opponents | `runs/` checkpoints | minutes | `public/models/` byte for byte |
| 4. Re-run the evaluations | `runs/` checkpoints, many cores | hours | new `results/` rows (games are seeded, so they repeat exactly) |
| 5. Retrain both arms | about 465 CPU hours, plus the extra lessons | about a day per arm on 16 cores | new checkpoints and a fresh campaign |

The checkpoints and event logs (about 4.8 GB) are not part of the repository; levels 3 and 4 need them, or the training of level 5.

## Setup

```bash
npm ci                                                   # Node.js 22.22.2+, 24.15+ or 26+
python3.12 -m venv .venv && .venv/bin/pip install -r training/requirements.txt   # Python 3.12
```

The results were produced with Python 3.12.16, PyTorch 2.13.0 (CPU), gymnasium 1.3.0, numpy 2.5.2, ONNX 1.22.0, ONNX Runtime 1.28.0 and g++ 13.3 (15.2 for the placement search, `native/placement.cpp`) on one Linux machine (Intel Xeon w7-2595X, 26 cores, 125 GB RAM, no GPU). The C++ core (`native/baghchal.cpp`) builds itself on first use. Building the report also needs a TeX installation with `latexmk`, `pdflatex` and TikZ.

`training/requirements.txt` holds the current package versions, which are newer than these. To repeat the study with the versions it used, install `training/requirements-study.txt` instead; it lists the exact version of every Python package, for Linux on x86-64:

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r training/requirements-study.txt
```

## Level 1: check the code

```bash
make test          # .venv/bin/python -m pytest training/tests -q   and   npm test
make lint lint-py typecheck build
```

`fixtures/` is the contract between the languages: `npm run fixtures` regenerates the observation, action and transition fixtures from the TypeScript engine, and `.venv/bin/python scripts/generate_alphabeta_fixtures.py` regenerates the alpha-beta scores of the native search that the browser search must reproduce. Both suites read the same files. The C++ engine is differential-tested against the Python engine; the default test run uses a few thousand positions, and `BAGH_DIFF_POSITIONS=240000 .venv/bin/python -m pytest training/tests/test_native.py` repeats the larger run. `training/tests/test_competitive_unchanged.py` pins the checkpoints of short seeded chains of all four algorithms; it runs only on the machine and library versions that recorded them, so CI skips it.

## Level 2: the report's numbers and figures from `results/`

```bash
make verify        # recompute candidates.json and every number of the report, then diff against the tracked files
make diagrams      # the TikZ diagrams (report/diagrams/*.pdf)
make report        # the data figures and numbers, then report/report.pdf
```

`report/scripts/report_figures.py` reads only tracked files: `src/guide/guide-data.json`, `results/<arm>/<algorithm>/seed<N>/eval.jsonl`, `results/compute/cost.json`, `results/tablebase/build.json` and `results/exact-guided/candidates.json`. It writes every number the text uses as a `\V{key}` macro to `report/generated/numbers.tex`, the settings table to `report/generated/candidates.tex`, and each data figure as a PDF with a CSV of exactly the numbers drawn. `make verify` requires the macros, the tables and the CSVs to match the tracked files exactly; the PDFs are rebuilt but not compared, because their bytes depend on the matplotlib and font versions (on one machine a rebuild gives the same bytes). `python -m ops.candidate_intervals` recomputes `results/exact-guided/candidates.json` (the paired comparison of the settings tried, Table 2 of the report) from the candidate runs' rating tables in `results/exact-guided/candidates/`.

## Level 3: the browser opponents

`make models` exports the four networks of the arm trained with the solver (the goats after their two extra lessons, the tigers after their extra lesson; see below), and `make competitive-models` exports the arm trained without it. Both need that arm's finished `runs/<arm>/` and its final evaluation, and the exact-guided arm also needs `runs/competitive/ratings.json`.

```bash
make models
```

For each algorithm this exports the final goat and tiger policies of the representative chain (the seed whose mean of final goat and tiger rating is closest to the median of the eight seeds), checks that PyTorch and ONNX Runtime agree, and writes `public/models/registry.json` with the ratings computed from the arm's evaluation rows. It then runs `make guide-data`, which recomputes the Documentation page's numbers (`src/guide/guide-data.json`). The command is deterministic: rerunning it on the same checkpoints leaves `public/models/` unchanged.

## Level 4: re-run the evaluations

The order matters because each step reads the previous one's output. Games are seeded and openings depend only on the game seed, so a re-run reproduces the rows exactly.

```bash
# 1. the rating ladder: a round robin of random and alpha-beta depth 1-6, then the role-aware Elo fit
.venv/bin/python -m training.evaluation.calibrate --games 200 --workers 8 --out runs/anchors.jsonl
.venv/bin/python -m training.evaluation.calibrate --fit runs/anchors.jsonl

# 2. the exact movement-phase table and its distance statistics; optionally a fresh build, timed and compared (runs/tablebase/build.json)
g++ -O3 -march=native -std=c++17 -fopenmp -DTB_MAIN -o native/tb_build native/tablebase.cpp
native/tb_build runs/tablebase/movement.tb --threads 8 --verify
.venv/bin/python -m training.tablebase --stats runs/tablebase/movement.tb --out runs/tablebase/dtm.json
.venv/bin/python -m ops.tablebase_build --threads 32

# 3. the final games of every chain of both arms: 200 greedy games per role against random and ab1-ab6
for arm in competitive exact-guided; do for run in runs/$arm/*/seed*; do
  .venv/bin/python -m training.evaluation.arena --run-dir $run --final-only --modes greedy --games 200 --opening-namespace competitive
done; done

# 4. the ratings of both arms (export into a scratch directory, so public/models stays as it is)
.venv/bin/python -m training.export --arm competitive --out runs/scratch-models
.venv/bin/python -m training.export --arm exact-guided --out runs/scratch-models

# 5. copy the compact outputs into results/, recompute the compute cost and the report's numbers
make results compute-cost verify
```

The arena appends to each chain's `eval.jsonl` and skips the rows it already holds, so remove a chain's `eval.jsonl` to play its games again. The export writes `runs/<arm>/ratings.json` and, for the arm with the solver, `runs/exact-guided/role-comparison.json`: for each algorithm and role, the arm's mean rating (`mean`), the competitive arm's mean rating (`competitive_mean`) and their difference (`change`), a difference of two arm means rather than of paired seeds. `ops.collect_results` copies only the per-chain `manifest.json` (machine-specific fields removed), `done.json` and `eval.jsonl`, the arms' rating files, the ladder, and the layer counts, distance statistics and build record of the tablebase; it stops at a chain that did not finish. Checkpoints and event logs stay in `runs/`. On a 32-thread workstation the table and its verification take about 3.5 minutes and 7 GB of memory (`results/tablebase/build.json`).

## Level 5: retrain

`ops/matrix.py` defines the 64 chains of the study: PPO, A2C, AlphaZero and MuZero with seeds 100–107 in each of the two arms, and the extra command-line options of the arm with the solver. The learning rates are fixed settings of both arms, chosen during earlier development: 1e-3 for PPO and A2C (`training/cotrain.py`, `DEFAULT_LR`) and 3e-4 for AlphaZero and MuZero (`ops/matrix.py`, `SEARCH_LR`). PPO and A2C train for two million decisions per role in 50,000-step phases; AlphaZero and MuZero for at least 300,000 searched decisions per role, 40 simulations per search.

### The arm without the solver

```bash
pm2 start .venv/bin/python --name bagh-competitive --interpreter none --no-autorestart -- -m ops.competitive_campaign --workers 16
```

The campaign copies the source into `runs/competitive/source` with its hashes (`source-sha256.json`), trains every chain that has not finished, evaluates every final network as in level 4, writes the ratings and exports the arm. A single chain runs without the campaign, for example `.venv/bin/python -m training.cotrain --algorithm ppo --seed 100 --steps-per-role 2000000 --phase-steps 50000 --out runs/competitive/ppo/seed100 --reward competitive` or `.venv/bin/python -m training.selfplay --algorithm alphazero --seed 100 --steps-per-role 300000 --checkpoint-steps 15000 --out runs/competitive/alphazero/seed100 --reward competitive --lr 0.0003`; `python -c "from ops.matrix import Chain; print(Chain('competitive', 'muzero', 100).argv())"` prints the exact command line of any chain.

### The arm with the solver

The arm needs the movement tablebase (level 4, step 2) and the value fit of the exact score in `results/exact-values/`. The fit is tracked, so a fresh checkout does not need to refit it; the campaign copies it into `runs/exact-guided/source/results/exact-values` so every chain reads one copy.

```bash
pm2 start .venv/bin/python --name bagh-exact-guided --interpreter none --no-autorestart -- -m ops.competitive_campaign --arm exact-guided --workers 16
```

The campaign first checks that a job can score positions from its source snapshot, then trains, evaluates and exports the arm as above, and writes only under `runs/exact-guided/`. [Competitive training](competitive-training.md#the-exact-guided-arm) describes what each part of the arm does and gives its results.

`make exact-values` refits the 14 layer networks of the fit from the tracked positions `results/exact-values/positions.npz` (`python -m training.exact_values fit --positions results/exact-values/positions.npz --out results/exact-values --workers 8 --epochs 12`); the manifest records the SHA-256 of the positions and of every layer, and the same machine gives the same layer files. Those positions came from the experiment that preceded the arm, whose sampler also used the competitive arm's final networks as players, so the repository alone cannot regenerate them. The repository's own sampler regenerates positions without those networks, in one pass or in two, but a fit on them rates lower for the goats, because the positions that strong goats reach are rarer in them. Writing to `runs/` leaves the tracked fit untouched:

```bash
# one pass: random, alpha-beta and board-score players
.venv/bin/python -m training.exact_values sample --games 40000 --seed 0 --workers 8 --out runs/exact-values/positions1.npz
.venv/bin/python -m training.exact_values fit --positions runs/exact-values/positions1.npz --out runs/exact-values/pass1 --workers 8 --epochs 12
# second pass: the exact-score greedy player, built on the first fit, takes four of the nine player slots
.venv/bin/python -m training.exact_values sample --games 40000 --seed 0 --workers 8 --exact-players runs/exact-values/pass1 --out runs/exact-values/positions2.npz
.venv/bin/python -m training.exact_values fit --positions runs/exact-values/positions2.npz --out runs/exact-values/pass2 --workers 8 --epochs 12
```

### The extra lessons of the published networks

`make models` exports each goat and each tiger from `runs/exact-guided-published/`, with the ratings and the labels in `results/exact-guided/goat-lesson2.json` and `tiger-lesson1.json`, so the published set is reproduced by running goat lesson 1 (not leaving goats to be captured), goat lesson 2 (avoiding the tiger's double threats) and the tiger lesson in turn. Each lesson's acceptance rule was fixed before its results and is in [`docs/lesson-rules.md`](lesson-rules.md). The move-quality condition of each rule is measured by `training/move_quality.py` on the tracked position sets `results/move-quality/{goat,tiger}.json.gz`.

```bash
# 1. lesson 1: fine-tune each published seed (PPO and A2C 104, AlphaZero 102, MuZero 101) into runs/exact-guided-safety/<algorithm>/seed<N>/
for a in ppo:104 a2c:104 alphazero:102 muzero:101; do
  .venv/bin/python -m training.goat_safety_finetune --algorithm ${a%%:*} --seed ${a##*:} --out runs/exact-guided-safety --rounds 3 --games-per-round 4000 --epochs 30 --lr 1e-3 --workers 3 --rng-seed 0
done

# 2. lesson 1 acceptance evaluation, into runs/exact-guided-safety/_eval/
for phase in heldout competitive strong; do .venv/bin/python -m training.goat_safety_eval matches --phase $phase --workers 12; done
for a in ppo:104 a2c:104 alphazero:102 muzero:101; do
  .venv/bin/python -m training.goat_safety_eval hang --run exact-guided/${a%%:*}/seed${a##*:} exact-guided-safety/${a%%:*}/seed${a##*:} --games 100 --workers 12 --out runs/exact-guided-safety/_eval/hang100-${a%%:*}.json
done
.venv/bin/python -m training.goat_safety_eval quality
.venv/bin/python -m training.goat_safety_eval verdict --out runs/exact-guided-safety/_eval/verdict.json

# 3. lesson 1 MuZero earlier rounds, packaged and evaluated with the same games (runs/exact-guided-safety-r1 and -r2)
for r in 1 2; do
  .venv/bin/python -m training.goat_safety_eval package --algo muzero --round $r --out-root runs/exact-guided-safety-r$r
  for phase in heldout competitive strong; do .venv/bin/python -m training.goat_safety_eval matches --phase $phase --algos muzero --variants finetuned --finetuned-root runs/exact-guided-safety-r$r --out-dir runs/exact-guided-safety-r$r/_eval; done
  .venv/bin/python -m training.goat_safety_eval hang --run exact-guided/muzero/seed101 exact-guided-safety-r$r/muzero/seed101 --games 100 --workers 12 --finetuned-root runs/exact-guided-safety-r$r --out runs/exact-guided-safety-r$r/_eval/hang100-muzero.json
  .venv/bin/python -m training.goat_safety_eval quality --algos muzero --variants finetuned --finetuned-root runs/exact-guided-safety-r$r --out-dir runs/exact-guided-safety-r$r/_eval
  .venv/bin/python -m training.goat_safety_eval verdict --algos muzero --finetuned-root runs/exact-guided-safety-r$r --eval-dir runs/exact-guided-safety-r$r/_eval --base-dir runs/exact-guided-safety/_eval --out runs/exact-guided-safety-r$r/_eval/verdict.json
done

# 4. lesson 1 tracked results file and lesson-1 paired run directories (runs/exact-guided-lesson1/)
.venv/bin/python -m training.goat_safety_eval summary
.venv/bin/python -m training.goat_safety_eval publish --out-root runs/exact-guided-lesson1

# 5. lesson 2 (forks): fine-tune from the lesson-1 goats into runs/exact-guided-lesson2/, and evaluate
for a in ppo a2c alphazero muzero; do
  .venv/bin/python -m training.goat_safety_finetune --lesson forks --algorithm $a --runs runs/exact-guided-lesson1 --out runs/exact-guided-lesson2 --rounds 3 --games-per-round 4000 --epochs 30 --lr 1e-3 --workers 10 --rng-seed 0
done
for phase in exact heldout strong campaign; do .venv/bin/python -m training.goat_lesson2_eval matches --phase $phase --workers 12; done
.venv/bin/python -m training.goat_lesson2_eval hang --workers 12
.venv/bin/python -m training.goat_lesson2_eval quality
.venv/bin/python -m training.goat_lesson2_eval verdict --out runs/exact-guided-lesson2/_eval/verdict.json

# 6. lesson 2 fix round for A2C, AlphaZero and MuZero (which failed only condition c), into runs/exact-guided-lesson2-fix/, evaluated on fresh lesson2fix-* namespaces
for a in a2c alphazero muzero; do
  .venv/bin/python -m training.goat_safety_finetune --lesson forks --algorithm $a --runs runs/exact-guided-lesson2 --out runs/exact-guided-lesson2-fix --opponent-runs runs/exact-guided-lesson1 --weights-from current --hang-weight 16 --rounds 2 --games-per-round 4000 --epochs 30 --lr 3e-4 --workers 12 --rng-seed 1
  for phase in exact heldout strong campaign; do .venv/bin/python -m training.goat_lesson2_eval matches --phase $phase --candidate-root runs/exact-guided-lesson2-fix --namespace-prefix lesson2fix --eval-dir runs/exact-guided-lesson2-fix/_eval/$a --algos $a --workers 16; done
  .venv/bin/python -m training.goat_lesson2_eval hang --candidate-root runs/exact-guided-lesson2-fix --namespace-prefix lesson2fix --eval-dir runs/exact-guided-lesson2-fix/_eval/$a --algos $a --workers 16
  .venv/bin/python -m training.goat_lesson2_eval quality --candidate-root runs/exact-guided-lesson2-fix --namespace-prefix lesson2fix --eval-dir runs/exact-guided-lesson2-fix/_eval/$a --algos $a
  .venv/bin/python -m training.goat_lesson2_eval verdict --candidate-root runs/exact-guided-lesson2-fix --namespace-prefix lesson2fix --eval-dir runs/exact-guided-lesson2-fix/_eval/$a --algos $a --out runs/exact-guided-lesson2-fix/_eval/$a/verdict.json
done

# 7. lesson 2 tracked results file and lesson-2 paired run directories (runs/exact-guided-goat2/)
.venv/bin/python -m training.goat_lesson2_eval summary
.venv/bin/python -m training.goat_lesson2_eval publish --out-root runs/exact-guided-goat2

# 8. tiger lesson 1: fine-tune each published tiger from runs/exact-guided-goat2/ into runs/exact-guided-tiger1/, evaluate, package and export
for a in ppo a2c alphazero muzero; do
  .venv/bin/python -m training.tiger_finetune --algorithm $a --runs runs/exact-guided-goat2 --out runs/exact-guided-tiger1 --rounds 3 --games-per-round 4000 --epochs 30 --lr 1e-3 --heavy-weight 8 --miss-weight 4 --win-margin 0.0005 --weights-from current --rng-seed 0 --workers 10
done
for phase in headline heldout strong campaign; do .venv/bin/python -m training.tiger_lesson_eval matches --phase $phase --base-root runs/exact-guided-goat2 --workers 16; done
.venv/bin/python -m training.tiger_lesson_eval quality --base-root runs/exact-guided-goat2
.venv/bin/python -m training.tiger_lesson_eval verdict --base-root runs/exact-guided-goat2 --out runs/exact-guided-tiger1/_eval/verdict.json
.venv/bin/python -m training.tiger_lesson_eval summary
rm -rf runs/exact-guided-published
.venv/bin/python -m training.tiger_lesson_eval publish
make models
make compute-cost
.venv/bin/python -m training.published_head_to_head --workers 16
make guide-data
```

The `--workers` values only set the parallelism. The fine-tunes, the matches and the quality measure take hours (MuZero's lessons took 5.99 CPU hours for goat lesson 1, 10.81 CPU hours for goat lesson 2 plus its fix round, and 4.22 CPU hours for tiger lesson 1). `summary` is deterministic given `_eval/` and the manifests, and `publish` refuses to overwrite a directory, so remove `runs/exact-guided-published/` before redoing it. `make models` refuses to export if a published file is not the one `goat-lesson2.json` and `tiger-lesson1.json` record.

### Cost

`make compute-cost` writes `results/compute/cost.json` for both arms from `runs/`. The 32 chains of the arm without the solver took 244 CPU hours and the 32 of the arm with it 221, each on one BLAS thread (`OMP_NUM_THREADS=1`); the median chain took 0.86 and 2.39 CPU hours for PPO, 0.77 and 2.25 for A2C, 5.44 and 6.51 for AlphaZero, and 23.37 and 16.18 for MuZero. The one-time costs are not in those figures: a tablebase rebuild took 210 s wall-clock on 32 threads (643 CPU seconds), and the value fit took 2,903 s wall-clock on 8 torch threads, with its processor time not recorded.

What to expect from a retraining: the same seeds give identical event streams on the same machine with one BLAS thread. Across machines, floating-point differences change individual trajectories, so ratings agree within the reported intervals rather than digit for digit. The results are statements about the distribution over seeds, and the intervals in `results/<arm>/ratings.json` and `results/exact-guided/role-comparison.json` are the yardstick for a replication.

## What is not reproduced bit for bit

* Checkpoints from a new training run on another machine (floating point, see above).
* PDF files: the data figures depend on the matplotlib and font versions, and `report/report.pdf` and the diagrams embed their build time; the numbers behind the figures are compared exactly by `make verify`.
* Wall-clock and processor times (`wall_seconds`, `cpu_seconds`, `results/compute/cost.json`) depend on the machine and its load.
* The candidate runs behind `results/exact-guided/candidates.json` were trained with an earlier form of the arm's code; their rating tables are tracked so the comparison can be recomputed, but this repository does not retrain them.
* The position sets of the value fit (`results/exact-values/positions.npz`) and of the move-quality measure (`results/move-quality/`) were sampled once during development and are tracked as inputs.
