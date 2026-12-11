# Results

The compact, machine-independent outputs of the study: both training arms (PPO, A2C, AlphaZero and MuZero, seeds 100–107, trained without and with the solver), the rating ladder, the settings tried for the arm with the solver, the extra lessons of the published networks and the compute cost. Every number and data figure of the report is computed from the files here (`make verify` checks that this holds exactly). The checkpoints and event logs they were produced from stay in `runs/`, which is not tracked (about 4.8 GB); `docs/reproducing.md` says how to regenerate each file.

```
anchors.jsonl              calibration of the rating ladder: one row per (goat anchor, tiger anchor) cell
anchors.jsonl.fit.json     the fitted ladder: Elo of every anchor (random = 0), goat-side offset, 95% intervals
tablebase/layers.json      win/draw/loss counts of the movement-phase table by (captures, side to move)
tablebase/dtm.json         longest distance to the end of won and lost positions, per layer and overall
tablebase/build.json       a fresh build of the table: threads, time, peak memory, violations, identical to the table used
exact-values/              the exact score's placement values: the tracked positions (positions.npz), one fitted network per number of goats placed (0–13; from 14 the value is searched exactly) and their manifest
compute/cost.json          training CPU hours of every chain, per-decision and play-time cost, with the final ratings (make compute-cost)
<arm>/                     competitive (trained without the solver) or exact-guided (trained with the solver)
    ratings.json           Elo of every chain's final goat and tiger on the ladder, with 95% intervals
    source-sha256.json     SHA-256 of every source file of the snapshot the arm trained with
    <algorithm>/seed<N>/
        manifest.json      configuration, hyperparameters, seed, command line, git commit, environment
        done.json          completion status, wall time, steps reached per role
        eval.jsonl         the final checkpoint's games: one row per (role, opponent), 200 greedy games each
exact-guided/
    role-comparison.json   per algorithm and role, the arm's mean rating, its interval and its change from the competitive arm
    candidates.json        the settings tried for the arm (Table 2 of the report): paired differences per seed, intervals and the inclusion rule
    candidates/<run>/      the rating table and the description (experiment.json) of every run the settings comparison reads
    goat-safety.json       the goats' first extra lesson (not leaving goats to be captured), against its acceptance rule
    goat-lesson2.json      the goats' second extra lesson (avoiding the tiger's double threats), against its acceptance rule
    tiger-lesson1.json     the tigers' extra lesson, against its acceptance rule
    head-to-head.json      every published goat against every published tiger, 200 seeded games per pair
```

A run directory without `done.json` did not finish; all 64 here did (`status: "ok"`). The acceptance rules of the three lessons were fixed before their results and are in `docs/lesson-rules.md`.

## Row formats

`eval.jsonl`, one JSON object per line:

| Field | Meaning |
|---|---|
| `run`, `arm`, `algorithm`, `seed` | the chain |
| `role` | the side the network played: `goat` or `tiger` |
| `step` | training steps (PPO, A2C) or searched decisions (AlphaZero, MuZero) per role of the evaluated checkpoint |
| `mode` | how the network chose its moves: `greedy` (masked argmax, as in the browser) |
| `opponent` | `random` or an anchor `ab1` … `ab6` (alpha-beta search to that depth) |
| `goat_mask`, `training_goat_mask` | the action mask the goat played and was trained with: `legal` in both arms |
| `opening_namespace` | the seeded cohort of random openings the games start from (`competitive`) |
| `games`, `wins`, `draws`, `losses`, `score` | outcome counts from the network's side; `score` = (wins + draws / 2) / games |
| `end_counts`, `plies_mean`, `captures_mean`, `phase2_rate` | how the games ended, mean length, mean captured goats, share of games that reached the movement phase |
| `max_plies`, `opening_plies` | game cap (600) and length of the seeded random opening (4) |
| `checkpoint_sha256`, `evaluator_sha256` | the evaluated checkpoint and the evaluation code |
| `cpu_seconds`, `wall_seconds` | training CPU and wall time of the chain when the checkpoint was saved; machine-dependent, not used in any rating |

`anchors.jsonl`: `goat`, `tiger` (anchor names), `games`, `goat_wins`, `tiger_wins`, `draws`, `goat_score`, `plies_mean`. `ratings.json`: `run`, `arm`, `algorithm`, `seed`, `role`, `step`, `decisions`, `mode`, `rating`, `ci_lo`, `ci_hi` (95% bootstrap interval), `saturated` (the network scored 97% or more against the strongest anchor it met, so its rating is a lower bound set by the ladder), `n_anchors`, `cpu_seconds`, `wall_seconds`.

## Provenance of the manifests

`ops.collect_results` copies `manifest.json` from the run directory and removes what is specific to the machine that ran it (host name, interpreter path, process id) and rewrites the output directory relative to the repository. Nothing else is changed. `environment.git_commit` is the commit of the development repository the chain was trained in; that history is not part of this repository, so the trained source is identified by `<arm>/source-sha256.json` instead, the hashes of the source snapshot each campaign copied before its first chain started. The snapshot also holds files of earlier experiments that the two arms do not use.

The runs under `exact-guided/candidates/` were trained during the development of the arm with the solver, with an earlier form of its code; their `experiment.json` records the setting each one tried (`options`) and the run it is compared with (`baseline`). Only their ratings are tracked, so `candidates.json` can be recomputed (`python -m ops.candidate_intervals`) but the candidate runs themselves are not rerun by this repository.
