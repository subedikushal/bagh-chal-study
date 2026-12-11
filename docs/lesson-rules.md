# Acceptance rules of the extra lessons

The rules below were written before the results of each lesson and are kept as written, with dates; `training/goat_safety_eval.py`, `training/goat_lesson2_eval.py` and `training/tiger_lesson_eval.py` implement them.

## Acceptance protocol for the goat-safety fine-tunes (fixed before the AlphaZero/MuZero results)

The requirement is to evaluate properly after fine-tuning, so that no algorithm loses its original strength in either role. The protocol below applies to all four algorithms, including PPO and A2C, whose earlier checks were development runs.

### Measurements

Each pair of an original published network and its fine-tuned version is measured the same way.

1. **Held-out rating, both roles.**
   - Use the arena's protocol: greedy, 7 anchors, 4 random opening plies, max 600 plies, the same anchor fit (`results/anchors.jsonl.fit.json`).
   - The openings are a new namespace, `safety-heldout`, which neither development nor the campaign used.
   - Play 400 games per anchor and role.
   - The original and the fine-tuned network play the identical seeded games.
   - Report the calibrated Elo with its interval for each.
   - Report the paired difference with a 95% interval, from a bootstrap that resamples whole opening seeds. Each resampled seed carries both networks' results for that seed.
2. **The campaign protocol (200 games per anchor, competitive openings)** for both roles, to compare with the published numbers.
3. **Against the strongest opponents, 200 games each.**
   - Goats meet ab5, ab6, the exact-score tiger (greedy, epsilon 0) and the exact-guided AlphaZero tiger network.
   - Tigers of AlphaZero and MuZero meet ab5, ab6, the exact-score goat and the exact-guided AlphaZero goat network.
   - Report wins, draws and losses, and goats lost per game.
4. **Hangs.** Count placement decisions after the opening where a safe move existed but an unsafe move was played. Use the capture, random, ab1–ab3 and strongest-tiger opponents.
5. **Move quality.** Run `runs/experiments/potential/quality.py eval` on the fixed goat and tiger position sets, giving the class-drop rate overall and by stage. (In this repository the measure is `python -m training.move_quality eval` on `results/move-quality/`, which gives the same rates.)
6. **Identity check.** PPO and A2C tiger files must be byte-identical to the originals, since their tigers are not fine-tuned.

### Acceptance rule (per algorithm)

A fine-tuned network is accepted only if all four of these hold:

- **(a) Goat strength.** The held-out paired goat Elo difference has a 95% interval that does not lie entirely below 0, and its point estimate is at least −10.
- **(b) Tiger strength** (AlphaZero and MuZero only). The same conditions apply to the held-out paired tiger Elo difference.
- **(c) Hangs.** The hang rate against the capture tiger and against the strongest tigers drops.
- **(d) Move quality.** The goat class-drop rate does not rise by more than 1 point. For AlphaZero and MuZero, the tiger class-drop rate also does not rise by more than 1 point.

If a fine-tune fails, the controller first tries the fallbacks below, evaluated with the same rule:

1. The earlier round's checkpoint.
2. A safety-only variant, which removes hanging moves but otherwise keeps the original policy: the target is p0 renormalised on all safe moves, not only the teacher's best safe moves.

If nothing passes, that algorithm keeps its original published network.

## Lesson 2: avoiding the double-threat (fork) losses against the exact-score tiger (fixed before any lesson-2 result)

The second lesson starts from the published (lesson-1) goat of each algorithm and trains the goat role only. The tigers are unchanged (for AlphaZero and MuZero the published tiger is the original network, which the lesson-2 run directory carries over byte for byte), so condition (b) holds by identity. Each lesson-2 goat is compared with the published goat it started from, over identical seeded games.

### Measurements

1. **Held-out goat rating.** Openings namespace `lesson2-heldout`, 400 games per anchor, greedy, 7 anchors, 4 random opening plies, max 600 plies, the anchor fit `results/anchors.jsonl.fit.json`. The published and the lesson-2 goat play the identical seeded games. The paired difference in calibrated Elo has a 95% interval from a bootstrap that resamples whole opening seeds (2000 draws).
2. **Hangs.** The one-ply hang rate is the share of placement decisions after the four opening plies, where a safe move existed, in which an unsafe move was played. It is measured against the capture tiger (the hang audit, 400 games, which also reports random, ab1 to ab3) and against the strongest tigers pooled (ab5, ab6, the exact-score tiger at epsilon 0 and the exact-guided AlphaZero tiger network; 200 games each, namespace `lesson2-strong`).
3. **Move quality.** `runs/experiments/potential/quality.py eval` on the fixed goat position set: the class-drop rate overall and by stage. (In this repository the measure is `python -m training.move_quality eval` on `results/move-quality/`, which gives the same rates.)
4. **The new headline.** The goat's score (win 1, draw 0.5, loss 0) against the exact-score tiger (greedy, epsilon 0), 500 games on the openings namespace `lesson2-exact`, the identical seeded games for both goats. The paired difference in mean score over the same openings has a 95% interval from a bootstrap that resamples whole games (2000 draws).

### Acceptance rule (per algorithm)

A lesson-2 network is accepted only if all four hold:

- **(a) Goat strength.** The held-out paired goat Elo difference has a 95% interval that does not lie entirely below 0, and its point estimate is at least -10.
- **(b) Tiger strength.** Holds by identity (the tiger files are unchanged).
- **(c) Hangs.** The one-ply hang rate against the capture tiger and against the strongest tigers (pooled) is not higher than the published goat's by more than 0.5 points.
- **(d) Move quality.** The goat class-drop rate does not rise by more than 1 point.
- **(e) New headline.** The score against the exact-score tiger improves: the 95% interval of the paired difference over the same openings lies entirely above 0.

### Also reported (not part of the rule)

- Wins, draws and losses against ab5, ab6 and the AlphaZero tiger network (namespace `lesson2-strong`, 200 games each), and against the exact-score tiger (the same strong cell and the `lesson2-exact` cell).
- The first-blunder breakdown against the exact-score tiger, before and after: for each lost game the goat's first class-losing move, tagged `fork` (the move is one-ply safe, but the tiger has a reply after which every goat move leaves a goat capturable), `hang` (the move leaves a goat capturable while a safe move existed) or `deeper`, and the phase (placed 2-7, 10-13, 14-19, movement). The breakdown is computed on the `lesson2-exact` games.

If a lesson-2 network fails the rule, the controller decides what to do; no fallback is pre-registered.

## Lesson 2 fix round (fixed on 2026-12-07, before any fix-round result)

### Why

The PPO lesson-2 goat passed the rule. The A2C and AlphaZero lesson-2 goats passed (a), (b), (d) and (e) but failed (c): their hang rate against the strongest tigers (pooled) rose from 0.63% to 1.37% (A2C) and from 0.25% to 0.82% (AlphaZero), above the 0.5-point limit. Replaying the `lesson2-strong` games and labelling each hang with the exact score shows that most of the extra hangs were avoidable. In those hangs a safe move kept the same result class: 55 → 125 (A2C) and 22 → 70 (AlphaZero). Fewer were sacrifices where only unsafe moves kept the class: 5 → 29 and 4 → 29. The rest lost the class: 7 → 15 and 4 → 5. The lesson-2 target never asks for an avoidable hang, but during lesson 2 the network's argmax drifted onto such moves, on its training states as well (AlphaZero's unsafe-argmax rate on training states rose from 0.48% to 0.99%). The lesson-2 state weights came from the starting network, so states where only the drifted network hangs were never up-weighted.

### Method

There is one fix run per algorithm that failed only (c): A2C and AlphaZero. MuZero gets the same fix if its lesson-2 network fails only (c).

- **Start and target.** The run starts from the lesson-2 goat and uses it as p0. The target is the lesson-2 goat's policy restricted to the lesson-2 allowed set (keep the class, then stay safe, then avoid forks, then the score margin) and renormalised. The fork lesson is kept, and mass on avoidable hangs is removed.
- **State weights.** The weights are recomputed each round from the network that plays that round, not from the starting network (`--weights-from current`). Each state gets the largest weight that applies:
  - hang weight 16 where that network's argmax hangs a goat although a safe move exists;
  - miss weight 4 where its argmax gives up the class;
  - fork weight 4 where its argmax allows an avoidable fork.
- **Settings.** 2 rounds of 4000 games, with the lesson-2 opponent mix and opening plies (0, 2, 4). 30 epochs at learning rate 3e-4. Run seed 1, so the game seeds differ from lesson 2's. Output in `runs/exact-guided-lesson2-fix`. The published-network opponents are the published tigers, as in lesson 2 (`--opponent-runs runs/exact-guided-published`). The first launch stopped before its first game because it looked for them in the lesson-2 root; that is the only change since this section was written, and no fix-round result existed then.

### Evaluation and rule

The measurements and the acceptance rule (a)–(e) are those of lesson 2. Each fix network is compared with the published (lesson-1) goat over identical seeded games, on fresh openings namespaces: `lesson2fix-heldout` (400 games per anchor), `lesson2fix-strong` (200 games per strong tiger) and `lesson2fix-exact` (500 games). The hang audit against the capture tiger replays its fixed games (seeds 10 000 + i, no opening), as it did for lesson 2.

### Fallback (fixed now)

If a fix network fails the rule, that algorithm keeps its published lesson-1 goat, and no further round is run. PPO's accepted lesson-2 goat is not retrained. A MuZero lesson-2 network that fails a condition other than (c) also keeps the lesson-1 goat.

### Decision after the fix round (the authors', 2026-12-07, after seeing the results)

The AlphaZero fix network failed only (c): its hang rate against the strongest tigers (pooled, `lesson2fix-strong`) rose from 0.18% to 0.77%, 0.09 points above the limit. Under the fallback above it would have kept the lesson-1 goat. It passed every other condition by a wide margin. Its held-out goat Elo rose by 88 (95% interval +76 to +101), and its score against the exact-score tiger rose from 0.321 to 0.435 (losses 185 → 70 of 500). Against the strongest tigers it lost fewer goats per game, 2.9 → 2.2, and against the capture tiger its hang rate was unchanged at 0.09%. Of its 99 hangs against the strongest tigers, 4 gave up the result class (5 of 22 for the published goat), 25 were sacrifices where only unsafe moves kept the class, and 70 kept the class although a safe move also kept it. The user decided that the network whose overall performance improved is kept: the AlphaZero fix network is accepted despite (c). This departs from the fallback fixed above, and the report says so. The same principle applies to MuZero: its latest network is kept if its overall performance improved. (MuZero's fix network subsequently passed all five conditions of the rule.)

## Tiger Lesson 1: late-placement trap avoidance, trap-capture rejection, forks and win conversion (fixed on 2026-12-07, before any tiger fine-tune run)

### Why

The four published exact-guided tigers are still the arm's original networks (PPO 641, A2C 665, AlphaZero 666, MuZero 551), far behind the published goats (960–1012). An autopsy of 900 games per tiger against strong (`exact`, `az-goat`, `ab6`) and mid-tier (`ab2`–`ab4`) goats found five weaknesses: (1) late-placement trap blindness (`place 14–19`), where 52%–70% of fatal blunders let the goat immediately immobilize a tiger on the next ply (fixed-set class-drop rate 27.1%–34.4% in `place 16–19`); (2) poor win conversion (48.7%–58.5% vs mid goats, 14.3%–29.8% vs strong goats, compared with 99.1% and 92.3% for the exact tiger); (3) trap-capture addiction (taking class-losing captures 90%–100% of the time); (4) missing 36%–72% of class-keeping 2-ply forks; and (5) threefold-repetition draws in winning movement positions without dropping class. At 62%–70% of fatal tiger blunders the class-saving move is already rank 2 in the tiger's policy (79%–85% in top 3). Because `runs/exact-guided-published/` stores `goat_step*.pt` and `tiger_step*.pt` separately for all four algorithms, a tiger-only fine-tune leaves the published goats untouched.

### Method (`training/tiger_finetune.py`)

Each run starts from the published tiger checkpoint (`runs/exact-guided-published/<algo>/seed<N>/`, which is the arm's original tiger), uses it as `p0`, trains the tiger policy only (all policy weights for PPO/A2C; trunk/representation and policy head for AlphaZero/MuZero), and copies the published goat checkpoint unchanged byte for byte into `runs/exact-guided-tiger1/<algo>/seed<N>/`.

- **Allowed set `T(s)` (`tiger_allowed`).** Let `C` be the legal tiger moves achieving the best exact result class (minimum goat `result_class`: `−1` tiger win, `0` draw, `+1` goat win). If `best_class == -1` and `state.phase == "movement"`, `T` is the moves in `C` within `win_margin = 0.0005` of the best mover score in `C` (strictly minimal DTM, and strictly immediate winning 5th captures when available). Otherwise: when `best_class == 0`, no capture is in `C`, and some move in `C` creates a 2-ply tiger fork (every legal goat reply leaves a tiger capture), restrict the pool to those fork-creating moves in `C`; then take all moves in the pool within `margin = 0.02` of the best mover score in the pool. Target is `p0` restricted to `T` and renormalised (uniform over `T` when `p0` puts under `1e-6` on `T`), trained with cross-entropy and random 8-fold board symmetries.
- **Training opponents (never rating anchors `ab1`–`ab6`).** 40% published Lesson-2 goats (`published-ppo` 0.075, `published-a2c` 0.075, `published-alphazero` 0.125, `published-muzero` 0.125, each with `published_epsilon = 0.05`); 35% exact-score goats (`exact-greedy-e0` 0.075, `exact-trap-e0` 0.125, `exact-greedy` at epsilon 0.1 0.075, `exact-trap` at epsilon 0.1 0.075); 25% noisier/weaker goats (`exact-noisy` at epsilon 0.3 0.15, `random` 0.10).
- **State weights (`--weights-from current` from round 0).** Recomputed each round from the playing tiger network's argmax: `8×` for class drops in `place 14–19` or `movement`, trap captures that drop the class, or missed winning 5th captures; `4×` for class drops in `place 0–13`, non-optimal DTM moves in winning movement positions, or missed class-keeping 2-ply forks when no capture is in `C`; `1×` otherwise.
- **Settings.** 3 rounds × 4,000 games, opening plies `(0, 2, 4)`, tiger exploration `epsilon = 0.1`, 30 epochs, lr `1e-3`, batch size 256, `rng_seed = 0`, 10% held-out by state hash. PPO and A2C run and are evaluated first before launching AlphaZero and MuZero.

### Measurements and acceptance rule (`training/tiger_lesson_eval.py`)

Each candidate (`tiger1`) is compared with the published original tiger (`published`) over identical seeded games on fresh namespaces: `tiger1-heldout` (400 games/anchor, 7 anchors), `tiger1-strong` (200 games each vs `ab5`, `ab6`, `exact` goat, published `az-goat`), `tiger1-headline` (500 games vs published `az-goat`, greedy), and `campaign` (200 games/anchor on `competitive` openings, for the shown Elo).

A tiger-lesson-1 network is accepted only if all five hold:

- **(a) Held-out tiger strength.** Paired held-out tiger Elo difference (`tiger1-heldout`) has a 95% bootstrap interval lying entirely above 0 (`ci_lo > 0`).
- **(b) Goat strength.** Holds by identity (the goat checkpoint is byte-identical to the published Lesson-2 goat).
- **(c) Strong-goat score and tactical guard.** Pooled score against the four strong goats (`tiger1-strong`) improves with 95% paired CI > 0, trap-capture rate against the strong goats does not rise, and missed 5th-capture wins do not rise.
- **(d) Tiger move quality.** Fixed-set tiger class-drop rate (`quality.py eval` on `tiger.pkl`) does not rise (`rise_points <= 0`).
- **(e) Headline matchup.** Score against the published 1012-Elo AlphaZero goat (`tiger1-headline`, 500 games) improves with 95% paired CI > 0 (`ci_lo > 0`).

If a candidate fails, that algorithm keeps its original published tiger unless a pre-registered follow-up or a recorded decision of the authors supersedes it.
