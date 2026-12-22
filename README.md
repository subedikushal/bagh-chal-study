# Bagh-Chal

[![CI](https://github.com/subedikushal/bagh-chal-study/actions/workflows/ci.yml/badge.svg)](https://github.com/subedikushal/bagh-chal-study/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Play-Live%20Demo-294e3d)](https://bagh-chal-rho.vercel.app/)

A browser-based implementation of **Bagh-Chal**—the traditional Nepali strategy game of four tigers against twenty goats—and the code, results and report of a study that trains **PPO**, **A2C**, **AlphaZero** and **MuZero** on it twice, without and with an exact solver of the game, and rates every goat and tiger on a calibrated, role-aware Elo ladder. The report is [`report/report.pdf`](report/report.pdf).

**Authors:** Kushal Subedi and Manoj Adhikari, Kennesaw State University

- **Play online:** [bagh-chal-rho.vercel.app](https://bagh-chal-rho.vercel.app/)
- **Interactive documentation (`/guide/`):** [bagh-chal-rho.vercel.app/guide/](https://bagh-chal-rho.vercel.app/guide/)

<p align="center">
  <a href="https://bagh-chal-rho.vercel.app/"><img src="docs/images/gameplay.gif" width="850" alt="Animation of a full Bagh-Chal game on the website: goats fill the board, tigers jump over five of them, and the tigers win."></a>
  <br>
  <em>A full game on the website, with AlphaZero choosing the moves of both sides. The tigers win by capturing five goats.</em>
</p>

---

## Screenshots

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/images/new-game.webp" alt="New game form: play a friend or the computer, choose a side, and pick an opponent by its Elo rating."><br><em>Choose a side and an opponent, listed by its Elo rating for the side it plays</em></td>
    <td width="50%" align="center"><img src="docs/images/capture-hint.webp" alt="A selected tiger on B2 with green dots on the points it can move to and a red ring on B4, where it lands if it jumps the goat on B3."><br><em>A selected tiger: green dots are moves, the red ring is a capture</em></td>
  </tr>
  <tr>
    <td width="50%" align="center"><img src="docs/images/goats-win.webp" alt="A finished game in which the goats have trapped all four tigers; the trapped tigers are dimmed with a dashed outline."><br><em>The goats win by trapping all four tigers</em></td>
    <td width="50%" align="center"><img src="docs/images/phone.webp" alt="The new game form and a game in progress on a phone screen."><br><em>The same game on a phone</em></td>
  </tr>
</table>

---

## Highlights

- **Browser gameplay (React 19 + TypeScript + Vite):**
  - **Local two-player** pass-and-play or **play vs. Computer** (as either Goats or Tigers) running completely client-side via ONNX Runtime Web and alpha-beta search.
  - **Responsive desktop, tablet, and mobile UI:** `A–E` / `1–5` board coordinates, compact above-the-fold mobile HUD, Web Audio acoustic board effects with mute toggle, smart hover/selection hints, capture trails, and trapped-tiger indicators.
  - **Always-visible move navigation:** Step back through any previous move with one click (or `←` / `→` / `Home` / `End`), expand a 2-column clickable move list, undo (`Ctrl+Z` / `Cmd+Z`), or **Swap sides** mid-game or after completion.
- **Reinforcement-learning & exact-solver research platform (PyTorch + Gymnasium + C++17):**
  - Cross-language parity contract pinning `54`-float observations and `650` masked discrete actions across TypeScript, Python, and C++ via shared JSON fixtures in [`fixtures/`](fixtures/).
  - Movement-phase endgame tablebase (`705,743,500` positions, [`native/tablebase.cpp`](native/tablebase.cpp)), two training arms (without and with the solver) over the same algorithms, seeds and budgets, a calibrated role-aware Bradley–Terry Elo ladder (`random` = `0` through `ab6` = `894`), and a report whose every number is recomputed from the tracked results (`make verify`).

---

## Published Computer Opponents

The browser ships with the representative networks from the exact-guided arm (`public/models/`). At play time, every network selects the masked argmax move directly in one forward pass in your browser—**without** consulting the solver or tree search. A position goes in as 54 numbers, 650 move scores come out, and the rules strike out the illegal moves:

<p align="center">
  <a href="https://bagh-chal-rho.vercel.app/guide/#game-modeling"><img src="docs/images/guide-board-to-network.png" width="800" alt="A board position, the 54 numbers that describe it to a network, and the 650 move scores the network returns, with the 20 legal moves marked in green."></a>
</p>

| Opponent | Exported Seed | Published Goat Elo (95% CI) | Published Tiger Elo (95% CI) | Head-to-Head Goat Avg | Head-to-Head Tiger Avg |
| --- | :---: | :---: | :---: | :---: | :---: |
| **AlphaZero** | 102 | **1012** (989–1035) | **770** (749–791) | 0.54 | **0.54** |
| **MuZero** | 101 | 991 (967–1015) | 713 (693–735) | **0.55** | 0.46 |
| **A2C** | 104 | 964 (943–989) | 707 (686–729) | 0.49 | 0.47 |
| **PPO** | 104 | 960 (937–984) | 739 (718–762) | 0.48 | 0.47 |

Elo values come from [`public/models/registry.json`](public/models/registry.json); head-to-head scores come from 3,200 seeded games (200 per Goat × Tiger pair) recorded in [`results/exact-guided/head-to-head.json`](results/exact-guided/head-to-head.json). Alpha-beta search players at depths `1–6` are also registered.

Every goat against every tiger, 200 games per pair:

<p align="center">
  <a href="https://bagh-chal-rho.vercel.app/guide/#head-to-head"><img src="docs/images/guide-head-to-head.png" width="800" alt="Table of the four goats against the four tigers. Each cell gives the goat's mean score and its wins, draws and losses over 200 games; most games are draws."></a>
</p>

Published Elo against the processor time each player took to train:

<p align="center">
  <a href="https://bagh-chal-rho.vercel.app/guide/#analysis-cost"><img src="docs/images/guide-cost-vs-strength.png" width="800" alt="Two scatter plots, one for goats and one for tigers, of Elo against total CPU hours. AlphaZero is rated highest in both roles; PPO and A2C take the fewest hours."></a>
</p>

The pictures come from the [interactive documentation](https://bagh-chal-rho.vercel.app/guide/), which explains each of them.

---

## Quick Start (Play Locally)

Requires **Node.js 22+** (LTS).

```bash
npm ci
npm run dev
```

Open the local URL printed by Vite (`http://localhost:5173`).

To create and preview a production static build:

```bash
npm run build
npm run preview
```

### Customizing the Opponent Lineup

Edit [`public/opponents.json`](public/opponents.json) to control which registered opponents appear in the setup picker:

```json
{
  "enabled": ["ppo", "a2c", "alphazero", "muzero"]
}
```

Remove an ID to hide an opponent, add a registered alpha-beta search ID such as `"alphabeta-2"` to expose it, or set `"enabled": []` for local two-player mode only. The browser validates [`public/models/registry.json`](public/models/registry.json) structurally and verifies `.onnx` SHA-256 checksums before loading any model.

---

## Research, Testing & Reproducibility

Requires **Node.js 22+**, **Python 3.12**, and **g++** (`C++17`).

```bash
make setup            # Install npm packages + Python virtualenv (CPU PyTorch)
make lint lint-py     # Run oxlint (frontend) and ruff (Python)
make typecheck        # Run TypeScript compiler check
make test             # Run Python (pytest) and TypeScript (Vitest) test suites
make build            # Build dist/ (game at /, interactive documentation at /guide/)
make verify           # Recompute every number of the report from results/ and assert exact parity
make report           # Build report/report.pdf (needs LaTeX)
```

For training chains, exact tablebase construction, evaluation harnesses, and the provenance of every number:

- [`report/report.pdf`](report/report.pdf) — The report; its numbers come from [`report/scripts/report_figures.py`](report/scripts/report_figures.py)
- [`docs/competitive-training.md`](docs/competitive-training.md) — Both training arms, the settings tried, the results and the extra lessons
- [`docs/reproducing.md`](docs/reproducing.md) — Step-by-step commands to reproduce every evaluation, model and number
- [`docs/lesson-rules.md`](docs/lesson-rules.md) — The acceptance rules of the extra lessons, fixed before their results
- [`training/README.md`](training/README.md) — Algorithms, evaluation harness, and ONNX export
- [`results/README.md`](results/README.md) — Raw evaluation row schemas and collected results

---

## Repository Structure

| Path | Description |
| --- | --- |
| [`src/game/`](src/game/) | Pure board graph, rules, encoding (`54` obs / `650` actions), notation, audio synthesis, and reducer |
| [`src/computer/`](src/computer/) | Registry validation, opponent selection, ONNX Web inference, and alpha-beta search |
| [`src/components/`](src/components/) & [`src/hooks/`](src/hooks/) | Interactive board UI, responsive HUD, persistent move bar, dialogs, and async computer turns |
| [`src/guide/`](src/guide/) | Interactive Documentation web page (`/guide/`), driven by `guide-data.json` |
| [`public/models/`](public/models/) | Exported ONNX policy weights and generated [`registry.json`](public/models/registry.json) |
| [`fixtures/`](fixtures/) | Cross-language JSON fixtures pinning TypeScript, Python, and C++ parity |
| [`training/`](training/) | PyTorch implementations (PPO, A2C, AlphaZero, MuZero), the exact score, evaluation, ratings, and export |
| [`native/`](native/) | C++17 rule engine, alpha-beta search, placement search, and movement-phase tablebase solver |
| [`ops/`](ops/) | The chains of both arms, the campaign runner, the settings comparison, and the result collector |
| [`results/`](results/) | Tracked raw evaluation rows, ratings, exact-value fit, lesson and head-to-head results, and compute cost |
| [`report/`](report/) | The report (LaTeX), its diagrams, and the script that computes its figures and numbers |
| [`.github/`](.github/) | CI workflow (lint, typecheck, test, build, verify, audit), Dependabot config, and issue/PR templates |

---

## Contributing, Security & License

- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- **Security:** See [SECURITY.md](SECURITY.md) for private vulnerability reporting and client-side integrity details.
- **License:** Released under the [MIT License](LICENSE).

### Citation

If you use this codebase, models, or evaluation dataset in your research, please cite:

```bibtex
@misc{subedi2026baghchal,
  author = {Subedi, Kushal and Adhikari, Manoj},
  title  = {Optimizing Players of a Game of Unequal Roles with Training Signals: A Study of Bagh-Chal},
  year   = {2026},
  url    = {https://github.com/subedikushal/bagh-chal-study}
}
```
