# Contributing to Bagh-Chal

Thank you for contributing to Bagh-Chal! Please review this guide and our [Code of Conduct](CODE_OF_CONDUCT.md) before opening a pull request.

## 1. Local Setup

### Browser UI only (Node.js)

Requires **Node.js 22+** (LTS).

```bash
npm ci
npm run dev
```

### Full suite (Browser + Python + C++ native core)

Requires **Node.js 22+**, **Python 3.12**, and a **C++17 compiler** (`g++`).

```bash
make setup
```

If Python 3.12 is installed under a custom path:

```bash
make setup PYTHON=/path/to/python3.12
```

## 2. Verification Commands

Run the checks relevant to your change before opening a pull request:

| Scope | Command | Notes |
| --- | --- | --- |
| Frontend unit & UI tests | `npm test` | Runs Vitest across all `src/**/*.test.{ts,tsx}` |
| Frontend lint | `npm run lint` | Runs `oxlint` (must pass with 0 warnings/errors) |
| TypeScript check | `npm run typecheck` | Runs `tsc -b --noEmit` |
| Production bundle | `npm run build` | Type-checks and builds `dist/` |
| Python lint | `make lint-py` | Runs `ruff check training ops scripts report/scripts` |
| Python test suite | `make test-py` | Runs `pytest training/tests -q` (auto-builds `native/`) |
| Full verification | `make test lint typecheck build` | Recommended before submitting mixed changes |
| Report & reproducibility | `make verify` | Recomputes every number of the report and the settings comparison from `results/` and checks they match the tracked files |

## 3. Architecture & Conventions

- **Keep game logic decoupled from React:** Pure board graph, rules, move encoding, notation, and reducer live in `src/game/`. Opponent selection, alpha-beta search, and ONNX Runtime inference live in `src/computer/`. UI state and components belong in `src/components/` and `src/hooks/`.
- **Keep TypeScript, Python, and C++ in lockstep:** `src/game/rules.ts` mirrors `training/baghchal/rules.py` and `native/baghchal.cpp`, and `src/game/encoding.ts` mirrors `training/baghchal/encoding.py`. Whenever rules or observation/action encodings change, update all implementations, regenerate `fixtures/` with `make fixtures`, and run both test suites.
- **Do not hand-edit generated files:** Always regenerate `fixtures/` (`make fixtures`), `public/models/` (`make models`), `report/generated/` and `report/figs/` (`make report`), and `src/guide/guide-data.json` (`make guide-data`). See [the reproduction guide](docs/reproducing.md) for inputs and workflows.
- **Adding a browser opponent:** Implement the `ComputerPlayer` contract and register its factory in `src/computer/playerFactory.ts`; enable or reorder playable IDs in `public/opponents.json`.
- **Legal-action masking everywhere:** Networks and search players always mask illegal actions before selection, and the rule engine re-validates every move before applying it.

## 4. Pull Request Process

1. Fork the repository and create a topic branch from `main`.
2. Make focused changes following `.editorconfig` and the existing style.
3. Run the checks listed above and confirm everything passes locally.
4. Open a pull request using [the PR template](.github/PULL_REQUEST_TEMPLATE.md). Include desktop/mobile screenshots if you modified the browser UI or `/guide/`.

## Security Reports

Please do not disclose security vulnerabilities in public issues or pull requests. See [SECURITY.md](SECURITY.md) for private reporting instructions.
