"""Generate fixtures/alphabeta.json: root scores of the native alpha-beta on random positions.

    .venv/bin/python scripts/generate_alphabeta_fixtures.py

Each entry replays ``actions`` from the initial position and records the score that the C++ search
(`native/baghchal.cpp`, the calibration anchors) assigns to the best move at ``depth`` plies. The TypeScript search
(`src/computer/alphabeta/`) must reproduce the scores exactly; the chosen move may differ among equally good moves.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from training import native  # noqa: E402
from training.baghchal import encoding, rules  # noqa: E402


def root_score(state: rules.GameState, depth: int) -> float | None:
    occ, side, placed, captured = native._pack(state)
    score, nodes = ctypes.c_double(), ctypes.c_uint64()
    pick = native._lib.bc_alphabeta(native._ptr(occ, ctypes.c_int8), side, placed, captured, depth, 12345,
                                    ctypes.byref(score), ctypes.byref(nodes))
    return None if pick < 0 else float(score.value)


def main() -> None:
    rng = np.random.default_rng(20260921)
    entries = []
    while len(entries) < 120:
        state = rules.create_initial_state()
        actions: list[int] = []
        for _ in range(int(rng.integers(0, 90))):
            legal = encoding.get_legal_action_ids(state)
            if state.status != "playing" or not legal:
                break
            a = int(legal[int(rng.integers(len(legal)))])
            actions.append(a)
            state = encoding.apply_encoded_action(state, a)
        if state.status != "playing":
            continue
        depth = int(rng.integers(1, 5))
        score = root_score(state, depth)
        if score is not None:
            entries.append({"actions": actions, "depth": depth, "score": score})
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "alphabeta.json")
    with open(out, "w") as f:
        json.dump({"schema": "alpha-beta root scores of native/baghchal.cpp", "entries": entries}, f)
        f.write("\n")
    print(f"wrote {len(entries)} entries -> {os.path.normpath(out)}")


if __name__ == "__main__":
    main()
