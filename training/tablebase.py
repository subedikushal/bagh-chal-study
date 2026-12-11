"""Python access to the exact movement-phase tablebase built by ``native/tablebase.cpp``.

    native/tb_build runs/tablebase/movement.tb --threads 8 --verify
    python -m training.tablebase --stats runs/tablebase/movement.tb --out runs/tablebase/dtm.json

Values are game-theoretic with infinite play (cycles and the goat stall are draws) for the side
to move; ``dtm`` is the number of plies to the end of the game under optimal play (shortest for
a win, longest for a loss). Only movement-phase positions (all 20 goats placed, at most 4
captured, game not over) are covered; ``value`` returns None elsewhere.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

from .baghchal import rules

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "native")
_SRC = os.path.join(_ROOT, "tablebase.cpp")
_LIB = os.path.join(_ROOT, "libtablebase.so")


def _load() -> ctypes.CDLL:
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        fd, tmp = tempfile.mkstemp(suffix=".so", dir=_ROOT)
        os.close(fd)
        try:
            subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC", "-o", tmp, _SRC],
                           check=True, capture_output=True, text=True)
            os.replace(tmp, _LIB)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    lib = ctypes.CDLL(_LIB)
    lib.tb_open.argtypes = [ctypes.c_char_p]
    lib.tb_open.restype = ctypes.c_int
    lib.tb_lookup.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int]
    lib.tb_lookup.restype = ctypes.c_int
    return lib


@dataclass(frozen=True)
class TBValue:
    result: str      # "win" | "loss" | "draw" for the side to move
    dtm: int         # plies to the end (0 for a draw)

    @property
    def score(self) -> float:
        return {"win": 1.0, "draw": 0.5, "loss": 0.0}[self.result]


def masks(state: rules.GameState) -> tuple[int, int, int]:
    t = g = 0
    for r in range(5):
        for c in range(5):
            pid = state.occupancy[r][c]
            if pid is not None:
                if state.pieces[pid][0] == "tiger":
                    t |= 1 << (r * 5 + c)
                else:
                    g |= 1 << (r * 5 + c)
    return t, g, (1 if state.current == "tiger" else 0)


def state_from_masks(tigers: int, goats: int, side: int, captured: int) -> rules.GameState:
    """The movement-phase position with tigers on the points of ``tigers``, goats on those of ``goats`` (bit ``5 * row +
    col``), ``side`` to move (0 goat, 1 tiger) and ``captured`` goats taken: the inverse of ``masks``."""
    occupancy: list[list] = [[None] * rules.BOARD_SIZE for _ in range(rules.BOARD_SIZE)]
    pieces: dict = {}
    n_tiger = n_goat = 0
    for i in range(rules.BOARD_SIZE * rules.BOARD_SIZE):
        row, col = divmod(i, rules.BOARD_SIZE)
        if tigers >> i & 1:
            pid, n_tiger = f"tiger-{n_tiger}", n_tiger + 1
            pieces[pid] = ("tiger", row, col)
            occupancy[row][col] = pid
        elif goats >> i & 1:
            pid, n_goat = f"goat-{n_goat}", n_goat + 1
            pieces[pid] = ("goat", row, col)
            occupancy[row][col] = pid
    return rules.GameState(occupancy=occupancy, pieces=pieces, current="tiger" if side else "goat", phase="movement",
                           goats_placed_total=rules.TOTAL_GOATS, goats_captured=captured, status="playing")


class Tablebase:
    def __init__(self, path: str) -> None:
        self._lib = _load()
        rc = self._lib.tb_open(os.fsencode(path))
        if rc != 0:
            raise FileNotFoundError(f"cannot open tablebase {path!r} (code {rc})")

    def value(self, state: rules.GameState) -> Optional[TBValue]:
        """Exact value for the side to move, or None outside the table's domain."""
        if state.status != "playing" or state.phase != "movement" or state.goats_captured > 4:
            return None
        t, g, side = masks(state)
        raw = self._lib.tb_lookup(t, g, side)
        if raw < 0:
            return None
        if raw == 0:
            return TBValue("draw", 0)
        return TBValue("loss" if raw & 1 else "win", raw >> 1)


class LayerCounts:
    """Per-layer result counts written next to the table (``layers.json``)."""

    def __init__(self, data: dict) -> None:
        self.data = data

    @classmethod
    def load(cls, path: str) -> "LayerCounts":
        with open(path) as f:
            return cls(json.load(f))

    def total(self) -> int:
        return sum(sum(v.values()) for v in self.data.values())

    def share(self, captured: int, side: str, result: str) -> float:
        cell = self.data[f"{captured}/{side}"]
        return cell[result] / sum(cell.values())

    @classmethod
    def from_stdout(cls, path: str) -> "LayerCounts":
        data = {}
        for line in open(path):
            d = dict(x.split("=") for x in line.split())
            data[f"{d['captured']}/{d['side']}"] = {"draw": int(d["draw"]), "win": int(d["win"]), "loss": int(d["loss"])}
        return cls(data)


HEADER_BYTES = 64
N_TIGER_SETS = math.comb(25, 4)


def layer_bounds() -> list[tuple[int, int]]:
    """[start, end) of each capture layer c = 0..4 in the table, in entries (both sides to move interleaved: entry
    ``2 * i + side``, side 0 the goat), as in ``encode`` of ``native/tablebase.cpp``."""
    bounds, off = [], 0
    for c in range(5):
        n = N_TIGER_SETS * math.comb(21, 20 - c)
        bounds.append((2 * off, 2 * (off + n)))
        off += n
    return bounds


def dtm_stats(path: str, chunk: int = 1 << 26) -> dict:
    """Longest distance to the end (plies, optimal play) of the won and of the lost positions, per capture layer and
    side to move and overall, read directly from the table file."""
    import numpy as np

    table = np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_BYTES)
    by_layer: dict[str, dict[str, int]] = {}
    for c, (start, end) in enumerate(layer_bounds()):
        best = {("goat", "win"): 0, ("goat", "loss"): 0, ("tiger", "win"): 0, ("tiger", "loss"): 0}
        for lo in range(start, end, chunk):
            block = np.asarray(table[lo:min(end, lo + chunk)])
            for side_index, side in enumerate(("goat", "tiger")):
                v = block[(side_index - lo) % 2::2]
                v = v[v != 0]
                for result, flag in (("win", 0), ("loss", 1)):
                    d = v[(v & 1) == flag] >> 1
                    if d.size:
                        best[(side, result)] = max(best[(side, result)], int(d.max()))
        for side in ("goat", "tiger"):
            by_layer[f"{c}/{side}"] = {"win": best[(side, "win")], "loss": best[(side, "loss")]}
    return {
        "max_dtm": {r: max(v[r] for v in by_layer.values()) for r in ("win", "loss")},
        "by_layer": by_layer,
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Statistics of the movement-phase table")
    p.add_argument("--stats", required=True, help="the table file (runs/tablebase/movement.tb)")
    p.add_argument("--out", default="runs/tablebase/dtm.json")
    a = p.parse_args(argv)
    stats = dtm_stats(a.stats)
    with open(a.out, "w") as f:
        json.dump(stats, f, indent=1)
        f.write("\n")
    print(f"[tablebase] longest forced win {stats['max_dtm']['win']} plies, longest loss {stats['max_dtm']['loss']} -> {a.out}")


if __name__ == "__main__":
    main()
