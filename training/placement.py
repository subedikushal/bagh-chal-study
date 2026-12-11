"""Exact placement-phase search into the movement-phase tablebase, built from ``native/placement.cpp``.

The search is a win/draw/loss negamax over the placement phase whose leaves, after the 20th placement, are read from the
table of ``training.tablebase`` (``runs/tablebase/movement.tb``). Sides are 0 for the goat and 1 for the tiger, boards are
bitboards with bit ``5 * row + col`` as in ``training.tablebase.masks``, and every result is for the side to move: 1 win,
0 draw, -1 loss. Positions are reached with ``placed`` goats placed so far (captured goats included) and ``captured`` goats
taken.

    t, g = masks(state)
    placement_value(t, g, side, state.goats_placed_total, state.goats_captured)

The table is opened lazily by the first call that needs it (``open_table``).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from typing import Optional

import numpy as np

from .baghchal import rules

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_ROOT = os.path.join(_REPO, "native")
_SRC = os.path.join(_ROOT, "placement.cpp")
_DEPS = (_SRC, os.path.join(_ROOT, "tablebase.cpp"))
_LIB = os.path.join(_ROOT, "libplacement.so")

DEFAULT_TABLE = "runs/tablebase/movement.tb"

_CAP = 4096
_TIGER_CAP = 64
_P = np.ctypeslib.ndpointer


def _load() -> ctypes.CDLL:
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < max(os.path.getmtime(p) for p in _DEPS):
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
    u32, i32 = ctypes.c_uint32, ctypes.c_int
    lib.tb_open.argtypes = [ctypes.c_char_p]
    lib.tb_open.restype = i32
    lib.pl_value.argtypes = [u32, u32, i32, i32, i32, ctypes.POINTER(ctypes.c_uint64)]
    lib.pl_value.restype = i32
    lib.pl_expand.argtypes = [u32, u32, i32, i32, _P(np.uint32), _P(np.uint32), _P(np.int8), _P(np.int8), _P(np.int8),
                              _P(np.int16), i32]
    lib.pl_expand.restype = i32
    lib.pl_tiger_children.argtypes = [u32, u32, i32, _P(np.uint32), _P(np.uint32), _P(np.int8), _P(np.int8), _P(np.int8), i32]
    lib.pl_tiger_children.restype = i32
    lib.mv_raw.argtypes = [u32, u32, i32]
    lib.mv_raw.restype = i32
    lib.reply_mean.argtypes = [u32, u32, i32, i32, i32, ctypes.c_void_p]
    lib.reply_mean.restype = ctypes.c_double
    return lib


_lib_cache: Optional[ctypes.CDLL] = None
_opened: Optional[str] = None
_expand_buf: dict[str, np.ndarray] = {}
_tiger_buf: dict[str, np.ndarray] = {}


def _library() -> ctypes.CDLL:
    global _lib_cache
    if _lib_cache is None:
        _lib_cache = _load()
    return _lib_cache


def open_table(path: str = DEFAULT_TABLE) -> None:
    """Map the movement-phase table at ``path`` (relative paths are taken from the current working directory, which is the repository root for every entry point).

    Idempotent per process: opening the path that is already open does nothing. Every function that needs the table calls
    this on first use. Raises ``FileNotFoundError`` naming the path when the table cannot be opened."""
    global _opened
    full = os.path.abspath(path)
    if _opened == full:
        return
    rc = _library().tb_open(os.fsencode(full))
    if rc != 0:
        raise FileNotFoundError(f"cannot open tablebase {full!r} (code {rc})")
    _opened = full


def _ready() -> ctypes.CDLL:
    if _opened is None:
        open_table()
    return _library()


def masks(state: rules.GameState) -> tuple[int, int]:
    """The tiger and goat bitboards of ``state``."""
    t = g = 0
    for kind, r, c in state.pieces.values():
        if kind == "tiger":
            t |= 1 << (r * 5 + c)
        else:
            g |= 1 << (r * 5 + c)
    return t, g


def placement_search(t: int, g: int, side: int, placed: int, captured: int) -> tuple[int, int]:
    """The mover's exact result (1, 0, -1) in a placement-phase position, and the number of nodes searched."""
    nodes = ctypes.c_uint64()
    v = _ready().pl_value(t, g, side, placed, captured, ctypes.byref(nodes))
    return int(v), int(nodes.value)


def placement_value(t: int, g: int, side: int, placed: int, captured: int) -> int:
    """The mover's exact result (1 win, 0 draw, -1 loss) in a placement-phase position."""
    return placement_search(t, g, side, placed, captured)[0]


def movement_raw(t: int, g: int, side: int) -> int:
    """The raw table entry of a movement-phase position: 0 for a draw, otherwise ``(dtm << 1) | loss`` for the side to move,
    or -1 when the position is outside the table."""
    return int(_ready().mv_raw(t, g, side))


def _buffers(store: dict[str, np.ndarray], cap: int, keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not store:
        dtypes = {"t": np.uint32, "g": np.uint32, "c": np.int8, "final": np.int8, "value": np.int8, "parent": np.int16}
        store.update({k: np.zeros(cap, dtypes[k]) for k in keys})
    return store


def tiger_children(t: int, g: int, captured: int) -> dict[str, np.ndarray]:
    """Every tiger move from a tiger-to-move placement position: arrays ``t g c final value``. ``final`` is 1 when the move
    ends the game, with ``value`` the goats' result (+1 trap, -1 fifth capture); otherwise ``(t, g, c)`` is the goat-to-move
    position reached."""
    lib = _ready()
    b = _buffers(_tiger_buf, _TIGER_CAP, ("t", "g", "c", "final", "value"))
    n = lib.pl_tiger_children(t, g, captured, b["t"], b["g"], b["c"], b["final"], b["value"], _TIGER_CAP)
    if n > _TIGER_CAP:
        raise RuntimeError(f"{n} tiger moves exceed {_TIGER_CAP}")
    return {k: v[:n].copy() for k, v in b.items()}


def expand(t: int, g: int, placed: int, captured: int) -> dict[str, np.ndarray]:
    """Every (placement, tiger reply) pair of a goat-to-move placement position: arrays ``t g c final value parent``.
    ``parent`` indexes the placement among the empty points in ascending order. ``final`` is 1 when the line ends the game
    (a trap, the exact movement value after the 20th placement, a fifth capture), with ``value`` the goats' result;
    otherwise ``(t, g, c)`` is the goat-to-move position reached with ``placed + 1`` goats placed."""
    lib = _ready()
    b = _buffers(_expand_buf, _CAP, ("t", "g", "c", "final", "value", "parent"))
    n = lib.pl_expand(t, g, placed, captured, b["t"], b["g"], b["c"], b["final"], b["value"], b["parent"], _CAP)
    if n > _CAP:
        raise RuntimeError(f"expansion of {n} entries exceeds {_CAP}")
    return {k: v[:n].copy() for k, v in b.items()}


def reply_mean(t: int, g: int, side: int, placed: int, captured: int) -> float:
    """The mover's mean exact result over its legal moves: the position's value against an opponent playing a uniformly
    random move. Placement positions are searched, movement positions read from the table; -2.0 outside the table."""
    return float(_ready().reply_mean(t, g, side, placed, captured, None))
