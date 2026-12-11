"""ctypes bindings to the C++ engine and alpha-beta in ``native/baghchal.cpp``.

The shared library is (re)built with g++ on first import when missing or older
than the source; the build is atomic so concurrent processes are safe. The C++
rules mirror ``training/baghchal/rules.py`` and are differential-tested against
it (``training/tests/test_native.py``).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile

import numpy as np

from .baghchal import rules

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "native")
_SRC = os.path.join(_ROOT, "baghchal.cpp")
_LIB = os.path.join(_ROOT, "libbaghchal.so")


def _build() -> None:
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=_ROOT)
    os.close(fd)
    try:
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-o", tmp, _SRC],
            check=True, capture_output=True, text=True,
        )
        os.replace(tmp, _LIB)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load() -> ctypes.CDLL:
    if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(_SRC):
        _build()
    lib = ctypes.CDLL(_LIB)
    i8p, i32p = ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32)
    lib.bc_legal.argtypes = [i8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p]
    lib.bc_legal.restype = ctypes.c_int
    lib.bc_apply.argtypes = [i8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i8p, i32p]
    lib.bc_apply.restype = ctypes.c_int
    lib.bc_alphabeta.argtypes = [
        i8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.bc_alphabeta.restype = ctypes.c_int
    return lib


_lib = _load()


def _pack(state: rules.GameState):
    occ = np.zeros(25, dtype=np.int8)
    for r in range(5):
        for c in range(5):
            pid = state.occupancy[r][c]
            if pid is not None:
                occ[r * 5 + c] = 1 if state.pieces[pid][0] == "tiger" else 2
    side = 1 if state.current == "tiger" else 0
    return occ, side, state.goats_placed_total, state.goats_captured


def _ptr(a: np.ndarray, ctype):
    return a.ctypes.data_as(ctypes.POINTER(ctype))


def legal_actions(state: rules.GameState) -> list[int]:
    """Legal action ids (sorted); empty for a finished game, like the Python engine."""
    if state.status != "playing":
        return []
    occ, side, placed, captured = _pack(state)
    out = np.zeros(700, dtype=np.int32)
    n = _lib.bc_legal(_ptr(occ, ctypes.c_int8), side, placed, captured, _ptr(out, ctypes.c_int32))
    return out[:n].tolist()


def apply(state: rules.GameState, action: int):
    """Returns (occupancy[25], side, placed, captured, status) after ``action``."""
    occ, side, placed, captured = _pack(state)
    occ_out = np.zeros(25, dtype=np.int8)
    meta = np.zeros(3, dtype=np.int32)
    status = _lib.bc_apply(_ptr(occ, ctypes.c_int8), side, placed, captured, int(action),
                           _ptr(occ_out, ctypes.c_int8), _ptr(meta, ctypes.c_int32))
    return occ_out, int(meta[0]), int(meta[1]), int(meta[2]), int(status)


def alphabeta_value(state: rules.GameState, depth: int, seed: int = 0) -> float:
    """Value of ``state`` for the side to move by fixed-depth alpha-beta (the score the search assigns to its best
    move; wins are ``100000 - ply``, draws 0, other positions the static evaluation)."""
    occ, side, placed, captured = _pack(state)
    score = ctypes.c_double()
    nodes = ctypes.c_uint64()
    _lib.bc_alphabeta(_ptr(occ, ctypes.c_int8), side, placed, captured, int(depth),
                      ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF), ctypes.byref(score), ctypes.byref(nodes))
    return float(score.value)


def alphabeta_action(state: rules.GameState, depth: int, seed: int = 0) -> int:
    """Best action by fixed-depth alpha-beta (depth in plies); equal-scoring moves are
    tie-broken uniformly at random from ``seed``. Returns -1 when there is no legal action."""
    occ, side, placed, captured = _pack(state)
    score = ctypes.c_double()
    nodes = ctypes.c_uint64()
    return int(_lib.bc_alphabeta(_ptr(occ, ctypes.c_int8), side, placed, captured, int(depth),
                                 ctypes.c_uint64(seed & 0xFFFFFFFFFFFFFFFF), ctypes.byref(score), ctypes.byref(nodes)))
