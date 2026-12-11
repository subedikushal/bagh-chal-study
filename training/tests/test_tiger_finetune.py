"""Unit tests for training.tiger_finetune."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from training.algorithms import common
from training.baghchal import encoding, rules
from training.tiger_finetune import (
    ACT,
    TIGER_OPPONENTS,
    Settings,
    check_opponents,
    creates_tiger_fork,
    run,
    sha256_file,
    state_weights,
    tiger_allowed,
    tiger_flags,
    tiger_labels,
)


def _board_state(tigers, goats, *, current="tiger", phase="placement", placed=None, captured=0):
    occ = [[None] * 5 for _ in range(5)]
    pieces = {}
    for i, (r, c) in enumerate(tigers):
        pid = f"tiger-{i}"
        pieces[pid] = ("tiger", r, c)
        occ[r][c] = pid
    for i, (r, c) in enumerate(goats):
        pid = f"goat-{i}"
        pieces[pid] = ("goat", r, c)
        occ[r][c] = pid
    return rules.GameState(
        occupancy=occ,
        pieces=pieces,
        current=current,
        phase=phase,
        goats_placed_total=len(goats) + captured if placed is None else placed,
        goats_captured=captured,
        status="playing",
        move_number=0,
    )


def test_check_opponents_rejects_anchors():
    check_opponents(TIGER_OPPONENTS)
    for bad in ("ab1", "ab2", "ab6", "ab5r", "unknown"):
        with pytest.raises(ValueError):
            check_opponents([bad])


def test_tiger_allowed_rejects_trap_capture():
    legal = np.zeros(ACT, dtype=bool)
    legal[[30, 31, 32]] = True
    classes = np.zeros(ACT, dtype=int)
    classes[30] = 1   # trap capture loses
    classes[31] = 0   # safe draw
    classes[32] = 0   # safe draw
    captures = np.zeros(ACT, dtype=bool)
    captures[30] = True
    forks = np.zeros(ACT, dtype=bool)
    scores = np.zeros(ACT)
    scores[30] = -0.8
    scores[31] = 0.05
    scores[32] = 0.01

    keep, _, allowed, tier, best_cls = tiger_allowed(legal, classes, captures, forks, scores, is_movement=False)
    assert best_cls == 0
    assert tier == 2
    assert not keep[30] and keep[31] and keep[32]
    assert not allowed[30] and allowed[31] and not allowed[32]


def test_tiger_allowed_tightens_dtm_in_winning_movement():
    legal = np.zeros(ACT, dtype=bool)
    legal[[40, 41, 42]] = True
    classes = np.zeros(ACT, dtype=int)
    classes[[40, 41]] = -1   # both tiger wins
    classes[42] = 0          # draw
    captures = np.zeros(ACT, dtype=bool)
    forks = np.zeros(ACT, dtype=bool)
    scores = np.zeros(ACT)
    scores[40] = 0.8950   # faster DTM
    scores[41] = 0.8900   # slower DTM (within 0.02, outside win_margin=0.0005)
    scores[42] = 0.0

    # Movement phase: strictly minimal DTM (only 40)
    keep, _, allowed, tier, best_cls = tiger_allowed(legal, classes, captures, forks, scores, is_movement=True)
    assert best_cls == -1 and tier == 0
    assert keep[40] and keep[41] and not keep[42]
    assert allowed[40] and not allowed[41]

    # Placement phase: standard 0.02 margin keeps both winning moves
    _, _, allowed_p, tier_p, _ = tiger_allowed(legal, classes, captures, forks, scores, is_movement=False)
    assert tier_p == 2
    assert allowed_p[40] and allowed_p[41]


def test_tiger_allowed_prefers_fork_in_draw_when_no_capture():
    legal = np.zeros(ACT, dtype=bool)
    legal[[50, 51]] = True
    classes = np.zeros(ACT, dtype=int)   # both draw (0)
    captures = np.zeros(ACT, dtype=bool)
    forks = np.zeros(ACT, dtype=bool)
    forks[51] = True
    scores = np.zeros(ACT)
    scores[50] = 0.05
    scores[51] = 0.01

    _, fork_keep, allowed, tier, best_cls = tiger_allowed(legal, classes, captures, forks, scores, is_movement=False)
    assert best_cls == 0 and tier == 1
    assert fork_keep[51] and allowed[51] and not allowed[50]

    # If a capture is in C, fork preference does not override it
    captures[50] = True
    _, _, allowed2, tier2, _ = tiger_allowed(legal, classes, captures, forks, scores, is_movement=False)
    assert tier2 == 2 and allowed2[50] and not allowed2[51]


def test_creates_tiger_fork_on_real_board():
    # Movement phase: tiger moves to C3 (2,2), threatening captures of both B2 (1,1->A1) and D2 (1,3->E1)
    # Goats have only one move, so whichever goat moves, the other remains capturable.
    st = _board_state(
        tigers=[(3, 2), (4, 0), (4, 4), (4, 2)],
        goats=[(1, 1), (1, 3), (0, 2), (2, 0), (2, 4)],
        phase="movement",
        placed=20,
        captured=0,
    )
    move_c4_c3 = encoding.encode_action(rules.Move("move", (3, 2), (2, 2)))
    assert creates_tiger_fork(st, move_c4_c3)
    # Moving away from C3 does not create a fork
    move_c4_b4 = encoding.encode_action(rules.Move("move", (3, 2), (3, 1)))
    assert not creates_tiger_fork(st, move_c4_b4)


def test_state_weights_prioritise_late_traps_and_bad_captures():
    # 4 states: (0) early class drop -> 4x, (1) late class drop -> 8x, (2) winning movement DTM miss -> 4x, (3) ok -> 1x
    a = {
        "obs": np.zeros((4, encoding.OBSERVATION_DIM), dtype=np.float32),
        "legal": np.zeros((4, ACT), dtype=bool),
        "captures": np.zeros((4, ACT), dtype=bool),
        "keep": np.zeros((4, ACT), dtype=bool),
        "fork_keep": np.zeros((4, ACT), dtype=bool),
        "allowed": np.zeros((4, ACT), dtype=bool),
        "best_class": np.array([0, 0, -1, 0]),
        "is_movement": np.array([False, False, True, False]),
        "late_stage": np.array([False, True, True, True]),
        "win_cap5": np.array([False, False, False, False]),
        "has_fork_choice": np.array([False, False, False, False]),
    }
    a["legal"][:, [30, 31]] = True
    # Network always picks argmax=30
    a["keep"][0, 31] = True          # early drop -> miss_weight (4)
    a["allowed"][0, 31] = True
    a["keep"][1, 31] = True          # late drop -> heavy_weight (8)
    a["allowed"][1, 31] = True
    a["keep"][2, [30, 31]] = True    # winning movement: keeps class, misses DTM -> miss_weight (4)
    a["allowed"][2, 31] = True
    a["keep"][3, 30] = True          # ok -> 1
    a["allowed"][3, 30] = True

    class FixedPolicy(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(len(x), ACT)
            out[:, 30] = 5.0
            return out

    s = Settings(algorithm="ppo", seed=104, heavy_weight=8.0, miss_weight=4.0)
    w = state_weights(FixedPolicy(), a, s)
    assert list(w) == [4.0, 8.0, 4.0, 1.0]
    f = tiger_flags(FixedPolicy()(torch.zeros(4, encoding.OBSERVATION_DIM)), a)
    assert list(f["late_outside_c"]) == [False, True, False, False]
    assert list(f["win_dtm_miss"]) == [False, False, True, False]


def test_run_smoke_preserves_goat_and_updates_tiger(tmp_path):
    class FakeScore:
        def result_class(self, state):
            return -1 if state.goats_captured >= 2 else 0

        def mover_scores(self, state, ids):
            return np.linspace(0.0, 0.1, len(ids))

    # Build a tiny source published run directory
    src = tmp_path / "pub" / "ppo" / "seed104"
    (src / "checkpoints").mkdir(parents=True)
    goat_p = src / "checkpoints" / "goat_step100.pt"
    tiger_p = src / "checkpoints" / "tiger_step100.pt"
    common.save_checkpoint(str(goat_p), common.PolicyNet(hidden=16), 100, {"algorithm": "ppo", "role": "goat", "hidden": 16})
    common.save_checkpoint(str(tiger_p), common.PolicyNet(hidden=16), 100, {"algorithm": "ppo", "role": "tiger", "hidden": 16})
    (src / "manifest.json").write_text(json.dumps({"algorithm": "ppo", "seed": 104, "arm": "exact-guided"}))

    out = tmp_path / "out"
    s = Settings(
        algorithm="ppo",
        seed=104,
        runs=str(tmp_path / "pub"),
        out=str(out),
        rounds=1,
        games_per_round=4,
        epochs=2,
        workers=1,
        opponents=("random",),
        opponent_weights=(1.0,),
        opening_plies=(0,),
        max_plies=40,
    )
    manifest = run(s, score_factory=FakeScore, log=lambda *_: None)
    out_dir = out / "ppo" / "seed104"
    assert (out_dir / "manifest.json").exists()
    assert sha256_file(str(out_dir / "checkpoints" / "goat_step100.pt")) == sha256_file(str(goat_p))
    assert manifest["finetune"]["goat_checkpoint"]["unchanged"] is True
    assert manifest["finetune"]["output_checkpoint"]["sha256"] != sha256_file(str(tiger_p))
    assert manifest["finetune"]["state_counts"]["states"] > 0
