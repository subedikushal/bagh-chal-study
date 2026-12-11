"""The safety check's counters, the safe random goat, the repetition-aware opponent, the placement-phase endings of the
exact analysis, the shared position set and the table's distance statistics."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from training import native
from training.baghchal import encoding, rules, safe_mask
from training.evaluation.anchors import AlphaBetaPlayer, RepetitionAwarePlayer, make_anchor
from training.evaluation.play import play_game
from training.evaluation.players import GreedyPolicy, RandomPlayer, SafeRandomPlayer

TB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "runs", "tablebase", "movement.tb")
needs_table = pytest.mark.skipif(not os.path.exists(TB_PATH), reason="tablebase not built")


def _hanging_net() -> torch.nn.Module:
    net = torch.nn.Linear(54, 650)
    with torch.no_grad():
        net.weight.zero_()
        net.bias.zero_()
        net.bias[1] = 50.0            # placing at (0,1), next to a corner tiger, hangs the goat
    return net


def test_the_check_counts_what_it_overrides():
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    g = GreedyPolicy(_hanging_net(), "goat", goat_mask="tactical")
    choice = g.act(s, legal, np.random.default_rng(0))
    assert choice != 1 and safe_mask.is_safe_goat_action(s, choice)
    assert g.check == {"decisions": 1, "overridden": 1, "no_safe": 0}
    plain = GreedyPolicy(_hanging_net(), "goat")
    plain.act(s, legal, np.random.default_rng(0))
    assert not plain.check                     # no mask, nothing counted


def test_the_check_chooses_as_before_the_counters():
    """The greedy move under the check is the argmax over the safe moves, ties to the lowest id, as the mask gives it."""
    torch.manual_seed(3)
    net = torch.nn.Linear(54, 650)
    rng = np.random.default_rng(0)
    for seed in range(30):
        r = play_game(RandomPlayer(), RandomPlayer(), seed=seed, max_plies=60, trace=True)
        for mover, state, _ in r.trace:
            if mover != "goat":
                continue
            legal = encoding.get_legal_action_ids(state)
            mask = np.zeros(encoding.ACTION_COUNT, dtype=np.int8)
            mask[legal] = 1
            allowed = safe_mask.goat_mask(state, mask, "tactical")
            ids = [a for a in legal if allowed[a]]
            with torch.no_grad():
                logits = net(torch.from_numpy(encoding.encode_state(state)).unsqueeze(0))[0].double().numpy()
            expected = ids[int(np.argmax(logits[ids]))]
            assert GreedyPolicy(net, "goat", goat_mask="tactical").act(state, legal, rng) == expected


def test_safe_random_goat_never_hangs_a_goat_when_it_need_not():
    p = SafeRandomPlayer()
    for seed in range(20):
        r = play_game(p, RandomPlayer(), seed=seed, max_plies=80, trace=True)
        for mover, state, action in r.trace[4:]:         # after the random opening
            if mover == "goat":
                legal = encoding.get_legal_action_ids(state)
                if any(safe_mask.is_safe_goat_action(state, a) for a in legal):
                    assert safe_mask.is_safe_goat_action(state, action)
    assert p.check["decisions"] > 0


def test_repetition_aware_player_matches_alpha_beta_without_history():
    """With no earlier position to avoid, every move keeps its alpha-beta value: the chosen move is worth what the
    ladder program's search says the position is worth (wins may differ by one ply of distance)."""
    p = RepetitionAwarePlayer(3)
    rng = np.random.default_rng(0)
    for seed in range(6):
        r = play_game(RandomPlayer(), RandomPlayer(), seed=seed, max_plies=50, trace=True)
        for _, state, _ in r.trace[10::7]:
            p.new_game()
            legal = encoding.get_legal_action_ids(state)
            a = p.act(state, legal, rng)
            child = encoding.apply_encoded_action(state, a)
            if child.status == "playing" and encoding.get_legal_action_ids(child):
                v = -native.alphabeta_value(child, 2, 1)
                assert abs(v - native.alphabeta_value(state, 3, 1)) <= 1


def test_repetition_aware_tiger_avoids_returning_and_resets_per_game():
    tiger = make_anchor("ab4r")
    assert isinstance(tiger, RepetitionAwarePlayer)
    goat = AlphaBetaPlayer(2)
    r = play_game(goat, tiger, seed=5, max_plies=300)
    first = tiger.counts["decisions"]
    assert first > 0 and tiger.counts["repeated"] <= first
    play_game(goat, tiger, seed=6, max_plies=300)
    assert tiger.counts["decisions"] > first and len(tiger.seen) > 0
    tiger.new_game()
    assert not tiger.seen
    assert r.end in ("win", "repetition", "cap", "stall")


def test_state_from_masks_inverts_masks():
    from training.tablebase import masks, state_from_masks

    r = play_game(RandomPlayer(), RandomPlayer(), seed=11, max_plies=200, trace=True)
    for _, state, _ in r.trace:
        if state.phase == "movement":
            t, g, side = masks(state)
            back = state_from_masks(t, g, side, state.goats_captured)
            assert rules.position_signature(back) == rules.position_signature(state)
            assert (encoding.encode_state(back) == encoding.encode_state(state)).all()
            assert encoding.get_legal_action_ids(back) == encoding.get_legal_action_ids(state)


def test_layer_bounds_cover_the_table():
    from training.tablebase import layer_bounds

    b = layer_bounds()
    assert b[0][0] == 0 and all(b[i][1] == b[i + 1][0] for i in range(4))
    assert b[-1][1] == 705_743_500


@needs_table
def test_placement_endings_are_counted_by_result():
    from training.evaluation import exact
    from training.tablebase import Tablebase

    tb = Tablebase(TB_PATH)
    rs = [play_game(RandomPlayer(), AlphaBetaPlayer(2), seed=s, max_plies=300, trace=True) for s in range(30)]
    m = exact.analyze(rs, "goat", tb)
    ended = sum(r.phase2_entry_ply is None for r in rs)
    assert sum(m["placement_end_counts"].values()) == ended > 0
    assert m["placement_end_counts"].get("loss", 0) == sum(r.phase2_entry_ply is None and r.winner == "tiger" for r in rs)


