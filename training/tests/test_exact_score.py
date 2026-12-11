"""The exact score: tablebase sign, symmetry, bounds, the taught set, the cache and the reward built on it.

Every test except the missing-values one needs the movement table and the fitted values directory, and skips when either is absent."""

from __future__ import annotations

import os
import random

import numpy as np
import pytest

from training import exact_score, exact_values, placement
from training.baghchal import encoding, rules
from training.baghchal.reward import CompetitiveReward, placement_rescue_reward
from training.baghchal.symmetry import transform_state

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TB_PATH = os.path.join(REPO, "runs", "tablebase", "movement.tb")
VALUES_MANIFEST = os.path.join(REPO, exact_values.DEFAULT_VALUES, exact_values.MANIFEST)
STANDALONE = {"test_missing_values_fail_fast"}


def require_data() -> None:
    if not os.path.exists(TB_PATH):
        pytest.skip("tablebase not built")
    if not os.path.exists(VALUES_MANIFEST):
        pytest.skip("placement values not fitted")


@pytest.fixture(autouse=True)
def needs_data(request):
    if request.node.name not in STANDALONE:
        require_data()


@pytest.fixture(scope="module")
def score():
    require_data()
    return exact_score.shared()


def sampled_states(n: int, seed: int, keep=lambda s: True, per_game: int = 6) -> list:
    """``n`` distinct live positions met in random play for which ``keep(state)`` holds, at most ``per_game`` from one game."""
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        s = rules.create_initial_state()
        taken = 0
        while s.status == "playing" and taken < per_game and len(out) < n:
            moves = rules.all_legal_moves(s)
            if not moves:
                break
            key = (rules.position_signature(s), s.current, s.goats_placed_total, s.goats_captured)
            if keep(s) and key not in seen and rng.random() < 0.25:
                seen.add(key)
                out.append(s)
                taken += 1
            s = rules.apply_move(s, rng.choice(moves))
    return out


def legal_mask(state) -> np.ndarray:
    return encoding.get_legal_action_mask(state).astype(bool)


def test_movement_score_has_the_tablebase_sign(score):
    for s in sampled_states(300, 1, lambda s: s.phase == "movement"):
        t, g = placement.masks(s)
        side = 1 if s.current == "tiger" else 0
        raw = placement.movement_raw(t, g, side)
        assert raw >= 0
        value = score(s)
        if raw == 0:
            assert abs(value) < 0.2
            continue
        goats_win = (not raw & 1) == (side == 0)
        assert (value > 0) == goats_win
        assert abs(value) == pytest.approx(0.9 * (1.0 - 0.1 * (raw >> 1) / 140.0))


def test_a_faster_win_scores_higher(score):
    seen = {}
    for s in sampled_states(300, 2, lambda s: s.phase == "movement"):
        t, g = placement.masks(s)
        side = 1 if s.current == "tiger" else 0
        raw = placement.movement_raw(t, g, side)
        if raw > 0:
            seen[raw >> 1] = max(seen.get(raw >> 1, 0.0), abs(score(s)))
    dtms = sorted(seen)
    assert len(dtms) > 3
    assert all(seen[a] > seen[b] for a, b in zip(dtms, dtms[1:]))


def test_late_placement_score_is_symmetric(score):
    states = sampled_states(12, 3, lambda s: s.phase == "placement" and s.goats_placed_total >= exact_values.EXACT_FROM,
                            per_game=2)
    for s in states:
        for k in range(8):
            assert score(transform_state(s, k)) == pytest.approx(score(s), abs=1e-6)


def test_early_placement_score_needs_only_the_networks(score):
    s = rules.create_initial_state()
    assert -1 < score(s) < 1
    assert score(s) == pytest.approx(score.scale * score.exact_part(s)[0] + score.tie_weight * score.heuristic(s))


def test_live_scores_stay_below_a_finished_win(score):
    for s in sampled_states(2000, 4, per_game=12):
        assert abs(score(s)) < 1.0
    assert score(_finished("goats-win")) == 1.0
    assert score(_finished("tigers-win")) == -1.0
    assert score(_finished("draw")) == 0.0


def _finished(status: str):
    s = rules.create_initial_state()
    s.status = status
    return s


def test_best_set_is_legal_nonempty_and_keeps_the_best_result(score):
    early = sampled_states(200, 5, lambda s: s.phase == "placement" and s.goats_placed_total < exact_values.EXACT_FROM, per_game=4)
    late = sampled_states(150, 8, lambda s: s.phase == "placement" and s.goats_placed_total >= exact_values.EXACT_FROM, per_game=4)
    movement = sampled_states(150, 9, lambda s: s.phase == "movement", per_game=4)
    for s in early + late + movement:
        legal = legal_mask(s)
        ids = np.flatnonzero(legal)
        taught = score.best_set(s, legal)
        assert taught.any() and not (taught & ~legal).any()
        scores = score.mover_scores(s, ids)
        assert taught[ids[scores.argmax()]]
        sign = 1 if s.current == "goat" else -1
        classes = {int(a): sign * score.result_class(encoding.apply_encoded_action(s, int(a))) for a in ids}
        best = max(classes.values())
        assert all(classes[int(a)] == best for a in np.flatnonzero(taught))


def test_a_fifth_capture_is_taught_to_the_tiger(score):
    occupancy = [[None] * 5 for _ in range(5)]
    pieces = {}
    for pid, (kind, r, c) in {"tiger-0": ("tiger", 0, 0), "tiger-1": ("tiger", 0, 4), "tiger-2": ("tiger", 4, 0),
                              "tiger-3": ("tiger", 2, 2), "goat-0": ("goat", 2, 3), "goat-1": ("goat", 3, 0),
                              "goat-2": ("goat", 3, 1), "goat-3": ("goat", 1, 4), "goat-4": ("goat", 4, 3)}.items():
        pieces[pid] = (kind, r, c)
        occupancy[r][c] = pid
    state = rules.GameState(occupancy=occupancy, pieces=pieces, current="tiger", phase="placement", goats_placed_total=9,
                            goats_captured=4, status="playing", move_number=18)
    legal = legal_mask(state)
    wins = [int(a) for a in np.flatnonzero(legal) if encoding.apply_encoded_action(state, int(a)).status == "tigers-win"]
    assert wins
    taught = score.best_set(state, legal)
    assert set(wins) <= {int(a) for a in np.flatnonzero(taught)}
    assert all(score.result_class(encoding.apply_encoded_action(state, int(a))) == -1 for a in np.flatnonzero(taught))


def test_a_trapping_placement_is_taught_to_the_goat(score):
    occupancy = [[None] * 5 for _ in range(5)]
    pieces = {}
    tigers = {"tiger-0": (0, 0), "tiger-1": (0, 4), "tiger-2": (4, 0), "tiger-3": (4, 4)}
    goats = [(0, 1), (1, 0), (0, 3), (1, 4), (1, 3), (3, 0), (3, 1), (4, 1), (3, 4), (3, 3), (4, 3), (0, 2), (2, 0),
             (2, 4), (4, 2), (2, 2), (2, 1), (2, 3)]
    for pid, (r, c) in tigers.items():
        pieces[pid] = ("tiger", r, c)
        occupancy[r][c] = pid
    for i, (r, c) in enumerate(goats):
        pieces[f"goat-{i}"] = ("goat", r, c)
        occupancy[r][c] = f"goat-{i}"
    state = rules.GameState(occupancy=occupancy, pieces=pieces, current="goat", phase="placement", goats_placed_total=18,
                            goats_captured=0, status="playing", move_number=36)
    legal = legal_mask(state)
    wins = [int(a) for a in np.flatnonzero(legal) if encoding.apply_encoded_action(state, int(a)).status == "goats-win"]
    assert len(wins) == 1
    taught = score.best_set(state, legal)
    assert set(wins) <= {int(a) for a in np.flatnonzero(taught)}
    assert all(score.result_class(encoding.apply_encoded_action(state, int(a))) == 1 for a in np.flatnonzero(taught))


def test_cache_clears_past_the_limit(score, monkeypatch):
    monkeypatch.setattr(exact_score, "CACHE_LIMIT", 10)
    fresh = exact_score.ExactScore()
    for s in sampled_states(50, 6, per_game=10):
        fresh(s)
        assert len(fresh._cache) <= 10
        fresh.result_class(s)
        assert len(fresh._classes) <= 10


def test_exact_reward_has_no_placement_adjustment(score):
    reward = exact_score.ExactReward("goat")
    competitive = CompetitiveReward("goat")
    for before in sampled_states(400, 7, lambda s: s.current == "goat" and s.phase == "placement", per_game=8):
        for a in np.flatnonzero(legal_mask(before)):
            agent = encoding.apply_encoded_action(before, int(a))
            if agent.status != "playing" or placement_rescue_reward(before, agent) == 0:
                continue
            replies = encoding.get_legal_action_ids(agent)
            final = encoding.apply_encoded_action(agent, replies[0])
            expected = (reward.terminal(final) if final.status != "playing" else 0.0)
            expected += reward.gamma * reward.potential(final) - reward.potential(before)
            assert reward.step_reward(before, agent, final, int(a)) == pytest.approx(expected)
            assert competitive.step_reward(before, agent, final, int(a)) != pytest.approx(
                super(CompetitiveReward, competitive).step_reward(before, agent, final, int(a)))
            return
    pytest.fail("no placement with a rescue adjustment was sampled")


def test_exact_reward_potential_is_signed_by_role_and_zero_at_the_end(score):
    goat, tiger = exact_score.ExactReward("goat"), exact_score.ExactReward("tiger")
    s = rules.create_initial_state()
    assert goat.potential(s) == score(s) and tiger.potential(s) == -score(s)
    assert goat.potential(_finished("goats-win")) == 0.0 and tiger.potential(_finished("tigers-win")) == 0.0


def test_signature_names_the_values_and_the_weights(score):
    sig = score.signature()
    assert sig["values_sha256"] == exact_values.sha256_file(VALUES_MANIFEST)
    assert (sig["scale"], sig["tie_weight"], sig["dtm_weight"], sig["reply"]) == (0.9, 0.1, 0.1, 0.1)


def test_missing_values_fail_fast(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        exact_score.ExactScore(values=str(tmp_path))


def test_shared_returns_one_instance_per_path(score):
    assert exact_score.shared() is score
    assert exact_score.shared(exact_values.DEFAULT_VALUES) is score
