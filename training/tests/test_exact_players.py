"""The exact-score and trap players, and the exact-score opponent in the training pool.

Tests on the real score need the movement table and the fitted values directory and skip when either is absent; the pool, the
command line and the random draws run on a stub score and always run."""

from __future__ import annotations

import json
import os
import random

import numpy as np
import pytest

from training import cotrain, exact_score, exact_values
from training.baghchal import encoding, rules
from training.baghchal.environment import BaghChalEnv
from training.baghchal.opponents import RandomOpponent
from training.exact_players import ExactScorePlayer
from training.pools import build_role_pool

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TB_PATH = os.path.join(REPO, "runs", "tablebase", "movement.tb")
VALUES_MANIFEST = os.path.join(REPO, exact_values.DEFAULT_VALUES, exact_values.MANIFEST)
NEEDS_DATA = pytest.mark.skipif(not (os.path.exists(TB_PATH) and os.path.exists(VALUES_MANIFEST)),
                                reason="tablebase or fitted placement values absent")
TERMINAL = {"goats-win": 1.0, "tigers-win": -1.0, "draw": 0.0}
BASE = ["--algorithm", "ppo", "--seed", "1", "--out", "x"]
EXACT = ["--reward", "competitive", "--potential", "exact"]


class StubScore:
    """A score object with ``mover_scores`` only: the mover's score is a fixed function of the move id."""

    def __init__(self, values=None):
        self.values = values

    def mover_scores(self, state, legal_ids):
        if self.values is not None:
            return np.array([self.values[int(a)] for a in legal_ids], dtype=float)
        return np.array([(int(a) % 7) / 10.0 for a in legal_ids], dtype=float)


@pytest.fixture(scope="module")
def score():
    return exact_score.shared()


def positions(n: int, seed: int, per_game: int = 4) -> list:
    """``n`` distinct live positions from random games, at most ``per_game`` per game."""
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        s = rules.create_initial_state()
        taken = 0
        while s.status == "playing" and taken < per_game and len(out) < n:
            moves = rules.all_legal_moves(s)
            key = (rules.position_signature(s), s.current, s.goats_placed_total, s.goats_captured)
            if key not in seen and rng.random() < 0.3:
                seen.add(key)
                out.append(s)
                taken += 1
            s = rules.apply_move(s, rng.choice(moves))
    return out


def fifth_capture_state() -> rules.GameState:
    occupancy = [[None] * 5 for _ in range(5)]
    pieces = {}
    for pid, (kind, r, c) in {"tiger-0": ("tiger", 0, 0), "tiger-1": ("tiger", 0, 4), "tiger-2": ("tiger", 4, 0),
                              "tiger-3": ("tiger", 2, 2), "goat-0": ("goat", 2, 3), "goat-1": ("goat", 3, 0),
                              "goat-2": ("goat", 3, 1), "goat-3": ("goat", 1, 4), "goat-4": ("goat", 4, 3)}.items():
        pieces[pid] = (kind, r, c)
        occupancy[r][c] = pid
    return rules.GameState(occupancy=occupancy, pieces=pieces, current="tiger", phase="placement", goats_placed_total=9,
                           goats_captured=4, status="playing", move_number=18)


def experiment_values(score, state, legal) -> np.ndarray:
    """The experiment's mover values: the sign times the outcome of a finished child or the score of a live one."""
    sign = 1.0 if state.current == "goat" else -1.0
    after = [encoding.apply_encoded_action(state, int(a)) for a in legal]
    return np.array([sign * (TERMINAL[s.status] if s.status != "playing" else score(s)) for s in after])


@NEEDS_DATA
def test_the_mover_scores_are_the_experiments_values(score):
    for state in positions(10, 3):
        legal = encoding.get_legal_action_ids(state)
        assert np.array_equal(score.mover_scores(state, legal), experiment_values(score, state, legal))


@NEEDS_DATA
def test_greedy_plays_the_best_score(score):
    player = ExactScorePlayer(score, epsilon=0.0)
    rng = np.random.default_rng(5)
    for state in positions(12, 4):
        legal = encoding.get_legal_action_ids(state)
        values = experiment_values(score, state, legal)
        action = player.act(state, legal, rng)
        assert action in legal and values[legal.index(action)] >= values.max() - 1e-12


@NEEDS_DATA
def test_greedy_takes_an_immediate_win(score):
    state = fifth_capture_state()
    legal = encoding.get_legal_action_ids(state)
    wins = {a for a in legal if encoding.apply_encoded_action(state, a).status == "tigers-win"}
    assert wins
    player = ExactScorePlayer(score, epsilon=0.0)
    rng = np.random.default_rng(0)
    assert {player.act(state, legal, rng) for _ in range(20)} <= wins


@NEEDS_DATA
def test_trap_keeps_the_best_class_and_narrows_replies(score):
    player = ExactScorePlayer(score, epsilon=0.0, mode="trap")
    rng = np.random.default_rng(6)
    checked = 0
    for state in positions(12, 5):
        legal = encoding.get_legal_action_ids(state)
        values = score.mover_scores(state, legal)
        cls = (values > 0.45).astype(int) - (values < -0.45).astype(int)
        best = [i for i in range(len(legal)) if cls[i] == cls.max()]
        widths = {}
        for i in best:
            child = encoding.apply_encoded_action(state, legal[i])
            if child.status != "playing":
                widths[i] = -1
                continue
            replies = encoding.get_legal_action_ids(child)
            reply_values = score.mover_scores(child, replies)
            reply_class = (reply_values > 0.45).astype(int) - (reply_values < -0.45).astype(int)
            widths[i] = int((reply_class == reply_class.max()).sum())
        action = player.act(state, legal, rng)
        chosen = legal.index(action)
        assert chosen in best and widths[chosen] == min(widths.values())
        checked += len(best) > 1
    assert checked


def test_a_draw_of_the_generator_is_made_in_a_fixed_order():
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    greedy = ExactScorePlayer(StubScore(), epsilon=0.0)
    values = StubScore().mover_scores(state, legal)
    best = np.flatnonzero(values >= values.max() - 1e-12)
    rng, mirror = np.random.default_rng(11), np.random.default_rng(11)
    action = greedy.act(state, legal, rng)
    mirror.random()
    assert action == legal[int(best[int(mirror.integers(len(best)))])]
    assert rng.bit_generator.state == mirror.bit_generator.state
    explore = ExactScorePlayer(StubScore(), epsilon=1.0)
    rng, mirror = np.random.default_rng(12), np.random.default_rng(12)
    action = explore.act(state, legal, rng)
    mirror.random()
    assert action == legal[int(mirror.integers(len(legal)))]
    assert rng.bit_generator.state == mirror.bit_generator.state


def test_a_draw_of_the_generator_in_trap_mode_is_made_in_a_fixed_order():
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    stub = StubScore()
    values = stub.mover_scores(state, legal)
    cls = (values > 0.45).astype(int) - (values < -0.45).astype(int)
    best = [i for i in range(len(legal)) if cls[i] == cls.max()]
    assert 1 < len(best) < len(legal)
    widths = []
    for i in best:
        child = encoding.apply_encoded_action(state, legal[i])
        reply_values = stub.mover_scores(child, encoding.get_legal_action_ids(child))
        reply_class = (reply_values > 0.45).astype(int) - (reply_values < -0.45).astype(int)
        widths.append(float((reply_class == reply_class.max()).sum()))
    player = ExactScorePlayer(stub, epsilon=0.0, mode="trap")
    for seed in range(5):
        rng, mirror = np.random.default_rng(seed), np.random.default_rng(seed)
        action = player.act(state, legal, rng)
        mirror.random()                                     # the epsilon draw
        noisy = np.array(widths) + 0.5 * mirror.random(len(best))
        assert action == legal[best[int(np.argmin(noisy))]]
        assert rng.bit_generator.state == mirror.bit_generator.state


class CountingPlayer(ExactScorePlayer):
    """An exact-score player that records each call: the generator it was given, the legal ids and its answer."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []

    def act(self, state, legal_ids, rng):
        action = super().act(state, legal_ids, rng)
        self.calls.append((rng, list(legal_ids), action))
        return action


@pytest.mark.parametrize("role", ["goat", "tiger"])
def test_episodes_against_the_exact_opponent_in_the_environment(role):
    exact = CountingPlayer(StubScore(), epsilon=0.3)
    pool = build_role_pool(RandomOpponent(), [], np.random.default_rng(3), exact=exact, exact_weight=0.9)
    env = BaghChalEnv(agent_role=role, opponent=pool, max_plies=40)
    agent_rng = np.random.default_rng(4)
    for episode in range(6):
        env.reset(seed=episode)
        done = False
        while not done:
            legal = encoding.get_legal_action_ids(env._state)
            _, _, terminated, truncated, _ = env.step(legal[int(agent_rng.integers(len(legal)))])
            done = terminated or truncated
    assert exact.calls
    for rng, legal, action in exact.calls:
        assert isinstance(rng, np.random.Generator) and action in legal


def test_epsilon_one_is_uniform():
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    player = ExactScorePlayer(StubScore(), epsilon=1.0)
    rng = np.random.default_rng(7)
    counts = np.zeros(len(legal))
    for _ in range(4000):
        counts[legal.index(player.act(state, legal, rng))] += 1
    expected = 4000 / len(legal)
    chi_square = float(((counts - expected) ** 2 / expected).sum())
    assert len(legal) == 21 and chi_square < 37.57      # the 1% critical value with 20 degrees of freedom


def test_the_mode_and_epsilon_are_checked():
    with pytest.raises(ValueError):
        ExactScorePlayer(StubScore(), mode="nonsense")
    with pytest.raises(ValueError):
        ExactScorePlayer(StubScore(), epsilon=1.5)


def entries_of(pool):
    return [(type(o).__name__, round(float(w), 12)) for o, w in zip(pool.opponents, pool.weights)]


def test_pool_gives_the_exact_opponent_its_share():
    exact = ExactScorePlayer(StubScore())
    pool = build_role_pool(RandomOpponent(), [], np.random.default_rng(0), exact=exact, exact_weight=0.25)
    assert pool.opponents[-1] is exact and pool.weights[-1] == pytest.approx(0.25)
    assert pool.weights[0] == pytest.approx(0.5 * 0.75 / 0.7) and pool.weights.sum() == pytest.approx(1.0)
    both = build_role_pool(RandomOpponent(), [], np.random.default_rng(0), anchors=[RandomOpponent()], anchor_weight=0.25,
                           exact=exact, exact_weight=0.25)
    assert both.weights[-1] == pytest.approx(0.25) and both.weights[-2] == pytest.approx(0.25)
    assert both.weights[0] == pytest.approx(0.5 * 0.5 / 0.7)
    with pytest.raises(ValueError):
        build_role_pool(RandomOpponent(), [], np.random.default_rng(0), anchors=[RandomOpponent()], anchor_weight=0.5,
                        exact=exact, exact_weight=0.5)


def test_pool_without_exact_is_unchanged():
    latest, snaps, anchor = RandomOpponent(), [RandomOpponent(), RandomOpponent()], RandomOpponent()
    for anchors, anchor_weight in (((), 0.0), ((anchor,), 0.4)):
        rng, reference = np.random.default_rng(9), np.random.default_rng(9)
        pool = build_role_pool(latest, snaps, rng, (0.5, 0.3, 0.2), anchors, anchor_weight)
        base = [0.5, 0.15, 0.15, 0.2]
        if anchors:
            base = [w * (1.0 - 0.4) / sum(base) for w in base] + [0.4]
        assert [float(w) for w in pool.weights] == pytest.approx(base) and len(pool.opponents) == len(base)
        reference.choice(len(base), p=np.array(base) / np.sum(base))
        assert rng.bit_generator.state == reference.bit_generator.state
        # no exact opponent given: a weight alone changes nothing
        same = build_role_pool(latest, snaps, np.random.default_rng(9), (0.5, 0.3, 0.2), anchors, anchor_weight, exact_weight=0.5)
        assert entries_of(same) == entries_of(pool)


def test_the_flags_default_to_off():
    args = cotrain.parse_args(BASE)
    assert (args.exact_opponent_weight, args.exact_opponent_epsilon, args.exact_opponent_mode) == (0.0, 0.1, "greedy")
    args = cotrain.parse_args(BASE + EXACT + ["--exact-opponent-weight", "0.25", "--exact-opponent-mode", "trap",
                                              "--exact-opponent-epsilon", "0.2"])
    assert (args.exact_opponent_weight, args.exact_opponent_epsilon, args.exact_opponent_mode) == (0.25, 0.2, "trap")


def test_the_exact_opponent_needs_the_exact_potential_and_a_weight_below_one():
    with pytest.raises(SystemExit):
        cotrain.parse_args(BASE + ["--exact-opponent-weight", "0.25"])
    with pytest.raises(SystemExit):
        cotrain.parse_args(BASE + ["--reward", "competitive", "--exact-opponent-weight", "0.25"])
    for weight in ("-0.1", "1.0", "1.5", "nan"):
        with pytest.raises(SystemExit):
            cotrain.parse_args(BASE + EXACT + ["--exact-opponent-weight", weight])
    for epsilon in ("-0.1", "1.5"):
        with pytest.raises(SystemExit):
            cotrain.parse_args(BASE + EXACT + ["--exact-opponent-weight", "0.25", "--exact-opponent-epsilon", epsilon])
    with pytest.raises(SystemExit):
        cotrain.parse_args(BASE + EXACT + ["--exact-opponent-weight", "0.6", "--anchor-depths", "1", "--anchor-weight", "0.5"])
    assert cotrain.parse_args(BASE + EXACT + ["--exact-opponent-weight", "0.25"]).exact_opponent_weight == 0.25


def test_the_manifest_command_line_lists_the_exact_opponent_only_when_used():
    default = cotrain.cli_record(cotrain.parse_args(BASE))
    assert not [k for k in default if k.startswith("exact_opponent")]
    with_potential = cotrain.cli_record(cotrain.parse_args(BASE + EXACT))
    assert not [k for k in with_potential if k.startswith("exact_opponent")]
    used = cotrain.cli_record(cotrain.parse_args(BASE + EXACT + ["--exact-opponent-weight", "0.25", "--exact-opponent-mode", "trap"]))
    assert (used["exact_opponent_weight"], used["exact_opponent_epsilon"], used["exact_opponent_mode"]) == (0.25, 0.1, "trap")


def run_cotrain(tmp_path, *extra):
    out = str(tmp_path / "arm" / "ppo" / "seed1")
    cotrain.main(["--algorithm", "ppo", "--seed", "1", "--reward", "competitive", "--steps-per-role", "64", "--phase-steps", "64",
                  "--horizon", "32", "--probe-games", "0", "--out", out, *extra])
    with open(os.path.join(out, "manifest.json")) as f:
        manifest = json.load(f)
    with open(os.path.join(out, "events.jsonl")) as f:
        events = [json.loads(line) for line in f]
    return manifest, events


def test_default_manifests_carry_no_exact_opponent(tmp_path):
    manifest, events = run_cotrain(tmp_path)
    assert "exact_opponent" not in manifest and not [k for k in manifest["cli"] if k.startswith("exact_opponent")]
    assert {e["pool_size"] for e in events if e["type"] == "phase"} == {2}      # the other learner and random play (no snapshot yet)


@NEEDS_DATA
def test_a_run_with_the_exact_opponent_records_it_and_builds_its_pool(tmp_path):
    manifest, events = run_cotrain(tmp_path, "--potential", "exact", "--exact-opponent-weight", "0.25", "--exact-opponent-epsilon",
                                   "0.2", "--exact-opponent-mode", "trap")
    assert manifest["exact_opponent"] == {"weight": 0.25, "epsilon": 0.2, "mode": "trap"}
    assert manifest["cli"]["exact_opponent_weight"] == 0.25
    assert {e["pool_size"] for e in events if e["type"] == "phase"} == {3}      # and the exact opponent
    manifest, _ = run_cotrain(tmp_path / "plain", "--potential", "exact")
    assert "exact_opponent" not in manifest
