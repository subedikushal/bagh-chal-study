"""Invariants of the learners, environment and evaluation that a plausible-looking but wrong implementation would break
(constant replay index, one-step "returns", per-move opponent resampling, truncation treated as terminal, ...). Each
test states the invariant it pins."""

from __future__ import annotations

import numpy as np



# --------------------------------------------------------------------------- #
# n-step returns, GAE, time-limit bootstrapping
# --------------------------------------------------------------------------- #

from training.algorithms.a2c import n_step_returns  # noqa: E402
from training.algorithms.ppo import compute_gae  # noqa: E402

G = 0.99


def test_returns_accumulate_to_terminal():
    """Returns accumulate future rewards: rewards [0,0,0,0,1] give discounted returns that reach back to step 0."""
    r = np.array([0, 0, 0, 0, 1.0])
    term = np.array([0, 0, 0, 0, 1], bool)
    R = n_step_returns(r, term, term.copy(), np.zeros(5), G)
    assert abs(R[0] - G**4) < 1e-9
    assert R[4] == 1.0


def test_time_limit_truncation_bootstraps_value():
    """A time-limit truncation bootstraps from the value estimate; a true terminal does not."""
    r = np.zeros(3)
    term = np.zeros(3, bool)
    ends = np.array([0, 0, 1], bool)
    boot = np.array([0, 0, 0.5])
    R = n_step_returns(r, term, ends, boot, G)
    assert abs(R[2] - G * 0.5) < 1e-9
    assert abs(R[0] - G**3 * 0.5) < 1e-9


def test_rollout_end_bootstraps_without_episode_end():
    """A rollout that stops mid-episode must bootstrap from V(s_T)."""
    r = np.array([0.0, 0.0])
    term = np.zeros(2, bool)
    ends = np.zeros(2, bool)
    boot = np.array([0.0, 2.0])
    R = n_step_returns(r, term, ends, boot, G)
    assert abs(R[1] - G * 2.0) < 1e-9
    assert abs(R[0] - G * G * 2.0) < 1e-9


def test_gae_does_not_leak_across_episodes():
    r = np.array([0, 1.0, 0, 0])
    v = np.zeros(4)
    term = np.array([0, 1, 0, 0], bool)
    ends = np.array([0, 1, 0, 1], bool)
    boot = np.array([0, 0, 0, 2.0])
    A = compute_gae(r, v, term, ends, boot, G, 0.95)
    assert abs(A[1] - 1.0) < 1e-9                       # terminal step: just the reward
    assert abs(A[0] - G * 0.95 * 1.0) < 1e-9            # carries within its episode
    assert abs(A[3] - G * 2.0) < 1e-9                   # truncation bootstraps V(s')
    assert abs(A[2] - G * 0.95 * A[3]) < 1e-9           # nothing leaks from episode 1


# --------------------------------------------------------------------------- #
# capturability predicate, goat masks, truncation reason
# --------------------------------------------------------------------------- #

import random  # noqa: E402
from dataclasses import replace  # noqa: E402

from training.baghchal import encoding, rules, safe_mask  # noqa: E402
from training.baghchal.environment import BaghChalEnv  # noqa: E402
from training.baghchal.opponents import RandomOpponent  # noqa: E402


def _random_states(n: int, seed: int) -> list:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = rules.create_initial_state()
        for _ in range(rng.randint(0, 90)):
            ms = rules.all_legal_moves(s)
            if not ms or s.status != "playing":
                break
            s = rules.apply_move(s, rng.choice(ms))
        if s.status == "playing":
            out.append(s)
    return out


def test_is_goat_capturable_matches_ground_truth():
    """Capturability requires the jump path (alignment along a board line), not merely an adjacent tiger and an empty landing."""
    for s in _random_states(250, 1):
        caps = {m.captured for m in rules.all_legal_moves(replace(s, current="tiger")) if m.kind == "capture"}
        for piece in s.pieces.values():
            if piece[0] == "goat":
                pos = (piece[1], piece[2])
                assert safe_mask.is_goat_capturable(s, pos) == (pos in caps), (pos, s.occupancy)


def test_initial_position_has_no_false_positive_capturable_cells():
    s = rules.create_initial_state()
    for r in range(5):
        for c in range(5):
            if s.occupancy[r][c] is not None:
                continue
            placed = rules.apply_move(s, rules.Move("place", (r, c), (r, c)))
            truth = any(m.kind == "capture" for m in rules.all_legal_moves(placed))
            assert safe_mask.is_goat_capturable(placed, (r, c)) == truth


def test_tactical_mask_excludes_moves_that_hang_a_goat():
    checked = 0
    for s in _random_states(200, 2):
        if s.current != "goat":
            continue
        legal = encoding.get_legal_action_mask(s)
        m = safe_mask.tactical_goat_mask(s, legal)
        assert m.any() and (m <= legal).all()
        clean = set()
        for a in np.flatnonzero(legal):
            nxt = encoding.apply_encoded_action(s, int(a))
            if nxt.status != "playing" or not any(x.kind == "capture" for x in rules.all_legal_moves(nxt)):
                clean.add(int(a))
        if clean:
            assert set(np.flatnonzero(m).tolist()) == clean
            checked += 1
        else:
            assert (m == legal).all()  # fallback: never leave the goat without a move
    assert checked > 20


def test_goat_mask_dispatch_and_tiger_is_never_masked():
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_mask(s)
    assert (safe_mask.goat_mask(s, legal, "legal") == legal).all()
    assert (safe_mask.goat_mask(s, legal, "tactical") == safe_mask.tactical_goat_mask(s, legal)).all()
    tiger_turn = rules.apply_move(s, rules.Move("place", (2, 2), (2, 2)))
    tl = encoding.get_legal_action_mask(tiger_turn)
    for mode in ("legal", "tactical"):
        assert (safe_mask.goat_mask(tiger_turn, tl, mode) == tl).all()


def test_env_reports_truncation_reason():
    env = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(np.random.default_rng(0)), max_plies=2, seed=0)
    env.reset()
    _, _, terminated, truncated, info = env.step(int(np.flatnonzero(info_mask(env))[0]))
    assert truncated and not terminated and info["truncation"] == "time_limit"
    st = rules.create_initial_state()
    assert BaghChalEnv.truncation_reason(replace(st, status="draw"), plies=5, max_plies=600) == "stall"
    assert BaghChalEnv.truncation_reason(st, plies=600, max_plies=600) == "time_limit"
    assert BaghChalEnv.truncation_reason(st, plies=5, max_plies=600) is None
    assert BaghChalEnv.truncation_reason(replace(st, status="tigers-win"), plies=600, max_plies=600) is None


def info_mask(env: BaghChalEnv) -> np.ndarray:
    return env.action_mask


def test_env_goat_mask_modes():
    for mode in ("legal", "tactical"):
        env = BaghChalEnv(agent_role="goat", opponent=RandomOpponent(np.random.default_rng(0)), goat_mask=mode, seed=0)
        env.reset()
        m = env.action_mask
        assert m.any()
    assert BaghChalEnv(agent_role="tiger", goat_mask="tactical").goat_mask == "legal"  # goat-only device


# --------------------------------------------------------------------------- #
# the opponent is sampled once per episode
# --------------------------------------------------------------------------- #

from training.baghchal.opponents import EpisodePool  # noqa: E402


class _Tag:
    def __init__(self, name: str, log: list) -> None:
        self.name, self.log = name, log

    def act(self, state, legal_ids, rng) -> int:
        self.log.append(self.name)
        return int(legal_ids[0])


def test_pool_keeps_one_opponent_per_episode():
    """A pool opponent is drawn once per episode and does not change inside a game."""
    log: list = []
    pool = EpisodePool([(_Tag("A", log), 1.0), (_Tag("B", log), 1.0)], np.random.default_rng(0))
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    for _ in range(5):
        log.clear()
        pool.begin_episode()
        for _ in range(30):
            pool.act(s, legal, np.random.default_rng(0))
        assert len(set(log)) == 1


def test_pool_samples_across_episodes_by_weight():
    log: list = []
    pool = EpisodePool([(_Tag("A", log), 1.0), (_Tag("B", log), 3.0)], np.random.default_rng(1))
    s = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(s)
    for _ in range(600):
        pool.begin_episode()
        pool.act(s, legal, np.random.default_rng(0))
    frac_b = log.count("B") / len(log)
    assert 0.68 < frac_b < 0.82


def test_env_never_switches_opponent_inside_an_episode():
    log: list = []
    pool = EpisodePool([(_Tag("A", log), 1.0), (_Tag("B", log), 1.0)], np.random.default_rng(2))
    env = BaghChalEnv(agent_role="goat", opponent=pool, max_plies=60, seed=0)
    seen = set()
    for _ in range(30):
        log.clear()
        _, info = env.reset()
        done = False
        while not done:
            a = int(np.flatnonzero(info["action_mask"])[0])
            _, _, terminated, truncated, info = env.step(a)
            done = terminated or truncated
        assert len(set(log)) == 1, log
        seen |= set(log)
    assert seen == {"A", "B"}


def test_env_tiger_agent_uses_the_episode_opponent_for_the_opening_placement():
    log: list = []
    pool = EpisodePool([(_Tag("A", log), 1.0), (_Tag("B", log), 1.0)], np.random.default_rng(3))
    env = BaghChalEnv(agent_role="tiger", opponent=pool, max_plies=60, seed=0)
    for _ in range(10):
        log.clear()
        env.reset()          # the goat opponent places first
        assert len(log) == 1


# --------------------------------------------------------------------------- #
# Reward model: policy invariance holds only without the blunder term
# --------------------------------------------------------------------------- #

from training.baghchal.reward import RewardModel  # noqa: E402


def test_reward_without_blunder_is_exactly_potential_based_shaping():
    """Shaping telescopes: sum_t gamma^t (gamma*Phi(s_{t+1}) - Phi(s_t)) = gamma^T Phi(s_T) - Phi(s_0)."""
    gamma = 0.99
    for role in ("goat", "tiger"):
        rm = RewardModel(role=role, gamma=gamma, blunder_scale=0.0)
        rng = random.Random(7)
        s = rules.create_initial_state()
        chain = [s]
        while s.status == "playing" and len(chain) < 60:
            s = rules.apply_move(s, rng.choice(rules.all_legal_moves(s)))
            chain.append(s)
        total = sum(gamma**t * rm.shaping(chain[t], chain[t + 1]) for t in range(len(chain) - 1))
        expected = gamma ** (len(chain) - 1) * rm.potential(chain[-1]) - rm.potential(chain[0])
        assert abs(total - expected) < 1e-9


def test_blunder_term_short_circuits_when_disabled(monkeypatch):
    """With blunder_scale=0 the (expensive) one-move lookahead must not run."""
    rm = RewardModel(role="goat", blunder_scale=0.0)
    s = rules.create_initial_state()
    agent_state = encoding.apply_encoded_action(s, 12)

    def boom(*_a, **_k):
        raise AssertionError("lookahead ran with blunder_scale=0")

    monkeypatch.setattr(encoding, "get_legal_action_ids", boom)
    assert rm.blunder(s, agent_state, 12) == 0.0
