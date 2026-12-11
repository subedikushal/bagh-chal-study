"""Symmetric search training and trap self-play games (AlphaZero and MuZero).

The tests stand a stub in for the shared exact score (as ``test_exact_teaching`` does), so they need neither the movement table nor the
fitted values and always run.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from training import cotrain, exact_score, exact_values, selfplay
from training.algorithms.alphazero import AlphaZero
from training.algorithms.muzero import MuZero, unroll_targets
from training.algorithms.selfplay_base import GameRecord
from training.baghchal import encoding, rules
from training.baghchal.symmetry import ACT_FWD, ACT_INV, OBS_INV

SMALL = dict(sims=3, hidden=16, batch_size=8, random_frac=0.0)


class StubScore:
    """A deterministic stand-in for the exact score: a value from the board's piece counts, and the mover's score of each move."""

    def __init__(self):
        self.mover_calls = 0

    def __call__(self, state):
        return 0.1 * (state.goats_captured - state.goats_placed_total / 20) if state.status == "playing" else 0.0

    def mover_scores(self, state, legal_ids):
        self.mover_calls += 1
        sign = 1.0 if state.current == "goat" else -1.0
        return np.array([sign * self(encoding.apply_encoded_action(state, int(a))) for a in legal_ids])

    def signature(self):
        return {"stub": True}


@pytest.fixture
def stub_score(monkeypatch):
    stub = StubScore()
    monkeypatch.setattr(exact_score, "shared", lambda values=exact_values.DEFAULT_VALUES: stub)
    return stub


def trap_agent(cls, **kw):
    extra = dict(unroll_steps=2) if cls is MuZero else {}
    return cls(seed=3, reward="competitive", potential="exact", **{**SMALL, **extra, **kw})


def load_kw(cls):
    """What ``load`` is not told by a checkpoint: the search settings (the weights come from the file)."""
    return {"sims": 3, "batch_size": 8, "random_frac": 0.0, **(dict(unroll_steps=2) if cls is MuZero else {})}


# ---------------------------------------------------------------- trap games


@pytest.mark.parametrize("cls", [AlphaZero, MuZero])
def test_trap_side_moves_are_not_trained_on(cls, stub_score):
    agent = trap_agent(cls, trap_frac=1.0)
    seen = []
    for _ in range(4):
        rec = agent.play_game(max_plies=24, on_decision=lambda s, o, l, searched, c: seen.append((s.current, searched)))
        trap_roles = {m for m, s in zip(rec.movers, rec.searched) if not s}
        assert len(trap_roles) == 1                                   # exactly one role is the trap side
        for mover, pi, searched in zip(rec.movers, rec.pi, rec.searched):
            if mover in trap_roles:
                assert searched is False and not pi.any()
            else:
                assert searched is True and pi.sum() == pytest.approx(1.0)
        assert rec.plies == len(rec.movers) > 2
    assert stub_score.mover_calls > 0
    assert {r for r, searched in seen if not searched} == {"goat", "tiger"}     # teaching hears of them with searched=False, in either role
    # only the searching side's plies are counted and stored
    assert sum(agent.steps.values()) == sum(1 for _, searched in seen if searched)
    if cls is AlphaZero:
        assert len(agent.buffer) == sum(agent.steps.values())
    else:
        assert len(agent.buffer) > 0


def test_the_trap_player_is_built_once_and_plays_with_the_learners_generator(stub_score):
    agent = trap_agent(AlphaZero, trap_frac=1.0, trap_epsilon=0.25)
    player = agent._trap
    assert (player.mode, player.epsilon, player.score) == ("trap", 0.25, stub_score)
    used = []
    real = player.act
    player.act = lambda state, legal, rng: (used.append(rng), real(state, legal, rng))[1]
    agent.play_game(max_plies=10)
    assert used and all(rng is agent.rng for rng in used)
    assert agent._trap is player


@pytest.mark.parametrize("seed", range(6))
def test_the_draw_order_is_the_experiments(seed, stub_score):
    """u first (random below random_frac, trap below random_frac + trap_frac), then the role, then the moves."""
    probe = np.random.default_rng(seed)
    u, role_draw = probe.random(), probe.random()
    agent = AlphaZero(seed=seed, reward="competitive", potential="exact", **{**SMALL, "random_frac": 0.3}, trap_frac=0.4)
    rec = agent.play_game(max_plies=6)
    unsearched = {m for m, s in zip(rec.movers, rec.searched) if not s}
    assert unsearched == ({"goat" if role_draw < 0.5 else "tiger"} if u < 0.7 else set())
    # a random-kind game (u below random_frac) stores no search either, but its moves come from the generator, not the player
    if u < 0.3:
        assert stub_score.mover_calls == 0


def test_defaults_draw_as_before():
    """Without the options the generator is used exactly as before: u only when random_frac > 0, then the role only for a random game."""
    for seed in range(4):
        quiet = AlphaZero(seed=seed, sims=2, hidden=16, random_frac=0.0)
        assert quiet.trap_frac == 0.0 and not quiet.symmetric_training and quiet._trap is None
        quiet.play_game(max_plies=0)
        assert quiet.rng.bit_generator.state == np.random.default_rng(seed).bit_generator.state     # nothing drawn
        mixed = AlphaZero(seed=seed, sims=2, hidden=16, random_frac=0.5)
        mixed.play_game(max_plies=0)
        mirror = np.random.default_rng(seed)
        if mirror.random() < 0.5:
            mirror.random()
        assert mixed.rng.bit_generator.state == mirror.bit_generator.state


@pytest.mark.parametrize("cls", [AlphaZero, MuZero])
def test_trap_needs_the_exact_potential_and_sane_fractions(cls, stub_score):
    with pytest.raises(ValueError):
        cls(reward="competitive", trap_frac=0.5, **SMALL)                      # board potential
    with pytest.raises(ValueError):
        cls(reward="shaped", trap_frac=0.5, **SMALL)
    for frac in (-0.1, 1.5):
        with pytest.raises(ValueError):
            trap_agent(cls, trap_frac=frac)
    with pytest.raises(ValueError):
        trap_agent(cls, trap_frac=0.5, random_frac=0.6)
    trap_agent(cls, trap_frac=0.5, random_frac=0.5)
    with pytest.raises(ValueError):
        trap_agent(cls, trap_frac=0.5, trap_epsilon=1.5)


@pytest.mark.parametrize("cls", [AlphaZero, MuZero])
def test_the_options_are_recorded_only_when_set_and_survive_a_checkpoint(cls, stub_score, tmp_path):
    plain = trap_agent(cls)
    for key in ("symmetric_training", "trap_frac", "trap_epsilon"):
        assert key not in plain.hyperparameters()
    path = str(tmp_path / "plain.pt")
    plain.save(path, 0, {})
    meta = torch.load(path)["meta"]
    assert not {"symmetric_training", "trap_frac", "trap_epsilon"} & set(meta)
    assert cls.load(path, **load_kw(cls)).hyperparameters() == plain.hyperparameters()

    only_sym = trap_agent(cls, symmetric_training=True)
    assert only_sym.hyperparameters()["symmetric_training"] is True
    assert "trap_frac" not in only_sym.hyperparameters() and "trap_epsilon" not in only_sym.hyperparameters()

    agent = trap_agent(cls, symmetric_training=True, trap_frac=0.25, trap_epsilon=0.2)
    assert {k: agent.hyperparameters()[k] for k in ("symmetric_training", "trap_frac", "trap_epsilon")} == {
        "symmetric_training": True, "trap_frac": 0.25, "trap_epsilon": 0.2}
    path = str(tmp_path / "options.pt")
    agent.save(path, 0, {})
    loaded = cls.load(path, **load_kw(cls))
    assert (loaded.symmetric_training, loaded.trap_frac, loaded.trap_epsilon) == (True, 0.25, 0.2)
    assert loaded.hyperparameters()["trap_epsilon"] == 0.2


# ------------------------------------------------------------ symmetric steps


def random_games(count, seed, plies=8):
    rng = np.random.default_rng(seed)
    games = []
    for _ in range(count):
        g, s = GameRecord(), rules.create_initial_state()
        for _ in range(plies):
            legal = encoding.get_legal_action_ids(s)
            mask = np.zeros(650, bool)
            mask[legal] = True
            pi = np.zeros(650, np.float32)
            pi[legal] = rng.dirichlet(np.ones(len(legal)))
            a = int(legal[int(rng.integers(len(legal)))])
            g.obs.append(encoding.encode_state(s))
            g.pi.append(pi)
            g.legal.append(mask)
            g.movers.append(s.current)
            g.actions.append(a)
            g.searched.append(True)
            g.phi.append(0.0)
            s = encoding.apply_encoded_action(s, a)
            g.plies += 1
        g.winner = "goat"
        games.append(g)
    return games


class Recorder(torch.nn.Module):
    """Wraps a network and keeps the observation batches it is called on."""

    def __init__(self, net):
        super().__init__()
        self.net, self.inputs = net, []

    def forward(self, x):
        self.inputs.append(x.detach().clone())
        return self.net(x)


def test_alphazero_symmetric_batch():
    agent = AlphaZero(seed=2, sims=2, hidden=16, batch_size=12, reward="sparse")
    agent.symmetric_training = True
    for g in random_games(3, 1):
        agent._store(g)
    assert len(agent.buffer) > 12
    mirror = np.random.default_rng(2)
    mirror.bit_generator.state = copy.deepcopy(agent.rng.bit_generator.state)
    idx = mirror.integers(len(agent.buffer), size=12)
    k = mirror.integers(8, size=12)
    batch = [agent.buffer[i] for i in idx]
    obs = np.stack([b[0] for b in batch])
    pi = np.stack([b[1] for b in batch])
    legal = np.stack([b[2] for b in batch])
    z = torch.tensor([b[3] for b in batch], dtype=torch.float32)
    expected_obs = np.stack([obs[i][OBS_INV[k[i]]] for i in range(12)])
    expected_pi = np.stack([pi[i][ACT_INV[k[i]]] for i in range(12)])
    expected_legal = np.stack([legal[i][ACT_INV[k[i]]] for i in range(12)])
    reference = copy.deepcopy(agent.net)
    logits, value = reference(torch.from_numpy(expected_obs))
    logp = logits.masked_fill(~torch.from_numpy(expected_legal), float("-inf")).log_softmax(dim=-1)
    expected_policy = -(torch.from_numpy(expected_pi) * logp.masked_fill(~torch.from_numpy(expected_legal), 0.0)).sum(dim=-1).mean()
    expected_value = F.mse_loss(value.squeeze(1), z)

    agent.net = Recorder(agent.net)
    metrics = agent.train_step()
    assert len(agent.net.inputs) == 1
    assert np.array_equal(agent.net.inputs[0].numpy(), expected_obs)
    assert metrics["policy_loss"] == pytest.approx(float(expected_policy.detach()), rel=1e-5)
    assert metrics["value_loss"] == pytest.approx(float(expected_value.detach()), rel=1e-5)
    assert any(k[i] != 0 for i in range(12))                               # the batch really holds transformed rows


def test_alphazero_default_batch_is_untransformed():
    agent = AlphaZero(seed=2, sims=2, hidden=16, batch_size=12, reward="sparse")
    for g in random_games(3, 1):
        agent._store(g)
    mirror = np.random.default_rng(2)
    mirror.bit_generator.state = copy.deepcopy(agent.rng.bit_generator.state)
    idx = mirror.integers(len(agent.buffer), size=12)
    expected = np.stack([agent.buffer[i][0] for i in idx])
    agent.net = Recorder(agent.net)
    agent.train_step()
    assert np.array_equal(agent.net.inputs[0].numpy(), expected)
    assert agent.rng.bit_generator.state == mirror.bit_generator.state     # no draw for a symmetry


def test_muzero_symmetric_unroll():
    kw = dict(seed=4, sims=2, hidden=16, batch_size=10, unroll_steps=3, reward="sparse")
    agent = MuZero(**kw)
    agent.symmetric_training = True
    plain = MuZero(**kw)
    for g in random_games(3, 7, plies=7):
        agent.buffer.extend((g, t) for t in range(len(g.obs)))
        plain.buffer.extend((g, t) for t in range(len(g.obs)))
    base = plain._sample_batch()                                          # same rows, untransformed
    sym = agent._sample_batch()
    # replay: the symmetric agent's generator drew the indices (as plain did) and then one k per unroll
    fresh = np.random.default_rng(4)
    fresh.integers(len(agent.buffer), size=10)
    k = fresh.integers(8, size=10)
    assert agent.rng.bit_generator.state == fresh.bit_generator.state
    assert len(set(k)) > 1
    for i in range(10):
        ki = int(k[i])
        assert np.array_equal(sym["obs"][i].numpy(), base["obs"][i].numpy()[OBS_INV[ki]])
        assert np.array_equal(sym["actions"][i].numpy(), ACT_FWD[ki][base["actions"][i].numpy()])
        assert np.array_equal(sym["pi"][i].numpy(), base["pi"][i].numpy()[:, ACT_INV[ki]])
        assert np.array_equal(sym["legal"][i].numpy(), base["legal"][i].numpy()[:, ACT_INV[ki]])
        for key in ("policy_mask", "value", "reward"):
            assert np.array_equal(sym[key][i].numpy(), base[key][i].numpy())
    # a transformed action is legal in the transformed state
    legal = sym["legal"][:, 0].numpy()
    for i in range(10):
        if sym["policy_mask"][i, 0]:
            assert legal[i][sym["actions"][i, 0].item()]
    assert agent.train_step() is not None


def test_muzero_default_unroll_is_untransformed():
    agent = MuZero(seed=4, sims=2, hidden=16, batch_size=10, unroll_steps=3, reward="sparse")
    for g in random_games(2, 7):
        agent.buffer.extend((g, t) for t in range(len(g.obs)))
    mirror = np.random.default_rng(4)
    mirror.bit_generator.state = copy.deepcopy(agent.rng.bit_generator.state)
    idx = mirror.integers(len(agent.buffer), size=10)
    batch = agent._sample_batch()
    assert np.array_equal(batch["obs"].numpy(), np.stack([unroll_targets(*agent.buffer[i], 3)["obs"] for i in idx]))
    assert agent.rng.bit_generator.state == mirror.bit_generator.state


# ----------------------------------------------------------------------- CLI

BASE = ["--algorithm", "alphazero", "--seed", "1", "--out", "x"]
EXACT = ["--reward", "competitive", "--potential", "exact"]


def test_flags_parse_and_trap_needs_the_exact_potential():
    args = selfplay.parse_args(BASE)
    assert (args.symmetric_training, args.trap_frac, args.trap_epsilon) == (False, 0.0, 0.1)
    args = selfplay.parse_args(BASE + EXACT + ["--symmetric-training", "--trap-frac", "0.25", "--trap-epsilon", "0.2"])
    assert (args.symmetric_training, args.trap_frac, args.trap_epsilon) == (True, 0.25, 0.2)
    selfplay.parse_args(BASE + ["--symmetric-training"])                       # symmetry needs no exact potential
    for bad in (["--trap-frac", "0.25"], ["--reward", "competitive", "--trap-frac", "0.25"]):
        with pytest.raises(SystemExit):
            selfplay.parse_args(BASE + bad)
    for bad in (["--trap-frac", "1.5"], ["--trap-frac", "-0.1"], ["--trap-frac", "0.5", "--random-frac", "0.6"],
                ["--trap-frac", "0.5", "--trap-epsilon", "2"]):
        with pytest.raises(SystemExit):
            selfplay.parse_args(BASE + EXACT + bad)


def test_make_agent_passes_the_options_only_when_set(stub_score):
    args = selfplay.parse_args(BASE + EXACT + ["--symmetric-training", "--trap-frac", "0.25", "--trap-epsilon", "0.2",
                                              "--sims", "2", "--hidden", "16", "--random-frac", "0.1"])
    for algorithm in ("alphazero", "muzero"):
        args.algorithm = algorithm
        agent = selfplay.make_agent(args)
        assert (agent.symmetric_training, agent.trap_frac, agent.trap_epsilon) == (True, 0.25, 0.2)
    plain = selfplay.make_agent(selfplay.parse_args(BASE + ["--sims", "2", "--hidden", "16"]))
    assert (plain.symmetric_training, plain.trap_frac) == (False, 0.0)


def test_the_manifest_command_line_lists_the_options_only_when_set():
    default = cotrain.cli_record(selfplay.parse_args(BASE))
    assert not {"symmetric_training", "trap_frac", "trap_epsilon"} & set(default)
    sym = cotrain.cli_record(selfplay.parse_args(BASE + ["--symmetric-training"]))
    assert sym["symmetric_training"] is True and "trap_frac" not in sym and "trap_epsilon" not in sym
    trap = cotrain.cli_record(selfplay.parse_args(BASE + EXACT + ["--trap-frac", "0.25"]))
    assert (trap["trap_frac"], trap["trap_epsilon"]) == (0.25, 0.1) and "symmetric_training" not in trap


# ----------------------------------------------------------- fix round 1


@pytest.mark.parametrize("cls", [AlphaZero, MuZero])
@pytest.mark.parametrize("random_frac, trap_frac", [(0.0, 0.9), (0.2, 0.25)])
def test_a_checkpoint_reloads_with_the_fractions_it_trained_with(cls, random_frac, trap_frac, stub_score, tmp_path):
    agent = trap_agent(cls, random_frac=random_frac, trap_frac=trap_frac)
    path = str(tmp_path / "net.pt")
    agent.save(path, 0, {})
    meta = torch.load(path)["meta"]
    assert (meta["random_frac"], meta["trap_frac"]) == (random_frac, trap_frac)
    loaded = cls.load(path)                                             # as the evaluation path loads: no kwargs
    assert (loaded.random_frac, loaded.trap_frac, loaded.trap_epsilon) == (random_frac, trap_frac, 0.1)
    assert loaded.hyperparameters()["random_frac"] == random_frac
    assert cls.load(path, random_frac=0.05).random_frac == 0.05            # a caller's value still wins


@pytest.mark.parametrize("cls", [AlphaZero, MuZero])
def test_checkpoints_without_trap_games_record_and_restore_no_random_fraction(cls, stub_score, tmp_path):
    for kw in ({}, {"symmetric_training": True}):
        path = str(tmp_path / "net.pt")
        trap_agent(cls, random_frac=0.4, **kw).save(path, 0, {})
        assert "random_frac" not in torch.load(path)["meta"]
        assert cls.load(path).random_frac == 0.2                            # the constructor default, as before


def test_a_trap_game_without_a_trap_player_says_so(stub_score):
    agent = AlphaZero(seed=0, sims=2, hidden=16, random_frac=0.0)
    agent.trap_frac = 1.0                                               # assigned after construction: no player was built
    with pytest.raises(RuntimeError, match="constructor"):
        agent.play_game(max_plies=4)


def test_the_fractions_may_sum_to_one_within_rounding(stub_score):
    trap_agent(AlphaZero, random_frac=0.1, trap_frac=0.9)
    trap_agent(AlphaZero, random_frac=0.7, trap_frac=0.3)                  # 0.7 + 0.3 is 0.9999999999999999 or 1.0000000000000002
    with pytest.raises(ValueError):
        trap_agent(AlphaZero, random_frac=0.7, trap_frac=0.31)
