"""The exact potential option: CLI rules, the search leaf, checkpoint round trips and the default runs' dicts.

The tests that build an exact score need the movement table and the fitted values directory, and skip when either is absent."""

from __future__ import annotations

import json
import os

import pytest
import torch

from training import cotrain, exact_score, exact_values, selfplay
from training.algorithms.alphazero import AlphaZero
from training.algorithms.muzero import MuZero
from training.baghchal import rules
from training.baghchal.reward import CompetitiveReward

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TB_PATH = os.path.join(REPO, "runs", "tablebase", "movement.tb")
VALUES_MANIFEST = os.path.join(REPO, exact_values.DEFAULT_VALUES, exact_values.MANIFEST)
NEEDS_DATA = pytest.mark.skipif(not (os.path.exists(TB_PATH) and os.path.exists(VALUES_MANIFEST)),
                                reason="tablebase or fitted placement values absent")
SMALL = dict(sims=4, hidden=16, batch_size=8)
SMALL_LOAD = dict(sims=4, batch_size=8)


def test_exact_requires_the_competitive_reward():
    for reward in ("shaped", "sparse"):
        with pytest.raises(SystemExit):
            cotrain.parse_args(["--algorithm", "ppo", "--seed", "1", "--out", "x", "--reward", reward, "--potential", "exact"])
        with pytest.raises(SystemExit):
            selfplay.parse_args(["--algorithm", "alphazero", "--seed", "1", "--out", "x", "--reward", reward, "--potential", "exact"])
    args = cotrain.parse_args(["--algorithm", "ppo", "--seed", "1", "--out", "x", "--reward", "competitive", "--potential", "exact"])
    assert (args.potential, args.exact_values) == ("exact", exact_values.DEFAULT_VALUES)
    args = selfplay.parse_args(["--algorithm", "muzero", "--seed", "1", "--out", "x", "--reward", "competitive", "--potential", "exact",
                                "--exact-values", "somewhere"])
    assert (args.potential, args.exact_values) == ("exact", "somewhere")


def test_the_default_potential_is_the_board():
    assert cotrain.parse_args(["--algorithm", "a2c", "--seed", "1", "--out", "x"]).potential == "board"
    assert selfplay.parse_args(["--algorithm", "alphazero", "--seed", "1", "--out", "x"]).potential == "board"


def test_missing_values_fail_fast(tmp_path):
    with pytest.raises(FileNotFoundError):
        AlphaZero(reward="competitive", potential="exact", exact_values=str(tmp_path), **SMALL)
    args = cotrain.parse_args(["--algorithm", "ppo", "--seed", "1", "--out", "x", "--reward", "competitive", "--potential", "exact",
                               "--exact-values", str(tmp_path)])
    with pytest.raises(FileNotFoundError):
        cotrain.build_reward(args, "goat")


def test_exact_needs_the_competitive_reward_in_the_agents():
    for cls in (AlphaZero, MuZero):
        with pytest.raises(ValueError):
            cls(reward="shaped", potential="exact", **SMALL)
        with pytest.raises(ValueError):
            cls(potential="nonsense", **SMALL)


def test_board_runs_record_no_potential_key(tmp_path):
    for cls in (AlphaZero, MuZero):
        for reward in ("shaped", "competitive"):
            agent = cls(reward=reward, **SMALL)
            assert "potential" not in agent.hyperparameters() and "exact_values" not in agent.hyperparameters()
            path = str(tmp_path / f"{cls.__name__}_{reward}.pt")
            agent.save(path, 0, {})
            meta = torch.load(path)["meta"]
            assert "potential" not in meta and "exact_values" not in meta
            assert cls.load(path, **SMALL_LOAD).hyperparameters() == agent.hyperparameters()
    args = cotrain.parse_args(["--algorithm", "ppo", "--seed", "1", "--out", "x", "--reward", "competitive"])
    meta = cotrain.checkpoint_meta(args, "goat", cotrain.make_learner("ppo", 1, "cpu"), 0, 0.0)
    assert "potential" not in meta and "exact_values" not in meta and meta["placement_defense"] is True
    assert type(cotrain.build_reward(args, "goat")) is CompetitiveReward


@NEEDS_DATA
def test_build_reward_uses_the_exact_score():
    args = cotrain.parse_args(["--algorithm", "ppo", "--seed", "1", "--out", "x", "--reward", "competitive", "--potential", "exact"])
    score = exact_score.shared()
    state = rules.apply_move(rules.create_initial_state(), rules.all_legal_moves(rules.create_initial_state())[0])
    goat, tiger = cotrain.build_reward(args, "goat"), cotrain.build_reward(args, "tiger")
    assert isinstance(goat, exact_score.ExactReward) and goat.score is score and tiger.score is score
    assert goat.potential(state) == score(state) and tiger.potential(state) == -score(state)
    meta = cotrain.checkpoint_meta(args, "goat", cotrain.make_learner("ppo", 1, "cpu"), 0, 0.0)
    assert meta["potential"] == "exact" and meta["exact_values"] == score.signature() and meta["placement_defense"] is False


@NEEDS_DATA
def test_search_leaf_adds_the_exact_score():
    score = exact_score.shared()
    for cls in (AlphaZero, MuZero):
        agent = cls(reward="competitive", potential="exact", **SMALL)
        assert agent.placement_defense is False
        state = rules.create_initial_state()
        for _ in range(6):
            sign = 1.0 if state.current == "goat" else -1.0
            assert agent._phi(state) == sign * score(state)
            state = rules.apply_move(state, rules.all_legal_moves(state)[0])
        rec = agent.play_game(max_plies=12)
        assert rec.placement_rewards == [] and len(rec.phi) == rec.plies


@NEEDS_DATA
def test_exact_checkpoint_reloads_with_the_exact_potential(tmp_path):
    score = exact_score.shared()
    for cls in (AlphaZero, MuZero):
        agent = cls(reward="competitive", potential="exact", **SMALL)
        hyper = agent.hyperparameters()
        assert hyper["potential"] == "exact" and hyper["exact_values"] == score.signature() and hyper["placement_defense"] is False
        path = str(tmp_path / f"{cls.__name__}.pt")
        agent.save(path, 0, {})
        loaded = cls.load(path, **SMALL_LOAD)
        assert loaded.potential == "exact" and loaded.placement_defense is False
        assert loaded.hyperparameters() == hyper
        state = rules.apply_move(rules.create_initial_state(), rules.all_legal_moves(rules.create_initial_state())[0])
        assert loaded._phi(state) == agent._phi(state) == -score(state)


@NEEDS_DATA
def test_a_checkpoint_refuses_values_it_was_not_trained_with(tmp_path):
    agent = AlphaZero(reward="competitive", potential="exact", **SMALL)
    path = str(tmp_path / "net.pt")
    agent.save(path, 0, {})
    data = torch.load(path)
    data["meta"]["exact_values"] = {**data["meta"]["exact_values"], "values_sha256": "0" * 64}
    torch.save(data, path)
    with pytest.raises(ValueError):
        AlphaZero.load(path)


@NEEDS_DATA
def test_exact_runs_record_the_potential_in_their_manifests(tmp_path):
    score = exact_score.shared()
    out = str(tmp_path / "arm" / "ppo" / "seed1")
    cotrain.main(["--algorithm", "ppo", "--seed", "1", "--reward", "competitive", "--potential", "exact", "--steps-per-role", "64",
                  "--phase-steps", "64", "--horizon", "32", "--probe-games", "0", "--out", out])
    with open(os.path.join(out, "manifest.json")) as f:
        manifest = json.load(f)
    assert manifest["potential"] == "exact" and manifest["exact_values"] == score.signature() and manifest["placement_defense"] is False
    out = str(tmp_path / "arm" / "alphazero" / "seed1")
    selfplay.main(["--algorithm", "alphazero", "--seed", "1", "--reward", "competitive", "--potential", "exact", "--steps-per-role", "30",
                   "--checkpoint-steps", "30", "--sims", "4", "--games-per-iter", "1", "--train-steps-per-iter", "1", "--hidden", "16",
                   "--batch-size", "8", "--probe-games", "0", "--out", out])
    with open(os.path.join(out, "manifest.json")) as f:
        manifest = json.load(f)
    assert manifest["potential"] == "exact" and manifest["exact_values"] == score.signature()
    assert manifest["hyperparameters"]["potential"] == "exact" and manifest["hyperparameters"]["placement_defense"] is False


def test_default_manifests_carry_no_potential_option(tmp_path):
    out = str(tmp_path / "arm" / "ppo" / "seed1")
    cotrain.main(["--algorithm", "ppo", "--seed", "1", "--reward", "competitive", "--steps-per-role", "64", "--phase-steps", "64",
                  "--horizon", "32", "--probe-games", "0", "--out", out])
    with open(os.path.join(out, "manifest.json")) as f:
        manifest = json.load(f)
    assert not {"potential", "exact_values"} & (set(manifest) | set(manifest["cli"]))
    assert manifest["placement_defense"] is True
