"""The placement value fit: features, network, sampler, fitter, hashed layer files and the end-to-end pipeline at tiny scale."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random

import numpy as np
import pytest
import torch

from training import exact_values, placement
from training.baghchal import rules
from training.baghchal.symmetry import CELL_PERMS

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TB_PATH = os.path.join(REPO, "runs", "tablebase", "movement.tb")
EXPERIMENT_FEATURES = os.path.join(REPO, "runs", "experiments", "potential", "features.py")
needs_table = pytest.mark.skipif(not os.path.exists(TB_PATH), reason="tablebase not built")


def random_positions(n: int, seed: int):
    """``n`` placement- and movement-phase positions from random play: masks, goats placed and goats captured."""
    rng = random.Random(seed)
    t, g, p, c = [], [], [], []
    while len(t) < n:
        s = rules.create_initial_state()
        while s.status == "playing" and len(t) < n:
            a, b = placement.masks(s)
            t.append(a), g.append(b), p.append(s.goats_placed_total), c.append(s.goats_captured)
            moves = rules.all_legal_moves(s)
            if not moves:
                break
            s = rules.apply_move(s, rng.choice(moves))
    return np.array(t, dtype=np.int64), np.array(g, dtype=np.int64), np.array(p), np.array(c)


def small_values_dir(path, layers=(5, 6)):
    """A values directory of untrained layers written with the fitter's own writer and manifest."""
    path.mkdir(exist_ok=True)
    for p in layers:
        torch.manual_seed(p)
        exact_values.save_layer(exact_values.Net(), str(path), p)
    exact_values.write_manifest(str(path), positions_sha256="0" * 64, sampler={"games": 0}, fit_settings={"epochs": 0},
                                layer_stats={p: {"n": 0} for p in layers})
    return str(path)


def test_features_have_the_fitted_width():
    assert exact_values.FEATURE_DIM == 111
    assert exact_values.features(np.array([7]), np.array([0]), np.array([0]), np.array([0])).shape == (1, 111)


def test_features_one_matches_features():
    t, g, p, c = random_positions(300, 1)
    batch = exact_values.features(t, g, p, c)
    single = np.stack([exact_values.features_one(a, b, int(q), int(cc)) for a, b, q, cc in zip(t, g, p, c)])
    assert batch.dtype == np.float32 and np.array_equal(batch, single)


@pytest.mark.skipif(not os.path.exists(EXPERIMENT_FEATURES), reason="experiment code not present")
def test_features_match_the_experiment():
    spec = importlib.util.spec_from_file_location("experiment_features", EXPERIMENT_FEATURES)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    t, g, p, c = random_positions(300, 2)
    assert np.array_equal(exact_values.features(t, g, p, c), old.features(t, g, p, c))
    for k in range(8):
        assert np.array_equal(CELL_PERMS[k], old.SYMS[k])
        assert np.array_equal(exact_values.transform_masks(t, CELL_PERMS[k]), old.transform(t, old.SYMS[k]))


def test_symmetry_maps_features_consistently():
    # Moving every piece by a symmetry permutes the board planes of the features and leaves the scalar features alone.
    t, g, p, c = random_positions(50, 3)
    base = exact_values.features(t, g, p, c)
    for k in range(1, 8):
        moved = exact_values.features(exact_values.transform_masks(t, CELL_PERMS[k]), exact_values.transform_masks(g, CELL_PERMS[k]), p, c)
        assert np.array_equal(moved[:, 100:], base[:, 100:])
        for plane in range(4):
            assert np.array_equal(moved[:, 25 * plane + CELL_PERMS[k]], base[:, 25 * plane:25 * plane + 25])


def test_net_shape_and_range():
    net = exact_values.Net()
    with torch.no_grad():
        out = net(torch.randn(7, 111) * 5)
    assert out.shape == (7,) and float(out.abs().max()) <= 1.0
    assert [m.out_features for m in net.f if isinstance(m, torch.nn.Linear)] == [256, 256, 128, 1]


def test_backup_is_max_over_placements_of_min_over_replies():
    # State 0 has placements 0 (replies 0.5, -0.2) and 1 (reply 0.1); state 1 has one placement with a final loss.
    entries = {"owner": np.array([0, 0, 0, 1]), "parent": np.array([0, 0, 1, 3]), "final": np.array([0, 1, 0, 1]),
               "value": np.array([0, -1, 0, -1], dtype=np.int8)}
    child = np.array([0.5, 0.1], dtype=np.float32)
    assert exact_values.backup(entries, 2, child).tolist() == pytest.approx([0.1, -1.0])


def test_augment_gives_the_eight_symmetric_copies():
    t, g, p, c = random_positions(10, 4)
    y = np.arange(10, dtype=np.float32)
    ta, ga, ca, ya = exact_values.augment(t, g, c, y)
    assert len(ta) == len(ga) == len(ca) == len(ya) == 80
    assert np.array_equal(ta[:10], t) and np.array_equal(ya[10:20], y)
    assert np.array_equal(ta[10:20], exact_values.transform_masks(t, CELL_PERMS[1]))


def test_layer_roundtrip_matches_the_torch_net(tmp_path):
    values = small_values_dir(tmp_path / "values")
    layers = exact_values.load_layers(values)
    assert sorted(layers) == [5, 6]
    t, g, p, c = random_positions(40, 5)
    for placed in (5, 6):
        torch.manual_seed(placed)
        net = exact_values.Net()
        net.eval()
        x = torch.from_numpy(exact_values.features(t, g, np.full(len(t), placed), c))
        expected = net(x).detach().numpy()
        got = exact_values.evaluate_layer(layers, placed, t, g, c)
        assert got.shape == (40,)
        assert np.allclose(got, expected, atol=1e-5)


def test_tampered_layer_is_rejected(tmp_path):
    values = small_values_dir(tmp_path / "values")
    with open(os.path.join(values, "layer05.pt"), "wb") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="layer05.pt"):
        exact_values.load_layers(values)


def test_missing_layer_is_rejected(tmp_path):
    values = small_values_dir(tmp_path / "values")
    os.remove(os.path.join(values, "layer06.pt"))
    with pytest.raises(ValueError, match="layer06.pt"):
        exact_values.load_layers(values)


def test_manifest_records_the_hashes_and_settings(tmp_path):
    values = small_values_dir(tmp_path / "values")
    with open(os.path.join(values, "manifest.json")) as f:
        manifest = json.load(f)
    with open(os.path.join(values, "layer05.pt"), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert manifest["layer_files"] == {"layer05.pt": digest, "layer06.pt": manifest["layer_files"]["layer06.pt"]}
    assert manifest["positions_sha256"] == "0" * 64 and manifest["sampler"] == {"games": 0}
    assert manifest["fit"] == {"epochs": 0} and manifest["layers"]["5"] == {"n": 0}
    assert len(manifest["git_commit"]) == 40


def test_relative_values_resolve_against_the_working_directory(monkeypatch, tmp_path):
    """The code also runs from the campaign's snapshot, so where it lives must not matter."""
    monkeypatch.chdir(tmp_path)
    assert exact_values.resolve_values(exact_values.DEFAULT_VALUES) == os.path.join(os.path.realpath(tmp_path), "results", "exact-values")
    assert exact_values.resolve_values("/elsewhere") == "/elsewhere"


def test_sampler_is_deterministic_and_independent_of_workers(tmp_path):
    one, many = str(tmp_path / "one.npz"), str(tmp_path / "many.npz")
    exact_values.sample_positions(games=8, seed=3, workers=1, out=one)
    exact_values.sample_positions(games=8, seed=3, workers=2, out=many)
    a, b = np.load(one), np.load(many)
    for key in ("t", "g", "side", "placed", "captured"):
        assert np.array_equal(a[key], b[key])
    assert len(a["t"]) > 100 and a["placed"].max() <= 19 and set(np.unique(a["side"])) <= {0, 1}
    assert json.loads(str(a["settings"]))["bases"] == ["random", "ab1", "ab2", "ab3", "board"]
    other = str(tmp_path / "other.npz")
    exact_values.sample_positions(games=8, seed=4, workers=1, out=other)
    assert not np.array_equal(np.load(other)["t"], a["t"])


@needs_table
def test_pipeline_at_tiny_scale(tmp_path):
    positions, values = str(tmp_path / "positions.npz"), str(tmp_path / "values")
    exact_values.main(["sample", "--games", "40", "--seed", "0", "--workers", "2", "--out", positions])
    exact_values.main(["fit", "--positions", positions, "--out", values, "--workers", "2", "--epochs", "1", "--threads", "2"])
    layers = exact_values.load_layers(values)
    assert sorted(layers) == list(range(14))
    with open(os.path.join(values, "manifest.json")) as f:
        manifest = json.load(f)
    with open(positions, "rb") as f:
        assert manifest["positions_sha256"] == hashlib.sha256(f.read()).hexdigest()
    assert manifest["sampler"]["games"] == 40 and manifest["fit"]["epochs"] == 1
    assert sorted(manifest["layers"], key=int) == [str(p) for p in range(14)]
    assert manifest["layers"]["13"]["source"] == "exact search" and manifest["layers"]["12"]["source"] == "backup through layer 13"
    assert len(manifest["layer_files"]) == 14
    t, g, p, c = random_positions(60, 6)
    for placed in (0, 7, 13):
        goat_to_move = np.flatnonzero(p == placed)
        if not len(goat_to_move):
            continue
        v = exact_values.evaluate_layer(layers, placed, t[goat_to_move], g[goat_to_move], c[goat_to_move])
        assert v.shape == (len(goat_to_move),) and np.all(np.abs(v) <= 1.0)
    # The fitted layer 13 answers on its own training positions.
    data = np.load(positions)
    sel = (data["side"] == 0) & (data["placed"] == 13)
    tt, gg, cc = (data[k][sel].astype(np.int64) for k in ("t", "g", "captured"))
    assert len(tt) > 0
    v = exact_values.evaluate_layer(layers, 13, tt, gg, cc)
    assert np.all(np.isfinite(v))


def test_player_draws_are_independent_of_the_random_opening():
    # play_game draws the opening from default_rng(game_seed); the base players and rates must not be a function of it.
    # With the initial 21 placements, every (goat base, first opening action) pair must occur among many games.
    pairs = set()
    for i in range(5000):
        game_seed = 7 * exact_values.SEED_STRIDE + i
        first = int(np.random.default_rng(game_seed).integers(21))
        pairs.add((exact_values.BASES.index(exact_values.draw_players(game_seed)[0][0]), first))
    assert len(pairs) == len(exact_values.BASES) * 21
    draws = [exact_values.draw_players(s) for s in range(300)]
    assert {rate for d in draws for _, rate in d} == set(exact_values.RANDOM_RATES)
    assert exact_values.draw_players(5) == exact_values.draw_players(5)


# --------------------------------------------------------------------------------------------------------------------
# Pass 2: the exact-score player supplies strong-play positions
# --------------------------------------------------------------------------------------------------------------------

def full_values_dir(path):
    """A values directory with all 14 fitted layers, untrained, written with the fitter's own writer and manifest."""
    return small_values_dir(path, layers=tuple(range(exact_values.EXACT_FROM)))


def test_default_bases_and_draws_are_pinned():
    # Values produced by the sampler before the pass-2 option existed.
    assert exact_values.BASES == ("random", "ab1", "ab2", "ab3", "board")
    assert exact_values.RANDOM_RATES == (0.0, 0.1, 0.25, 0.5) and exact_values.PLIES == 60
    assert exact_values.draw_players(0) == [("ab2", 0.5), ("board", 0.25)]
    assert exact_values.draw_players(1) == [("ab2", 0.1), ("ab1", 0.25)]
    assert exact_values.draw_players(5) == [("random", 0.5), ("ab3", 0.1)]
    assert exact_values.draw_players(1000003) == [("random", 0.5), ("ab1", 0.5)]
    assert exact_values.draw_players(7 * exact_values.SEED_STRIDE + 42) == [("ab3", 0.5), ("ab2", 0.0)]
    assert exact_values.draw_players(5, exact_values.BASES) == exact_values.draw_players(5)
    settings = exact_values.sampler_settings(10, 3)
    assert settings == {"games": 10, "seed": 3, "game_seed": "seed * 1000003 + game index",
                        "bases": ["random", "ab1", "ab2", "ab3", "board"], "random_move_rates": [0.0, 0.1, 0.25, 0.5],
                        "plies": 60, "opening_plies": 4,
                        "positions": "every placement-phase state met, both sides to move, distinct"}


def test_pass_two_bases_give_the_exact_player_four_slots():
    assert exact_values.EXACT_BASES == ("random", "ab1", "ab2", "ab3", "board", "exact", "exact", "exact", "exact")
    draws = [name for s in range(2000) for name, _ in exact_values.draw_players(s, exact_values.EXACT_BASES)]
    assert set(draws) == set(exact_values.EXACT_BASES)
    share = draws.count("exact") / len(draws)
    assert abs(share - 4 / 9) < 0.03
    # The rates come from the same stream whichever bases are in use.
    assert {r for t in range(300) for _, r in exact_values.draw_players(t, exact_values.EXACT_BASES)} == set(exact_values.RANDOM_RATES)


def test_settings_record_the_exact_players_and_manifest_hash(tmp_path):
    values = full_values_dir(tmp_path / "values")
    with open(os.path.join(values, "manifest.json"), "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    settings = exact_values.sampler_settings(10, 3, exact_players=values)
    assert settings["bases"] == list(exact_values.EXACT_BASES)
    assert settings["exact_players"] == {"values": values, "manifest_sha256": digest}
    assert {k: v for k, v in settings.items() if k not in ("bases", "exact_players")} == \
        {k: v for k, v in exact_values.sampler_settings(10, 3).items() if k != "bases"}
    assert "exact_players" not in exact_values.sampler_settings(10, 3)


@pytest.mark.parametrize("damage", ["missing manifest", "tampered manifest", "tampered layer", "missing layer", "short"])
def test_exact_players_directory_fails_fast(tmp_path, damage):
    values = full_values_dir(tmp_path / "values")
    if damage == "missing manifest":
        os.remove(os.path.join(values, "manifest.json"))
        expected = FileNotFoundError
    elif damage == "tampered manifest":
        path = os.path.join(values, "manifest.json")
        with open(path) as f:
            manifest = json.load(f)
        manifest["layer_files"]["layer03.pt"] = "0" * 64
        with open(path, "w") as f:
            json.dump(manifest, f)
        expected = ValueError
    elif damage == "tampered layer":
        with open(os.path.join(values, "layer03.pt"), "ab") as f:
            f.write(b"x")
        expected = ValueError
    elif damage == "missing layer":
        os.remove(os.path.join(values, "layer03.pt"))
        expected = ValueError
    else:
        values = small_values_dir(tmp_path / "short")
        expected = ValueError
    out = tmp_path / "positions.npz"
    with pytest.raises(expected):
        exact_values.sample_positions(games=2, seed=0, workers=1, out=str(out), exact_players=values)
    assert not out.exists()


def test_cli_takes_exact_players(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(exact_values, "sample_positions", lambda *a, **k: calls.append((a, k)))
    exact_values.main(["sample", "--games", "3", "--out", "x.npz"])
    exact_values.main(["sample", "--games", "3", "--out", "x.npz", "--exact-players", "some/dir"])
    assert calls[0][1] == {"exact_players": None} and calls[1][1] == {"exact_players": "some/dir"}


@needs_table
def test_sampler_pass_two_plays_the_exact_player_and_writes_positions(monkeypatch, tmp_path):
    from training import exact_players
    values = full_values_dir(tmp_path / "values")
    played = []
    original = exact_players.ExactScorePlayer.act

    def spy(self, state, legal_ids, rng):
        played.append(state.goats_placed_total)
        return original(self, state, legal_ids, rng)

    monkeypatch.setattr(exact_players.ExactScorePlayer, "act", spy)
    # Seed 11: its first games include the exact player on at least one side.
    seed, games = 11, 8
    drawn = [n for i in range(games) for n, _ in exact_values.draw_players(seed * exact_values.SEED_STRIDE + i, exact_values.EXACT_BASES)]
    assert "exact" in drawn
    out = str(tmp_path / "positions.npz")
    a = exact_values.sample_positions(games=games, seed=seed, workers=1, out=out, log=lambda *_: None, exact_players=values)
    assert played, "no move was chosen by the exact-score player"
    assert max(played) >= exact_values.EXACT_FROM, "the exact player never reached the tablebase phase"
    assert len(a) > 20
    data = np.load(out)
    assert len(data["t"]) == len(a) and data["placed"].max() <= 19
    settings = json.loads(str(data["settings"]))
    assert settings["bases"] == list(exact_values.EXACT_BASES) and settings["exact_players"]["values"] == values
    # One score per process: it is the cached ``shared`` one, not rebuilt per game.
    from training import exact_score
    assert exact_score.shared(values) is exact_score._shared[exact_values.resolve_values(values)]


def test_tracked_fit_has_fourteen_layers():
    """The committed fit: every layer file matches its manifest hash, layers 0-13 are all there, and the manifest names the
    tracked positions it was fitted on, fitted from a clean checkout."""
    tracked = os.path.join(REPO, "results", "exact-values")
    layers = exact_values.load_layers(tracked)
    assert sorted(layers) == list(range(exact_values.EXACT_FROM))
    with open(os.path.join(tracked, exact_values.MANIFEST)) as f:
        manifest = json.load(f)
    assert manifest["positions_sha256"] == exact_values.sha256_file(os.path.join(tracked, "positions.npz"))
    assert (manifest["exact_from"], manifest["label_layer"], manifest["feature_dim"]) == (
        exact_values.EXACT_FROM, exact_values.LABEL_LAYER, exact_values.FEATURE_DIM)
    assert manifest["git_dirty"] is False
