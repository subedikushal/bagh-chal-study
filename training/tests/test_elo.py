"""Role-aware Elo, bootstrap intervals and Wilson intervals."""

from __future__ import annotations

import numpy as np
import pytest

from training.evaluation import elo


def _simulate(true, offset, pairs, n, rng):
    """games between goat-players and tiger-players; goat score = P(goat wins) via the logistic model."""
    rows = []
    for g, t in pairs:
        p = 1 / (1 + 10 ** (-((true[g] - true[t]) + offset) / 400))
        wins = rng.binomial(n, p)
        rows.append({"goat": g, "tiger": t, "goat_score": wins / n, "games": n})
    return rows


def test_wilson_interval_known_values():
    lo, hi = elo.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = elo.wilson(0, 10)
    assert lo == 0.0 and 0.25 < hi < 0.32
    assert elo.wilson(0, 0) == (0.0, 1.0)


def test_fit_recovers_ratings_and_role_offset():
    """Anchors play both roles under one name (that is what identifies the role offset);
    a trained goat and a trained tiger are rated against them."""
    rng = np.random.default_rng(0)
    true = {"ab1": 900.0, "ab2": 1100.0, "ab3": 1300.0, "G": 1200.0, "T": 1000.0}
    anchors = ["ab1", "ab2", "ab3"]
    pairs = [(g, t) for g in anchors for t in anchors]
    pairs += [("G", t) for t in anchors] + [(g, "T") for g in anchors]
    rows = _simulate(true, -80.0, pairs, 4000, rng)
    fit = elo.fit_elo(rows, fixed={"ab1": 900.0})
    for k, v in true.items():
        assert fit["ratings"][k] == pytest.approx(v, abs=25.0), k
    assert fit["role_offset"] == pytest.approx(-80.0, abs=25.0)
    assert fit["ratings"]["ab1"] == 900.0            # the scale anchor stays fixed


def test_fit_handles_perfect_scores_without_diverging():
    rows = [{"goat": "g", "tiger": "t", "goat_score": 1.0, "games": 50},
            {"goat": "g2", "tiger": "t", "goat_score": 0.5, "games": 50}]
    fit = elo.fit_elo(rows, fixed={"g2": 1000.0})
    assert np.isfinite(list(fit["ratings"].values())).all()
    assert fit["ratings"]["g"] > 1000.0 and fit["ratings"]["g"] < 3000.0


def test_bootstrap_ci_covers_the_truth_most_of_the_time():
    rng = np.random.default_rng(1)
    true = {"g_a": 1000.0, "g_b": 1150.0, "t_a": 1000.0, "t_b": 1100.0}
    pairs = [(g, t) for g in ("g_a", "g_b") for t in ("t_a", "t_b")]
    covered = 0
    trials = 12
    for _ in range(trials):
        rows = _simulate(true, -50.0, pairs, 200, rng)
        ci = elo.bootstrap_ci(rows, fixed={"g_a": 1000.0}, n_boot=60, rng=rng)
        lo, hi = ci["g_b"]
        covered += lo <= 1150.0 <= hi
    assert covered >= 9


def test_rows_from_results_builds_score_rows():
    from training.evaluation.play import GameResult

    res = [GameResult("goat", "win", 50, 1, 39, ()), GameResult(None, "cap", 600, 2, 39, ()), GameResult("tiger", "win", 40, 5, None, ())]
    row = elo.row_from_results("G", "T", res)
    assert row == {"goat": "G", "tiger": "T", "goat_score": pytest.approx(0.5), "games": 3}


def test_fit_with_a_fixed_role_offset_rates_a_single_agent_against_anchors():
    rng = np.random.default_rng(3)
    anchors = {"random": 0.0, "ab1": 300.0, "ab2": 600.0, "ab3": 900.0}
    true_agent, offset = 700.0, -60.0
    rows = []
    for a, r in anchors.items():          # the agent plays goat against each tiger anchor
        p = 1 / (1 + 10 ** (-((true_agent - r) + offset) / 400))
        rows.append({"goat": "X", "tiger": a, "goat_score": rng.binomial(2000, p) / 2000, "games": 2000})
    fit = elo.fit_elo(rows, fixed=anchors, role_offset=offset)
    assert fit["ratings"]["X"] == pytest.approx(true_agent, abs=25.0)
    assert fit["role_offset"] == offset


def test_rate_agent_ci_and_saturation():
    from training.analysis import ratings

    ladder = {"ratings": {"random": 0.0, "ab1": 300.0, "ab2": 600.0}, "role_offset": -50.0}
    perfect = {"random": (100, 100), "ab1": (100, 100), "ab2": (100, 100)}
    r = ratings.rate_agent("tiger", perfect, ladder, n_boot=30)
    assert r["rating"] > 600.0 and np.isfinite(r["rating"]) and r["saturated"] is True
    mid = {"random": (98, 100), "ab1": (70, 100), "ab2": (45, 100)}
    r2 = ratings.rate_agent("goat", mid, ladder, n_boot=60)
    assert 300.0 < r2["rating"] < 800.0 and r2["ci"][0] < r2["rating"] < r2["ci"][1] and r2["saturated"] is False
