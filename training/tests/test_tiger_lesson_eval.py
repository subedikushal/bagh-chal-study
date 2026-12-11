"""Unit tests for training.tiger_lesson_eval."""

from __future__ import annotations

from training.tiger_lesson_eval import accept


def _base_inputs():
    return (
        {"difference": 80.0, "ci_lo": 60.0, "ci_hi": 100.0},
        {"before": 0.35, "after": 0.50, "difference": 0.15, "ci_lo": 0.10, "ci_hi": 0.20, "games": 800},
        {"before": 0.90, "after": 0.10},
        {"before": 2, "after": 0},
        {"published": {"drop": 19.8, "half": 1.2}, "tiger1": {"drop": 12.0, "half": 1.0}},
        {"before": 0.35, "after": 0.52, "difference": 0.17, "ci_lo": 0.13, "ci_hi": 0.21, "games": 500},
    )


def test_accept_passes_when_all_five_hold():
    res = accept(*_base_inputs())
    assert res["accepted"] is True
    assert all(res[c]["pass"] for c in "abcde")


def test_accept_rejects_each_failing_condition():
    # (a) heldout CI crosses 0
    args = list(_base_inputs())
    args[0] = {"difference": 5.0, "ci_lo": -2.0, "ci_hi": 12.0}
    res = accept(*args)
    assert not res["a"]["pass"] and not res["accepted"]

    # (c) trap capture rate rises
    args = list(_base_inputs())
    args[2] = {"before": 0.50, "after": 0.60}
    res = accept(*args)
    assert not res["c"]["pass"] and not res["accepted"]

    # (c) missed 5th capture rises
    args = list(_base_inputs())
    args[3] = {"before": 0, "after": 1}
    res = accept(*args)
    assert not res["c"]["pass"] and not res["accepted"]

    # (d) tiger class-drop rises
    args = list(_base_inputs())
    args[4] = {"published": {"drop": 18.0, "half": 1.2}, "tiger1": {"drop": 18.2, "half": 1.2}}
    res = accept(*args)
    assert not res["d"]["pass"] and not res["accepted"]

    # (e) headline CI crosses 0
    args = list(_base_inputs())
    args[5] = {"before": 0.40, "after": 0.41, "difference": 0.01, "ci_lo": -0.02, "ci_hi": 0.04, "games": 500}
    res = accept(*args)
    assert not res["e"]["pass"] and not res["accepted"]
