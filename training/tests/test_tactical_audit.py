import numpy as np
import pytest

from training.baghchal import encoding, rules
from training.evaluation import tactical_audit as audit


def test_shared_audit_measures_unassisted_error_and_exact_denominator():
    state = rules.create_initial_state()
    logits = np.zeros(650)
    logits[1] = 50  # legal placement next to the corner tiger, available for capture
    counters = audit.TacticalCounters()
    assert counters.observe(state, logits) == 1
    row = counters.summary()["placement"]
    assert row["states"] == row["eligible"] == 1
    assert row["unsafe_greedy_rate"] == 1 and row["no_safe_fraction"] == 0
    assert row["mean_unsafe_mass"] == pytest.approx(1)
    assert counters.summary()["movement"]["unsafe_greedy_rate"] is None


def test_no_safe_states_are_excluded_from_avoidable_error_denominator(monkeypatch):
    monkeypatch.setattr(audit, "safe_goat_action_mask", lambda s, mask: np.zeros_like(mask))
    counters = audit.TacticalCounters()
    counters.observe(rules.create_initial_state(), np.zeros(650))
    row = counters.summary()["placement"]
    assert row["states"] == row["no_safe"] == 1 and row["eligible"] == 0
    assert row["unsafe_greedy_rate"] is None and row["no_safe_fraction"] == 1


def test_position_roundtrip_and_symmetry_partition_preserve_role_phase_and_reserves():
    state = encoding.apply_encoded_action(rules.create_initial_state(), 1)
    row = audit.position_row(state)
    restored = audit.position_state(row)
    assert np.array_equal(encoding.encode_state(state), encoding.encode_state(restored))
    reflected = {**row, "goats": 1 << 3}  # reflect (0,1) to (0,3)
    assert audit.symmetry_group(row) == audit.symmetry_group(reflected)
    assert audit.symmetry_group(row) != audit.symmetry_group({**row, "side": "goat"})


def test_invalid_policy_logits_fail_the_audit():
    with pytest.raises(ValueError):
        audit.TacticalCounters().observe(rules.create_initial_state(), np.full(650, np.nan))


def test_frozen_tiger_match_records_identity_and_unassisted_trajectory(tmp_path):
    from training import cotrain
    from training.evaluation.agents import list_checkpoints

    out = tmp_path / "a2c"
    cotrain.main(["--algorithm", "a2c", "--seed", "200", "--steps-per-role", "8", "--phase-steps", "8",
                  "--horizon", "8", "--probe-games", "0", "--out", str(out)])
    refs = list_checkpoints(str(out))
    goat, tiger = next(r for r in refs if r.role == "goat"), next(r for r in refs if r.role == "tiger")
    rows = audit.evaluate(goat, [{**audit.position_row(rules.create_initial_state()), "split": "development"}],
                          positions_hash="a" * 64, opponents=[], games=1, namespace="test-frozen",
                          frozen_tigers=[tiger.path])
    assert rows[0]["positions_partition"] == "development"
    assert rows[1]["opponent"] == "frozen-a2c-s200-step8"
    assert rows[1]["opponent_checkpoint_sha256"] == audit.sha256_file(tiger.path)
    assert rows[1]["goat_mask"] == "legal" and rows[1]["games"] == 1
