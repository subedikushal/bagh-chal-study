"""Internalized safety must change the network, never the rollout action mask."""

import json

import numpy as np
import pytest
import torch

from training import cotrain
from training.algorithms.a2c import A2C
from training.algorithms.common import load_checkpoint
from training.baghchal import encoding, rules, safe_mask
from training.baghchal.environment import BaghChalEnv
from training.loops import ActorCriticLoop
from training.safety_teaching import SafetyTeacher, TeachingConfig, safe_set_loss


def test_raw_safe_set_distinguishes_no_safe_from_tactical_fallback(monkeypatch):
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_mask(state)
    raw = safe_mask.safe_goat_action_mask(state, legal)
    expected = {a for a in np.flatnonzero(legal) if safe_mask.is_safe_goat_action(state, int(a))}
    assert set(np.flatnonzero(raw)) == expected
    assert 1 not in expected and expected
    monkeypatch.setattr(safe_mask, "is_safe_goat_action", lambda *_: False)
    assert not safe_mask.safe_goat_action_mask(state, legal).any()
    assert np.array_equal(safe_mask.tactical_goat_mask(state, legal), legal)


def test_safe_loss_has_exact_legal_normalization_and_directional_gradient():
    logits = torch.tensor([[0., 0., 1000.]], requires_grad=True)
    legal = torch.tensor([[True, True, False]])
    safe = torch.tensor([[False, True, False]])
    loss = safe_set_loss(logits, legal, safe)
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    assert logits.grad[0, 0] > 0 and logits.grad[0, 1] < 0 and logits.grad[0, 2] == 0


def test_safe_loss_remains_finite_for_extremely_low_safe_mass():
    logits = torch.tensor([[1000., -1000.]], requires_grad=True)
    legal = torch.ones_like(logits, dtype=torch.bool)
    safe = torch.tensor([[False, True]])
    loss = safe_set_loss(logits, legal, safe)
    loss.backward()
    assert loss.item() == pytest.approx(2000) and torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):
        safe_set_loss(logits, legal, torch.zeros_like(safe))
    with pytest.raises(ValueError, match="finite"):
        safe_set_loss(torch.tensor([[float("nan"), 0.]]), legal, safe)


def test_teaching_update_increases_unassisted_safe_mass_without_touching_critic_or_steps():
    torch.manual_seed(4)
    algo = A2C(seed=4, lr=1e-2)
    state = rules.create_initial_state()
    obs, legal = encoding.encode_state(state), encoding.get_legal_action_mask(state)
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=4, batch_size=4), 4, 100)
    teacher.begin_rollout(4)
    for index in range(4):
        teacher.observe(index, state, obs, legal)
    selected = teacher.select(algo.actor, algo.device)
    before = safe_set_loss(algo.actor(selected[0]), *selected[1:]).item()
    critic = [p.detach().clone() for p in algo.critic.parameters()]
    generator = algo.generator.get_state().clone()
    teacher.update(algo, selected)
    assert safe_set_loss(algo.actor(selected[0]), *selected[1:]).item() < before
    assert all(torch.equal(a, b) for a, b in zip(critic, algo.critic.parameters()))
    assert torch.equal(generator, algo.generator.get_state()) and algo.steps == 0
    assert teacher.counts["candidate_states"] == 4 and teacher.counts["auxiliary_updates"] == 1


def test_targeting_orders_by_preupdate_unsafe_mass_and_breaks_ties_by_rollout_order():
    teacher = SafetyTeacher(TeachingConfig("targeted", candidates=3, batch_size=2), 5, 100)
    teacher._labels = [(np.array([x], np.float32), np.array([True, True]), np.array([False, True]), i)
                       for i, x in enumerate([0., 4., 4.])]

    class Actor(torch.nn.Module):
        def forward(self, x):
            return torch.cat((x, torch.zeros_like(x)), dim=1)

    selected = teacher.select(Actor(), "cpu")
    assert selected[0][:, 0].tolist() == [4., 4.]
    teacher.config = TeachingConfig("targeted", candidates=3, batch_size=1)
    # Distinct second feature makes stable tie selection observable.
    teacher._labels[1] = (np.array([4., 1.], np.float32), *teacher._labels[1][1:])
    teacher._labels[2] = (np.array([4., 2.], np.float32), *teacher._labels[2][1:])
    teacher._labels[0] = (np.array([0., 0.], np.float32), *teacher._labels[0][1:])

    class FirstFeature(Actor):
        def forward(self, x):
            return super().forward(x[:, :1])

    assert teacher.select(FirstFeature(), "cpu")[0][0, 1].item() == 1


def test_teacher_queries_only_candidates_and_records_uninformative_states(monkeypatch):
    state = rules.create_initial_state()
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=4, batch_size=2), 0, 10)
    teacher.begin_rollout(10)
    legal = encoding.get_legal_action_mask(state)
    monkeypatch.setattr("training.safety_teaching.safe_goat_action_mask", lambda s, mask: np.zeros_like(mask))
    for index in range(10):
        teacher.observe(index, state, encoding.encode_state(state), legal)
    assert teacher.counts["candidate_states"] == teacher.counts["no_safe_states"] == 4
    assert teacher.counts["transition_queries"] == 4 * int(legal.sum())
    assert teacher.select(None, "cpu") is None
    assert teacher.counts["empty_batches"] == 1


@pytest.mark.parametrize("mode", ["uniform", "targeted"])
def test_short_pools_reuse_informative_labels_to_keep_auxiliary_batch_budget_fixed(mode):
    torch.manual_seed(0)
    algo = A2C(seed=0)
    teacher = SafetyTeacher(TeachingConfig(mode, candidates=4, batch_size=4), 0, 10)
    teacher.begin_rollout(1)
    state = rules.create_initial_state()
    teacher.observe(0, state, encoding.encode_state(state), encoding.get_legal_action_mask(state))
    selected = teacher.select(algo.actor, algo.device)
    assert len(selected[0]) == 4
    teacher.update(algo, selected)
    assert teacher.counts["auxiliary_examples"] == 4 and teacher.counts["unique_auxiliary_examples"] == 1
    assert teacher.counts["short_batches"] == 1


def test_withdrawal_stops_all_labels_and_exact_budget_does_not_overshoot():
    torch.manual_seed(0)
    algo = A2C(seed=0)
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=4, batch_size=2), 0, 37)
    loop = ActorCriticLoop(algo, BaghChalEnv(seed=0), horizon=32, teacher=teacher)
    loop.run(37)
    counts = teacher.snapshot()
    loop.run(12)
    assert algo.steps == 49
    assert teacher.snapshot() == counts


@pytest.mark.parametrize("algorithm", ["ppo", "a2c"])
@pytest.mark.parametrize("mode", ["ordinary", "uniform", "targeted"])
def test_cotrain_saves_recipe_exact_steps_and_retention_checkpoint(tmp_path, algorithm, mode):
    out = tmp_path / f"{algorithm}-{mode}"
    cotrain.main(["--algorithm", algorithm, "--seed", "200", "--steps-per-role", "80", "--phase-steps", "50",
                  "--horizon", "32", "--max-plies", "60", "--probe-games", "0", "--out", str(out),
                  "--teaching", mode, "--teaching-candidates", "8", "--teaching-batch-size", "4",
                  "--protocol-hash", "a" * 64, "--arm", f"role-test-{mode}"])
    manifest, done = json.loads((out / "manifest.json").read_text()), json.loads((out / "done.json").read_text())
    assert manifest["teaching"]["mode"] == mode and manifest["goat_mask"] == "legal"
    assert done["steps"] == {"goat": 80, "tiger": 80}
    assert (out / "checkpoints/goat_step64.pt").exists()
    final = load_checkpoint(str(out / "checkpoints/goat_step80.pt"))
    tiger = load_checkpoint(str(out / "checkpoints/tiger_step80.pt"))
    assert "teaching_counts" not in tiger.meta
    if mode != "ordinary":
        withdrawal = load_checkpoint(str(out / "checkpoints/goat_step64.pt"))
        assert withdrawal.meta["teaching_counts"] == final.meta["teaching_counts"]
        assert done["teaching"]["auxiliary_updates"] > 0
    with pytest.raises(SystemExit, match="overwrite"):
        cotrain.main(["--algorithm", algorithm, "--seed", "200", "--out", str(out)])


def test_unsupported_teaching_is_rejected_before_writing(tmp_path):
    for extra in (["--algorithm", "ppo", "--goat-mask", "tactical"],):
        with pytest.raises(SystemExit):
            cotrain.main([*extra, "--seed", "200", "--teaching", "targeted", "--out", str(tmp_path / "bad")])
    assert not (tmp_path / "bad").exists()
