"""Exact-score teaching: the oracle, repeated and symmetric steps, both roles, and the CLI rules.

The tests that need the exact score's tablebase and fitted values skip when either is absent; the others replace the score by
a stand-in that records the positions it is asked about."""

from __future__ import annotations

import dataclasses
import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training import cotrain, exact_score, exact_values, safety_teaching, selfplay
from training.algorithms.a2c import A2C
from training.baghchal import encoding, rules
from training.baghchal.symmetry import ACT_INV, OBS_INV
from training.baghchal.environment import BaghChalEnv
from training.extension_teaching import BothRoles, SearchTeacher
from training.loops import ActorCriticLoop
from training.safety_teaching import SafetyTeacher, TeachingConfig

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TB_PATH = os.path.join(REPO, "runs", "tablebase", "movement.tb")
VALUES_MANIFEST = os.path.join(REPO, exact_values.DEFAULT_VALUES, exact_values.MANIFEST)
NEEDS_DATA = pytest.mark.skipif(not (os.path.exists(TB_PATH) and os.path.exists(VALUES_MANIFEST)),
                                reason="tablebase or fitted placement values absent")
EXACT = dict(oracle="exact-score")

#: ``TeachingConfig("targeted").as_dict()`` as the code printed it before the exact oracle existed.
OLD_DEFAULT_DICT = {"mode": "targeted", "coefficient": 0.1, "candidates": 64, "batch_size": 16, "withdrawal_fraction": 0.2,
                    "oracle": "one-ply-capture", "replay": "rollout-only", "target_ties": "rollout-order",
                    "auxiliary_updates_per_rollout": 1, "short_batch_policy": "repeat-informative-within-rollout"}


class FakeScore:
    """Stands in for the shared exact score: teaches only the first legal move, and records who was asked."""

    def __init__(self):
        self.asked = []

    def best_set(self, state, legal_mask, margin=0.02):
        self.asked.append((state.current, margin))
        out = np.zeros(len(legal_mask), dtype=bool)
        out[np.flatnonzero(legal_mask)[0]] = True
        return out


@pytest.fixture
def fake_score(monkeypatch):
    fake = FakeScore()
    monkeypatch.setattr(exact_score, "shared", lambda values=exact_values.DEFAULT_VALUES: fake)
    return fake


def tiger_state():
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_mask(state)
    state = encoding.apply_encoded_action(state, int(np.flatnonzero(legal)[0]))
    assert state.current == "tiger"
    return state


def test_default_config_reports_the_same_dictionary():
    config = TeachingConfig("targeted")
    assert list(config.as_dict().items()) == list(OLD_DEFAULT_DICT.items())
    assert (config.oracle, config.margin, config.updates, config.symmetric, config.roles) == ("one-ply-capture", 0.02, 1, False, "goat")
    assert config.values == exact_values.DEFAULT_VALUES


def test_non_default_config_reports_the_new_values():
    config = TeachingConfig("targeted", oracle="exact-score", margin=0.05, updates=4, symmetric=True, roles="both")
    reported = config.as_dict()
    assert reported["oracle"] == "exact-score" and reported["auxiliary_updates_per_rollout"] == 4
    assert (reported["symmetric"], reported["roles"], reported["margin"]) == (True, "both", 0.05)
    assert "updates" not in reported and "values" not in reported
    assert {k: v for k, v in reported.items() if k in OLD_DEFAULT_DICT} == {
        **OLD_DEFAULT_DICT, "oracle": "exact-score", "auxiliary_updates_per_rollout": 4}
    assert "symmetric" not in TeachingConfig("targeted").as_dict()


def test_exact_score_always_reports_its_settings():
    reported = TeachingConfig("targeted", **EXACT).as_dict()
    assert (reported["oracle"], reported["margin"], reported["auxiliary_updates_per_rollout"]) == ("exact-score", 0.02, 1)
    assert (reported["symmetric"], reported["roles"]) == (False, "goat")
    assert "values" not in reported and "updates" not in reported


def test_config_rejects_unusable_settings():
    for bad in (dict(oracle="nonsense"), dict(roles="tiger"), dict(updates=0), dict(margin=-0.1), dict(margin=float("nan")),
                dict(roles="both")):
        with pytest.raises(ValueError):
            TeachingConfig("targeted", **bad)
    TeachingConfig("targeted", roles="both", **EXACT)


def test_oracle_labels_with_the_configured_margin_for_either_mover(fake_score):
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=4, batch_size=2, margin=0.05, **EXACT), 0, 100)
    teacher.begin_rollout(4)
    for state in (rules.create_initial_state(), tiger_state()):
        legal = encoding.get_legal_action_mask(state)
        teacher.observe(0 if state.current == "goat" else 1, state, encoding.encode_state(state), legal)
    assert fake_score.asked == [("goat", 0.05), ("tiger", 0.05)]
    assert teacher.counts["candidate_states"] == 2 and teacher.counts["informative_states"] == 2
    assert teacher.counts["no_safe_states"] == 0


@NEEDS_DATA
def test_exact_oracle_labels_the_best_set():
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=20, batch_size=4, **EXACT), 3, 1000)
    teacher.begin_rollout(20)
    rng = np.random.default_rng(1)
    state, states = rules.create_initial_state(), []
    while len(states) < 20:
        legal = encoding.get_legal_action_mask(state)
        if state.status != "playing" or not legal.any():
            state = rules.create_initial_state()
            continue
        states.append((state, legal))
        state = encoding.apply_encoded_action(state, int(rng.choice(np.flatnonzero(legal))))
    for i, (s, legal) in enumerate(states):
        teacher.observe(i, s, encoding.encode_state(s), legal)
    score = exact_score.shared()
    assert teacher.counts["candidate_states"] == 20 and teacher.counts["no_safe_states"] == 0
    informative = [(s, legal) for s, legal in states if not np.array_equal(score.best_set(s, legal), legal)]
    assert len(teacher._labels) == len(informative) > 0
    for (obs, legal, safe, index), (s, expected_legal) in zip(teacher._labels, informative):
        assert np.array_equal(safe, score.best_set(s, expected_legal)) and np.array_equal(legal, expected_legal)


def winning_capture_state():
    """The tigers to move with four goats already captured and a fifth hanging: the jump wins at once."""
    state = rules.create_initial_state()
    occupancy = [row[:] for row in state.occupancy]
    occupancy[0][1] = "goat-0"
    return dataclasses.replace(state, occupancy=occupancy, pieces={**state.pieces, "goat-0": ("goat", 0, 1)}, current="tiger",
                               goats_placed_total=5, goats_captured=4)


def test_an_immediate_win_is_taught_and_not_filtered(fake_score, monkeypatch):
    state = winning_capture_state()
    legal = encoding.get_legal_action_mask(state)
    wins = [int(a) for a in np.flatnonzero(legal) if encoding.apply_encoded_action(state, int(a)).status == "tigers-win"]
    assert wins
    only_wins = np.zeros(len(legal), dtype=bool)
    only_wins[wins] = True
    monkeypatch.setattr(fake_score, "best_set", lambda s, mask, margin=0.02: only_wins.copy())
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=1, batch_size=1, **EXACT), 0, 100)
    teacher.begin_rollout(1)
    teacher.observe(0, state, encoding.encode_state(state), legal)
    assert np.array_equal(teacher._labels[0][2], only_wins)


@NEEDS_DATA
def test_the_real_score_keeps_the_immediate_win_in_the_label():
    state = winning_capture_state()
    legal = encoding.get_legal_action_mask(state)
    wins = [int(a) for a in np.flatnonzero(legal) if encoding.apply_encoded_action(state, int(a)).status == "tigers-win"]
    assert wins
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=1, batch_size=1, **EXACT), 0, 100)
    teacher.begin_rollout(1)
    teacher.observe(0, state, encoding.encode_state(state), legal)
    labelled = teacher._labels[0][2] if teacher._labels else legal
    assert all(labelled[a] for a in wins)


def algo_and_teacher(**config):
    torch.manual_seed(4)
    algo = A2C(seed=4, lr=1e-2)
    state = rules.create_initial_state()
    obs, legal = encoding.encode_state(state), encoding.get_legal_action_mask(state)
    teacher = SafetyTeacher(TeachingConfig("uniform", candidates=4, batch_size=4, **config), 4, 100)
    teacher.begin_rollout(4)
    for index in range(4):
        teacher.observe(index, state, obs, legal)
    return algo, teacher


def test_updates_repeat_the_auxiliary_step():
    algo, teacher = algo_and_teacher(updates=4)
    selected = teacher.select(algo.actor, algo.device)
    before = teacher.counts["auxiliary_updates"]
    teacher.update(algo, selected)
    assert teacher.counts["auxiliary_updates"] == before + 4
    assert teacher.counts["auxiliary_examples"] == 4 * len(selected[0])
    plain_algo, plain = algo_and_teacher()
    plain.update(plain_algo, plain.select(plain_algo.actor, plain_algo.device))
    assert plain.counts["auxiliary_updates"] == 1
    assert plain._labels == [] and teacher._labels == []


def test_the_default_teacher_draws_no_symmetry():
    _, teacher = algo_and_teacher()
    fresh = np.random.default_rng(4 + 2)
    assert teacher.symmetry_rng.bit_generator.state == fresh.bit_generator.state
    algo, teacher = algo_and_teacher(updates=2)
    state = teacher.symmetry_rng.bit_generator.state
    teacher.update(algo, teacher.select(algo.actor, algo.device))
    assert teacher.symmetry_rng.bit_generator.state == state


def test_symmetric_steps_transform_rows_and_labels(monkeypatch):
    algo, teacher = algo_and_teacher(updates=3, symmetric=True)
    # distinct rows and labels, so a wrong gather cannot pass
    rng = np.random.default_rng(0)
    obs = torch.from_numpy(rng.random((6, 54), dtype=np.float32))
    legal = torch.from_numpy(rng.random((6, 650)) < 0.5)
    safe = legal & torch.from_numpy(rng.random((6, 650)) < 0.5)
    safe[:, 0] = legal[:, 0] = True
    seen, inputs = [], []
    real_actor = algo.actor

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = real_actor.net

        def forward(self, x):
            inputs.append(x.detach().clone())
            return real_actor(x)

    algo.actor = Recorder()
    real_loss = safety_teaching.safe_set_loss
    monkeypatch.setattr(safety_teaching, "safe_set_loss", lambda l, g, s: (seen.append((g.clone(), s.clone())), real_loss(l, g, s))[1])
    teacher._selected_unique_count = 6
    teacher.update(algo, (obs, legal, safe))
    expected = np.random.default_rng(4 + 2)
    assert len(inputs) == 3
    for step in range(3):
        k = torch.from_numpy(expected.integers(8, size=6))
        assert torch.equal(inputs[step], torch.stack([obs[i][OBS_INV[int(k[i])]] for i in range(6)]))
        assert torch.equal(seen[step][0], torch.stack([legal[i][ACT_INV[int(k[i])]] for i in range(6)]))
        assert torch.equal(seen[step][1], torch.stack([safe[i][ACT_INV[int(k[i])]] for i in range(6)]))
        assert (seen[step][1] & ~seen[step][0]).sum() == 0
    assert not torch.equal(inputs[0], inputs[1])


def make_args(*extra, algorithm="ppo"):
    return ["--algorithm", algorithm, "--seed", "100", "--out", "x", *extra]


def test_flags_on_both_command_lines():
    flags = ["--teaching", "targeted", "--teaching-oracle", "exact-score", "--teaching-margin", "0.03", "--teaching-updates", "4",
             "--teaching-symmetric", "--teaching-roles", "both", "--exact-values", "somewhere"]
    for module, algorithm in ((cotrain, "a2c"), (selfplay, "muzero")):
        args = module.parse_args(make_args(*flags, algorithm=algorithm))
        config = module.teaching_config(args)
        assert (config.oracle, config.margin, config.updates, config.symmetric, config.roles, config.values) == (
            "exact-score", 0.03, 4, True, "both", "somewhere")
        default = module.teaching_config(module.parse_args(make_args("--teaching", "targeted", algorithm=algorithm)))
        assert default.as_dict() == TeachingConfig("targeted", coefficient=0.1, candidates=64, batch_size=16,
                                                   withdrawal_fraction=0.2).as_dict()
    with pytest.raises(SystemExit):
        cotrain.parse_args(make_args("--teaching", "targeted", "--teaching-roles", "both"))
    with pytest.raises(SystemExit):
        selfplay.parse_args(make_args("--teaching", "targeted", "--teaching-roles", "both", algorithm="alphazero"))


def test_the_loop_rejects_a_tiger_learner_given_a_goat_only_teacher():
    goat_only = SafetyTeacher(TeachingConfig("targeted"), 0, 100)
    assert goat_only.config.roles == "goat"
    with pytest.raises(ValueError, match="goat learner"):
        ActorCriticLoop(A2C(seed=0), BaghChalEnv(agent_role="tiger", seed=0), horizon=32, teacher=goat_only)
    both = SafetyTeacher(TeachingConfig("targeted", roles="both", **EXACT), 0, 100)
    ActorCriticLoop(A2C(seed=0), BaghChalEnv(agent_role="tiger", seed=0), horizon=32, teacher=both)


def test_both_roles_build_a_tiger_teacher(monkeypatch, tmp_path, fake_score):
    made, loops = [], []

    def record_teacher(config, seed, active_until):
        made.append(seed)
        return SafetyTeacher(config, seed, active_until)

    class RecordingLoop(cotrain.ActorCriticLoop):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            loops.append(self)

    monkeypatch.setattr(cotrain, "SafetyTeacher", record_teacher)
    monkeypatch.setattr(cotrain, "ActorCriticLoop", RecordingLoop)
    out = str(tmp_path / "run")
    cotrain.main(["--algorithm", "ppo", "--seed", "100", "--out", out, "--steps-per-role", "128", "--phase-steps", "64", "--horizon", "32",
                  "--probe-games", "0", "--teaching", "targeted", "--teaching-candidates", "8", "--teaching-batch-size", "4",
                  "--teaching-oracle", "exact-score", "--teaching-roles", "both", "--teaching-updates", "2",
                  "--withdrawal-fraction", "0"])
    by_role = {loop.env.agent_role: loop for loop in loops}
    assert by_role["tiger"].teacher is not None and by_role["goat"].teacher is not None
    assert made == [100 * 1000 + 1 + 20, 100 * 1000 + 2 + 26]
    assert {mover for mover, _ in fake_score.asked} == {"goat", "tiger"}
    assert by_role["tiger"].teacher.counts["auxiliary_updates"] > 0 and by_role["tiger"].teacher.counts["auxiliary_updates"] % 2 == 0
    tiger = max(glob.glob(os.path.join(out, "checkpoints", "tiger_step*.pt")), key=lambda p: int(p.split("step")[-1][:-3]))
    assert torch.load(tiger)["meta"]["teaching_counts"]["candidate_states"] > 0
    with open(os.path.join(out, "done.json")) as handle:
        assert set(json.load(handle)["teaching"]) == {"goat", "tiger"}


def test_the_default_run_builds_only_the_goat_teacher(monkeypatch, tmp_path):
    loops = []

    class RecordingLoop(cotrain.ActorCriticLoop):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            loops.append(self)

    monkeypatch.setattr(cotrain, "ActorCriticLoop", RecordingLoop)
    out = str(tmp_path / "run")
    cotrain.main(["--algorithm", "ppo", "--seed", "100", "--out", out, "--steps-per-role", "64", "--phase-steps", "64", "--horizon", "32",
                  "--probe-games", "0", "--teaching", "targeted", "--teaching-candidates", "8", "--teaching-batch-size", "4"])
    by_role = {loop.env.agent_role: loop for loop in loops}
    assert by_role["goat"].teacher is not None and by_role["tiger"].teacher is None
    with open(os.path.join(out, "done.json")) as handle:
        assert "auxiliary_updates" in json.load(handle)["teaching"]


class Decisions:
    """A few decisions of both movers, in the form the search drivers report them."""

    def __init__(self, agent):
        self.agent, self.counters = agent, {"goat": 0, "tiger": 0}

    def play(self, teacher, plies=8):
        state = rules.create_initial_state()
        for _ in range(plies):
            legal = encoding.get_legal_action_mask(state)
            self.counters[state.current] += 1
            teacher.on_decision(state, encoding.encode_state(state), legal, True, dict(self.counters), self.agent)
            state = encoding.apply_encoded_action(state, int(np.flatnonzero(legal)[0]))


def search_agent():
    policy = torch.nn.Sequential(torch.nn.Linear(54, 650))
    return SimpleNamespace(policy=policy, optimizer=torch.optim.SGD(policy.parameters(), lr=0.01), device="cpu")


def test_search_teacher_only_teaches_its_role(fake_score):
    config = TeachingConfig("uniform", candidates=2, batch_size=2, **EXACT)
    teacher = SearchTeacher(config, 5, 100, block_size=2, role="tiger")
    Decisions(search_agent()).play(teacher)
    assert {mover for mover, _ in fake_score.asked} == {"tiger"}
    assert teacher.counts["candidate_states"] == len(fake_score.asked) > 0
    assert teacher.counts["auxiliary_updates"] > 0


def test_search_teacher_defaults_to_the_goat(fake_score):
    teacher = SearchTeacher(TeachingConfig("uniform", candidates=2, batch_size=2, **EXACT), 5, 100, block_size=2)
    Decisions(search_agent()).play(teacher)
    assert {mover for mover, _ in fake_score.asked} == {"goat"}


def test_selfplay_builds_a_teacher_per_role_with_their_seeds(monkeypatch):
    made = []

    class Recording(SearchTeacher):
        def __init__(self, config, seed, active_until, block_size=512, role="goat"):
            made.append((seed, role, block_size))
            super().__init__(config, seed, active_until, block_size, role)

    monkeypatch.setattr(selfplay, "SearchTeacher", Recording)
    args = selfplay.parse_args(make_args("--teaching", "targeted", "--teaching-oracle", "exact-score", "--teaching-roles", "both",
                                         "--teaching-block-size", "64", algorithm="alphazero"))
    teacher = selfplay.make_teacher(args, selfplay.teaching_config(args), 1000)
    assert isinstance(teacher, BothRoles)
    assert made == [(100 * 1000 + 21, "goat", 64), (100 * 1000 + 28, "tiger", 64)]
    assert set(teacher.snapshot()) == {"goat", "tiger"}
    made.clear()
    args = selfplay.parse_args(make_args("--teaching", "targeted", algorithm="alphazero"))
    single = selfplay.make_teacher(args, selfplay.teaching_config(args), 1000)
    assert made == [(100 * 1000 + 21, "goat", 512)] and "candidate_states" in single.snapshot()
    assert selfplay.make_teacher(selfplay.parse_args(make_args(algorithm="alphazero")), TeachingConfig(), 1000) is None


@pytest.mark.parametrize("algorithm", ["alphazero", "muzero"])
def test_selfplay_teaches_both_roles_end_to_end(algorithm, tmp_path, fake_score):
    out = str(tmp_path / algorithm)
    selfplay.main(["--algorithm", algorithm, "--seed", "7", "--out", out, "--steps-per-role", "24", "--checkpoint-steps", "24",
                   "--sims", "4", "--hidden", "16", "--batch-size", "8", "--games-per-iter", "2", "--train-steps-per-iter", "2",
                   "--probe-games", "0", "--teaching", "targeted", "--teaching-candidates", "4", "--teaching-batch-size", "2",
                   "--teaching-block-size", "4", "--teaching-oracle", "exact-score", "--teaching-roles", "both",
                   "--teaching-updates", "2", "--withdrawal-fraction", "0"])
    assert {mover for mover, _ in fake_score.asked} == {"goat", "tiger"}
    meta = torch.load(glob.glob(os.path.join(out, "checkpoints", "net_step*.pt"))[0])["meta"]
    assert set(meta["teaching_counts"]) == {"goat", "tiger"}
    for counts in meta["teaching_counts"].values():
        assert counts["candidate_states"] > 0 and counts["auxiliary_updates"] % 2 == 0
    assert meta["teaching"]["roles"] == "both"
    manifest = json.load(open(os.path.join(out, "manifest.json")))
    assert manifest["supervision"]["query_scope"] == "real searched goat and tiger roots"


def test_the_manifest_query_scope_of_goat_teaching_is_unchanged(tmp_path):
    out = str(tmp_path / "alphazero")
    selfplay.main(["--algorithm", "alphazero", "--seed", "7", "--out", out, "--steps-per-role", "12", "--checkpoint-steps", "12",
                   "--sims", "2", "--hidden", "16", "--batch-size", "8", "--games-per-iter", "1", "--train-steps-per-iter", "1",
                   "--probe-games", "0", "--teaching", "targeted", "--teaching-candidates", "4", "--teaching-batch-size", "2",
                   "--teaching-block-size", "4"])
    assert json.load(open(os.path.join(out, "manifest.json")))["supervision"]["query_scope"] == "real searched goat roots"


def test_the_manifest_command_line_lists_teaching_options_only_when_set():
    args = cotrain.parse_args(make_args("--teaching", "targeted"))
    assert not {k for k in cotrain.cli_record(args) if k.startswith("teaching_") and k in cotrain.TEACHING_DEFAULTS}
    assert "exact_values" not in cotrain.cli_record(args)
    args = cotrain.parse_args(make_args("--teaching", "targeted", "--teaching-oracle", "exact-score", "--teaching-updates", "4"))
    recorded = cotrain.cli_record(args)
    assert (recorded["teaching_oracle"], recorded["teaching_updates"], recorded["exact_values"]) == (
        "exact-score", 4, exact_values.DEFAULT_VALUES)
    assert "teaching_roles" not in recorded
