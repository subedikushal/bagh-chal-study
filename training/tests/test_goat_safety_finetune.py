"""The goat safety fine-tune: targets, opponents, the output run directory and a tiny end-to-end run.

Everything runs on a stub score (``mover_scores`` and ``best_set`` only) and tiny random networks, so no tablebase is needed."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from training import exact_score, goat_safety_finetune as gsf
from training.algorithms.alphazero import PolicyValueNet
from training.algorithms.common import PolicyNet, load_checkpoint, save_checkpoint
from training.baghchal import encoding, rules
from training.evaluation.agents import list_checkpoints, make_player
from training.evaluation.anchors import ANCHORS

HANG = 1      # placing a goat at (0, 1) next to the tiger at (0, 0) with (0, 2) empty: the tiger can jump it


class StubScore:
    """The mover's score is a fixed function of the move id; ``best_set`` is the real one."""

    best_set = exact_score.ExactScore.best_set

    def __init__(self, values=None):
        self.values = values or {}

    def mover_scores(self, state, legal_ids):
        return np.array([self.values.get(int(a), (int(a) % 7) / 100.0) for a in legal_ids], dtype=float)


def initial():
    state = rules.create_initial_state()
    return state, encoding.get_legal_action_mask(state).astype(bool)


def test_hanging_moves_are_removed_from_the_allowed_set():
    state, legal = initial()
    assert legal[HANG] and not encoding.apply_encoded_action(state, HANG).status != "playing"
    # the exact score loves the hanging move; the best safe move scores 0.5, one within the margin 0.49, one outside 0.4
    score = StubScore({HANG: 0.9, 12: 0.5, 13: 0.49, 14: 0.4})
    safe, allowed = gsf.allowed_set(state, legal, score, margin=0.02)
    assert not safe[HANG] and not allowed[HANG]
    assert allowed[12] and allowed[13] and not allowed[14]
    assert (allowed <= safe).all() and (safe <= legal).all()
    assert set(np.flatnonzero(allowed)) == {12, 13} | {a for a in np.flatnonzero(safe) if score.mover_scores(state, [a])[0] >= 0.48}


def test_without_a_safe_move_the_allowed_set_is_the_best_set_over_the_legal_moves(monkeypatch):
    state, legal = initial()
    monkeypatch.setattr(gsf, "safe_goat_action_mask", lambda s, m: np.zeros_like(m))
    score = StubScore({HANG: 0.9, 12: 0.5})
    safe, allowed = gsf.allowed_set(state, legal, score, margin=0.02)
    assert not safe.any()
    assert np.array_equal(allowed, score.best_set(state, legal, 0.02)) and allowed[HANG]


def test_target_is_the_original_policy_restricted_to_the_allowed_set_and_renormalised():
    logits0 = torch.tensor([[2.0, 1.0, 0.0, 3.0, -1.0]])
    legal = torch.tensor([[True, True, True, True, False]])
    allowed = torch.tensor([[True, False, True, False, False]])
    target = gsf.target_distribution(logits0, legal, allowed)
    p0 = torch.softmax(logits0[0, :4], 0)
    expected = torch.tensor([p0[0], 0, p0[2], 0, 0]) / (p0[0] + p0[2])
    assert torch.allclose(target[0], expected, atol=1e-6) and target.sum().item() == pytest.approx(1.0)
    assert target[0, 3] == 0 and target[0, 4] == 0        # the argmax of p0 (not allowed) and the illegal move get nothing
    with pytest.raises(ValueError):
        gsf.target_distribution(logits0, legal, torch.tensor([[False, False, False, False, True]]))


def test_target_is_uniform_over_the_allowed_set_when_the_original_gives_it_almost_no_mass():
    logits0 = torch.tensor([[0.0, 0.0, 40.0]])
    legal = torch.ones(1, 3, dtype=torch.bool)
    allowed = torch.tensor([[True, True, False]])
    target = gsf.target_distribution(logits0, legal, allowed)
    assert torch.allclose(target, torch.tensor([[0.5, 0.5, 0.0]]))


def test_tiger_target_is_the_original_policy():
    logits0 = torch.randn(4, 650)
    legal = torch.rand(4, 650) < 0.1
    legal[:, 0] = True
    target = gsf.target_distribution(logits0, legal, legal)
    expected = torch.softmax(logits0.masked_fill(~legal, -torch.inf), 1)
    assert torch.allclose(target, expected, atol=1e-6)
    # matching it exactly costs nothing beyond its own entropy, and the KL to it is zero
    assert gsf.kl_to_original(logits0, logits0, legal).abs().max() < 1e-9


def test_cross_entropy_gradient_pushes_mass_onto_the_target():
    logits = torch.zeros(1, 3, requires_grad=True)
    legal = torch.tensor([[True, True, True]])
    target = torch.tensor([[0.0, 1.0, 0.0]])
    loss = gsf.cross_entropy(logits, legal, target).sum()
    assert loss.item() == pytest.approx(np.log(3))
    loss.backward()
    assert logits.grad[0, 1] < 0 < logits.grad[0, 0]


def test_anchors_are_never_opponents():
    assert not set(gsf.OPPONENTS) & {a for a in ANCHORS if a.startswith("ab")}
    for name in ("ab1", "ab2", "ab3", "ab4", "ab5", "ab6", "ab3r"):
        with pytest.raises(ValueError):
            gsf.check_opponents([name])
        with pytest.raises(ValueError):
            gsf.Settings(algorithm="ppo", seed=1, opponents=(name,))
        with pytest.raises(ValueError):
            gsf.make_opponent(name, gsf.Settings(algorithm="ppo", seed=1), lambda: None)
    # the pool's own uniform tiger is allowed; it is not the ladder's anchor (that one comes from make_anchor)
    assert type(gsf.make_opponent("random", gsf.Settings(algorithm="ppo", seed=1), lambda: None)).__name__ == "RandomOpponent"


def test_held_out_split_is_deterministic_and_about_the_requested_fraction():
    keys = [("goat", i.to_bytes(4, "little")) for i in range(5000)]
    flags = [gsf.is_heldout(7, k, 0.1) for k in keys]
    assert flags == [gsf.is_heldout(7, k, 0.1) for k in keys]
    assert 0.07 < np.mean(flags) < 0.13
    assert flags != [gsf.is_heldout(8, k, 0.1) for k in keys]


def tiny_run(root, algorithm: str):
    """A source run with random tiny networks: a manifest, the final goat checkpoint and (PPO) a tiger checkpoint."""
    run = os.path.join(root, algorithm, "seed1")
    ck = os.path.join(run, "checkpoints")
    os.makedirs(ck)
    torch.manual_seed(0)
    meta = {"algorithm": algorithm, "hidden": 16, "potential": "exact", "cpu_seconds": 1.0, "wall_seconds": 1.0}
    if algorithm == "alphazero":
        net = PolicyValueNet(hidden=16)
        torch.save({"net_state": net.state_dict(), "step": 7, "meta": meta}, os.path.join(ck, "net_step7.pt"))
    else:
        for role in ("goat", "tiger"):
            save_checkpoint(os.path.join(ck, f"{role}_step10.pt"), PolicyNet(hidden=16), 10, {**meta, "role": role},
                            critic=None)
    manifest = {"kind": "x", "arm": "exact-guided", "algorithm": algorithm, "seed": 1, "goat_mask": "legal", "reward": "competitive",
                "potential": "exact", "hyperparameters": {"lr": 1}, "steps_per_role": 10, "max_plies": 600}
    with open(os.path.join(run, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return run


def settings_for(tmp_path, algorithm):
    tiny_run(str(tmp_path / "src"), algorithm)
    return gsf.Settings(algorithm=algorithm, seed=1, runs=str(tmp_path / "src"), out=str(tmp_path / "out"), rounds=2,
                        games_per_round=6, epochs=2, lr=1e-2, batch_size=32, workers=1, max_plies=60,
                        opponents=("random", "capture", "exact-greedy"), published={})


@pytest.mark.parametrize("algorithm", ["ppo", "alphazero"])
def test_tiny_end_to_end_run_writes_a_loadable_run_directory(tmp_path, algorithm):
    s = settings_for(tmp_path, algorithm)
    manifest = gsf.run(s, score_factory=StubScore, log=lambda *_: None)
    run = s.run_dir
    assert manifest["arm"] == "exact-guided-safety" and manifest["algorithm"] == algorithm and manifest["goat_mask"] == "legal"
    assert manifest["potential"] == "exact"
    ft = manifest["finetune"]
    assert len(ft["rounds"]) == 2 and ft["source"]["sha256"] == gsf.sha256_file(ft["source"]["checkpoint"])
    counts = ft["state_counts"]
    assert counts["states"] == counts["goat"] + counts["tiger"] == counts["train"] + counts["heldout"]
    assert counts["states"] == sum(r["new_goat_states"] + r["new_tiger_states"] for r in ft["rounds"])
    assert (counts["tiger"] > 0) == (algorithm == "alphazero")
    assert json.load(open(os.path.join(run, "manifest.json"))) == manifest
    # the evaluation code reads the run as it reads an original one
    refs = list_checkpoints(run)
    assert all(r.arm == "exact-guided-safety" and r.seed == 1 and r.goat_mask == "legal" for r in refs)
    roles = {r.role for r in refs}
    assert roles == ({"both"} if algorithm == "alphazero" else {"goat", "tiger"})
    goat_ref = next(r for r in refs if r.role in ("goat", "both"))
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    assert make_player(goat_ref, "goat", "greedy").act(state, legal, np.random.default_rng(0)) in legal
    assert make_player(goat_ref, "goat", "greedy+tactical").act(state, legal, np.random.default_rng(0)) in legal
    tiger_ref = next(r for r in refs if r.role in ("tiger", "both"))
    tiger_state = encoding.apply_encoded_action(state, 12)
    assert make_player(tiger_ref, "tiger", "greedy").act(tiger_state, encoding.get_legal_action_ids(tiger_state),
                                                          np.random.default_rng(0)) in encoding.get_legal_action_ids(tiger_state)
    # same checkpoint format as the source, with only the policy or network state replaced
    src = torch.load(ft["source"]["checkpoint"], map_location="cpu")
    out = torch.load(goat_ref.path, map_location="cpu")
    key = "net_state" if algorithm == "alphazero" else "policy_state"
    assert out.keys() == src.keys() and out["meta"] == src["meta"] and out["step"] == src["step"]
    assert any(not torch.equal(out[key][k], src[key][k]) for k in src[key])
    if algorithm == "alphazero":      # only the trunk and the policy head train; the value head stays as it was
        assert all(torch.equal(out[key][k], src[key][k]) for k in src[key] if k.startswith("value_head"))
        assert any(not torch.equal(out[key][k], src[key][k]) for k in src[key] if k.startswith("trunk"))
    else:                             # the tiger is the published file, byte for byte
        assert ft["tiger_checkpoint"]["unchanged"]
        assert gsf.sha256_file(os.path.join(run, "checkpoints", "tiger_step10.pt")) == ft["tiger_checkpoint"]["source_sha256"]


def test_a_second_run_into_the_same_directory_is_refused(tmp_path):
    s = settings_for(tmp_path, "ppo")
    gsf.run(s, score_factory=StubScore, log=lambda *_: None)
    with pytest.raises(FileExistsError):
        gsf.run(s, score_factory=StubScore, log=lambda *_: None)


def test_run_is_reproducible_from_its_settings(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = gsf.run(settings_for(tmp_path / "a", "ppo"), score_factory=StubScore, log=lambda *_: None)
    b = gsf.run(settings_for(tmp_path / "b", "ppo"), score_factory=StubScore, log=lambda *_: None)
    pa = load_checkpoint(a["finetune"]["output_checkpoint"]["path"]).policy.state_dict()
    pb = load_checkpoint(b["finetune"]["output_checkpoint"]["path"]).policy.state_dict()
    assert a["finetune"]["state_counts"] == b["finetune"]["state_counts"]
    assert all(torch.equal(pa[k], pb[k]) for k in pa)


# ----------------------------------------------------------------------------------------------------------------------
# lesson 2: avoiding double threats

FORK_LINE = (3, 127)      # goat on (0, 3), the tiger's reply; now placements 11, 12 and 13 are one-ply safe but allow a fork
NO_FREE_LINE = (11, 540)  # goat on (2, 1), the tiger's reply; now every legal placement allows a fork


def play(line):
    state = rules.create_initial_state()
    for a in line:
        state = encoding.apply_encoded_action(state, a)
    return state


def forked_by_brute_force(state, action: int) -> bool:
    """The two-ply test written out: some tiger reply leaves every goat move unsafe."""
    from training.baghchal.safe_mask import is_safe_goat_action
    child = encoding.apply_encoded_action(state, action)
    for reply in encoding.get_legal_action_ids(child):
        after = encoding.apply_encoded_action(child, int(reply))
        moves = encoding.get_legal_action_ids(after) if after.status == "playing" and after.current == "goat" else []
        if len(moves) and all(not is_safe_goat_action(after, int(m)) for m in moves):
            return True
    return False


class ClassStubScore(StubScore):
    """The stub score with a result class: every position is a draw unless listed by the move that reached it."""

    def __init__(self, values=None, classes=None):
        super().__init__(values)
        self.classes = classes or {}

    def result_class(self, state):
        return 0


def test_a_one_ply_safe_placement_can_allow_a_fork():
    from training.baghchal.safe_mask import is_safe_goat_action
    state = play(FORK_LINE)
    assert state.current == "goat" and state.status == "playing"
    for a in (11, 12, 13):
        assert is_safe_goat_action(state, a) and gsf.allows_fork(state, a) and forked_by_brute_force(state, a)
    legal = encoding.get_legal_action_mask(state).astype(bool)
    forks = gsf.fork_mask(state, legal)
    assert all(forks[a] == forked_by_brute_force(state, int(a)) for a in np.flatnonzero(legal))
    assert (legal & ~forks).any() and not forks[~legal].any()


def test_a_position_without_a_fork_free_move():
    state = play(NO_FREE_LINE)
    legal = encoding.get_legal_action_mask(state).astype(bool)
    assert gsf.fork_mask(state, legal)[legal].all()
    labels = gsf.lesson2_labels(state, legal, ClassStubScore({12: 0.5, 13: 0.49, 14: 0.4}), margin=0.02)
    assert labels["safe"][[12, 13, 14]].all()
    assert labels["tier"] == 1 and not labels["free"].any()            # safe moves exist, and every one of them allows a fork
    assert labels["allowed"][12] and labels["allowed"][13] and not labels["allowed"][14]
    assert (labels["allowed"] <= labels["keep"] & labels["safe"]).all() and (labels["keep"] <= legal).all()


def test_lesson2_allowed_set_keeps_the_class_then_stays_safe_then_avoids_forks():
    n = 6
    legal = np.array([1, 1, 1, 1, 1, 0], bool)
    classes = np.array([0, 0, 0, 0, -1, 1])           # move 4 gives up the draw; move 5 is illegal and ignored
    forks = np.array([1, 0, 0, 0, 0, 0], bool)
    safe = np.array([1, 0, 1, 1, 1, 1], bool)
    scores = np.array([0.9, 0.8, 0.5, 0.49, 0.95, 1.0])
    keep, free, allowed, tier = gsf.lesson2_allowed(legal, classes, forks, safe, scores, 0.02)
    assert keep.tolist() == [1, 1, 1, 1, 0, 0] and free.tolist() == [0, 1, 1, 1, 0, 0]
    # the forking move 0 and the hanging move 1 score higher, but 2 and 3 are safe and fork-free: within the margin of the best of them
    assert tier == 0 and allowed.tolist() == [0, 0, 1, 1, 0, 0]
    # the only safe class-keeping move allows a fork, the fork-free ones hang: stay safe (a goat is lost either way)
    keep, free, allowed, tier = gsf.lesson2_allowed(legal, classes, forks, np.array([1, 0, 0, 0, 1, 1], bool), scores, 0.02)
    assert tier == 1 and allowed.tolist() == [1, 0, 0, 0, 0, 0]
    # every class-keeping move forks: the safe ones, then the margin; the hanging move 1 is out although it scores higher
    keep, free, allowed, tier = gsf.lesson2_allowed(legal, classes, np.ones(n, bool), safe, np.array([0.3, 0.8, 0.5, 0.49, 0.95, 1.0]), 0.02)
    assert tier == 1 and not free.any() and allowed.tolist() == [0, 0, 1, 1, 0, 0]
    # no class-keeping move is safe: the fork-free ones, then the margin
    keep, free, allowed, tier = gsf.lesson2_allowed(legal, classes, forks, np.zeros(n, bool), scores, 0.02)
    assert tier == 2 and allowed.tolist() == [0, 1, 0, 0, 0, 0]
    # nothing is safe or fork-free: the best-scoring class-keeping moves
    keep, free, allowed, tier = gsf.lesson2_allowed(legal, classes, np.ones(n, bool), np.zeros(n, bool), scores, 0.02)
    assert tier == 2 and allowed.tolist() == [1, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        gsf.lesson2_allowed(np.zeros(n, bool), classes, forks, safe, scores)


def test_weighted_game_plan_gives_each_opponent_its_share_in_contiguous_blocks():
    s = gsf.Settings(algorithm="ppo", seed=1, games_per_round=100, lesson="forks", opponents=tuple(n for n, _ in gsf.FORKS_MIX),
                     opponent_weights=tuple(w for _, w in gsf.FORKS_MIX))
    plan = gsf.game_plan(s)
    games = [i for _, idx in plan for i in idx]
    assert sorted(games) == list(range(100)) and all(idx == list(range(idx[0], idx[-1] + 1)) for _, idx in plan if idx)
    share = {name: len(idx) for name, idx in plan}
    assert all(abs(share[n] - 100 * w) <= 1 for n, w in gsf.FORKS_MIX)
    # the runs' 4000 games split exactly: half of them against the four exact-score tigers
    full = {name: len(idx) for name, idx in gsf.game_plan(gsf.Settings(**{**s.__dict__, "games_per_round": 4000}))}
    assert sum(full[n] for n in ("exact-greedy-e0", "exact-greedy", "exact-trap-e0", "exact-trap")) == 2000
    # without weights the plan is lesson 1's: game i meets opponent i mod the number of opponents
    plain = gsf.game_plan(gsf.Settings(algorithm="ppo", seed=1, games_per_round=7, opponents=("random", "capture")))
    assert plain == [("random", [0, 2, 4, 6]), ("capture", [1, 3, 5])]
    with pytest.raises(ValueError):
        gsf.Settings(algorithm="ppo", seed=1, opponents=("random", "capture"), opponent_weights=(1.0,))
    with pytest.raises(ValueError):
        gsf.Settings(algorithm="ppo", seed=1, lesson="nothing")


def test_lesson2_exact_tigers_play_without_random_moves():
    s = gsf.Settings(algorithm="ppo", seed=1, lesson="forks", exact_epsilon=0.1)
    assert gsf.make_opponent("exact-greedy-e0", s, ClassStubScore).epsilon == 0.0
    assert gsf.make_opponent("exact-trap-e0", s, ClassStubScore).mode == "trap"
    assert gsf.make_opponent("exact-greedy", s, ClassStubScore).epsilon == 0.1
    assert not set(gsf.FORKS_OPPONENTS) & {a for a in ANCHORS if a.startswith("ab")}


def published_run(root, algorithm: str):
    """A run directory in the published format: a goat file and a tiger file, also for AlphaZero."""
    run = tiny_run(root, algorithm)
    ck = os.path.join(run, "checkpoints")
    if algorithm == "alphazero":
        src = os.path.join(ck, "net_step7.pt")
        for role in ("goat", "tiger"):
            torch.manual_seed({"goat": 1, "tiger": 2}[role])
            torch.save({**torch.load(src), "net_state": PolicyValueNet(hidden=16).state_dict()}, os.path.join(ck, f"{role}_step7.pt"))
        os.remove(src)
    return run


@pytest.mark.parametrize("algorithm", ["ppo", "alphazero"])
def test_tiny_lesson2_run_trains_the_goat_and_keeps_the_published_tiger(tmp_path, algorithm):
    published_run(str(tmp_path / "src"), algorithm)
    s = gsf.Settings(algorithm=algorithm, seed=1, runs=str(tmp_path / "src"), out=str(tmp_path / "out"), rounds=2, games_per_round=6,
                     epochs=2, lr=1e-2, batch_size=32, workers=1, max_plies=60, lesson="forks", published={},
                     opponents=("random", "capture", "exact-greedy-e0"), opponent_weights=(1.0, 1.0, 2.0), opening_plies=(0, 2))
    manifest = gsf.run(s, score_factory=ClassStubScore, log=lambda *_: None)
    ft = manifest["finetune"]
    assert manifest["kind"] == "lesson2-finetune" and manifest["arm"] == "exact-guided-lesson2"
    assert ft["trained"]["lesson"] == "forks" and not ft["trained"]["tiger_kept_by_distillation"]
    assert ft["source"]["checkpoint"].endswith("goat_step10.pt" if algorithm == "ppo" else "goat_step7.pt")
    counts = ft["state_counts"]
    assert counts["tiger"] == 0 and counts["states"] == counts["goat"] == counts["train"] + counts["heldout"]
    assert sum(counts["allowed_tier"].values()) == counts["goat"]
    assert set(ft["heldout_metrics"]["all_heldout"]) >= {"kl_goat", "outside_c_rate", "fork_rate", "original_fork_rate"}
    assert "--lesson forks" in ft["command"] and "--opponent-weights 1.0 1.0 2.0" in ft["command"]
    assert ft["tiger_checkpoint"]["unchanged"]
    refs = list_checkpoints(s.run_dir)
    assert {r.role for r in refs} == {"goat", "tiger"}
    goat = next(r for r in refs if r.role == "goat")
    state = rules.create_initial_state()
    assert make_player(goat, "goat", "greedy").act(state, encoding.get_legal_action_ids(state), np.random.default_rng(0)) in \
        encoding.get_legal_action_ids(state)


def test_lesson2_command_line_defaults(monkeypatch):
    seen = {}

    def fake_run(settings):
        seen["s"] = settings
        return {"finetune": {"heldout_metrics": {"all_heldout": {}}}}
    monkeypatch.setattr(gsf, "run", fake_run)
    gsf.main(["--lesson", "forks", "--algorithm", "muzero", "--threads", "6"])
    s = seen["s"]
    assert s.runs == "runs/exact-guided-lesson1" and s.out == os.path.join("runs", "exact-guided-lesson2") and s.seed == gsf.PUBLISHED["muzero"]
    assert s.opponents == tuple(n for n, _ in gsf.FORKS_MIX) and s.opponent_weights == tuple(w for _, w in gsf.FORKS_MIX)
    assert s.opening_plies == (0, 2, 4) and s.threads == 6 and s.forks and not s.distill_tiger
    gsf.main(["--algorithm", "ppo"])
    s = seen["s"]
    assert s.runs == "runs/exact-guided" and s.out == os.path.join("runs", "exact-guided-safety") and s.opponents == gsf.OPPONENTS
    assert s.opponent_weights is None and s.opening_plies == (0,) and s.lesson == "safety"


def test_weights_from_must_be_start_or_current():
    assert gsf.Settings(algorithm="ppo", seed=1).weights_from == "start"
    with pytest.raises(ValueError):
        gsf.Settings(algorithm="ppo", seed=1, weights_from="best")


@pytest.mark.parametrize("algorithm", ["ppo", "alphazero"])
def test_a_fix_run_chains_from_a_lesson2_run_and_weights_states_by_the_network_that_plays(tmp_path, algorithm, monkeypatch):
    src = published_run(str(tmp_path / "src"), algorithm)
    seen = []
    real = gsf.state_weights

    def spy(net, a, settings):
        seen.append(any(p.requires_grad for p in net.parameters()))       # the trainable network, not the frozen starting one
        return real(net, a, settings)
    monkeypatch.setattr(gsf, "state_weights", spy)
    common = dict(algorithm=algorithm, seed=1, rounds=2, games_per_round=6, epochs=2, lr=1e-2, batch_size=32, workers=1, max_plies=60,
                  lesson="forks", published={}, opponents=("random", "capture", "exact-greedy-e0"), opening_plies=(0, 2))
    gsf.run(gsf.Settings(runs=str(tmp_path / "src"), out=str(tmp_path / "lesson2"), **common), score_factory=ClassStubScore,
            log=lambda *_: None)
    common["opponents"] += (f"published-{algorithm}",)                   # a published tiger, read from its own root
    common["published"] = {algorithm: 1}
    assert seen[:2] == [False, False]                                   # lesson 2: every round from the starting network
    seen.clear()
    fix = gsf.Settings(runs=str(tmp_path / "lesson2"), out=str(tmp_path / "fix"), hang_weight=16.0, weights_from="current", rng_seed=1,
                       opponent_runs=str(tmp_path / "src"), **common)
    ft = gsf.run(fix, score_factory=ClassStubScore, log=lambda *_: None)["finetune"]
    assert seen[:2] == [True, True]                                     # the fix: each round from the network that played it
    assert ft["source"]["checkpoint"].startswith(str(tmp_path / "lesson2"))
    assert ft["source_finetune"]["kind"] == "lesson2-finetune" and "--weights-from start" in ft["source_finetune"]["command"]
    assert "--weights-from current" in ft["command"] and "--hang-weight 16.0" in ft["command"]
    assert f"--opponent-runs {tmp_path / 'src'}" in ft["command"] and ft["rounds"][0]["games_per_opponent"][f"published-{algorithm}"] > 0
    assert all(r["weights_from"] == "current" and r["upweighted_train_states"] >= 0 for r in ft["rounds"])
    published_tiger = gsf.final_step(src, algorithm, "tiger", per_role=True)
    assert ft["tiger_checkpoint"]["sha256"] == gsf.sha256_file(published_tiger)  # the published tiger, byte for byte, through both runs
    assert {r.role for r in list_checkpoints(fix.run_dir)} == {"goat", "tiger"}


def test_fix_round_command_line(monkeypatch):
    seen = {}
    monkeypatch.setattr(gsf, "run", lambda settings: seen.setdefault("s", settings) and {"finetune": {"heldout_metrics": {"all_heldout": {}}}})
    gsf.main(["--lesson", "forks", "--algorithm", "a2c", "--runs", "runs/exact-guided-lesson2", "--out", "runs/exact-guided-lesson2-fix",
              "--weights-from", "current", "--hang-weight", "16", "--lr", "3e-4", "--rng-seed", "1", "--rounds", "2",
              "--opponent-runs", "runs/exact-guided-lesson1"])
    s = seen["s"]
    assert (s.runs, s.out, s.weights_from, s.hang_weight, s.lr, s.rng_seed, s.rounds, s.opponent_runs) == \
        ("runs/exact-guided-lesson2", "runs/exact-guided-lesson2-fix", "current", 16.0, 3e-4, 1, 2, "runs/exact-guided-lesson1")
    assert s.opponents == tuple(n for n, _ in gsf.FORKS_MIX) and s.opening_plies == (0, 2, 4)


def test_published_tiger_opponents_load_from_the_opponent_root(tmp_path):
    published_run(str(tmp_path / "src"), "ppo")
    s = gsf.Settings(algorithm="ppo", seed=1, runs=str(tmp_path / "missing"), published={"ppo": 1}, lesson="forks")
    with pytest.raises((FileNotFoundError, ValueError)):
        gsf.make_opponent("published-ppo", s, ClassStubScore)
    s = gsf.Settings(algorithm="ppo", seed=1, runs=str(tmp_path / "missing"), published={"ppo": 1}, lesson="forks",
                     opponent_runs=str(tmp_path / "src"))
    state = rules.create_initial_state()
    state = encoding.apply_encoded_action(state, int(encoding.get_legal_action_ids(state)[0]))     # the tiger to move
    tiger = gsf.make_opponent("published-ppo", s, ClassStubScore)
    assert tiger.act(state, encoding.get_legal_action_ids(state), np.random.default_rng(0)) in encoding.get_legal_action_ids(state)
