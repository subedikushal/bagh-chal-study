"""Arena: evaluate every checkpoint of a run against the anchor ladder."""

from __future__ import annotations

import json

from training import cotrain, selfplay
from training.algorithms.alphazero import AlphaZero
from training.algorithms.muzero import MuZero
from training.evaluation import arena
from training.evaluation.agents import list_checkpoints, make_player


def _cotrain_run(tmp_path):
    out = tmp_path / "ppo"
    cotrain.main(["--algorithm", "ppo", "--seed", "100", "--steps-per-role", "512", "--phase-steps", "256",
                  "--horizon", "128", "--max-plies", "60", "--probe-games", "0", "--out", str(out)])
    return out


def _selfplay_run(tmp_path, algorithm="alphazero"):
    out = tmp_path / algorithm
    selfplay.main(["--algorithm", algorithm, "--seed", "100", "--steps-per-role", "30", "--sims", "4",
                   "--games-per-iter", "1", "--train-steps-per-iter", "2", "--checkpoint-steps", "15",
                   "--max-plies", "30", "--hidden", "32", "--batch-size", "16", "--probe-games", "0", "--out", str(out)])
    return out


def test_list_checkpoints_understands_both_layouts(tmp_path):
    refs = list_checkpoints(str(_cotrain_run(tmp_path)))
    assert {r.role for r in refs} == {"goat", "tiger"} and all(r.step > 0 for r in refs)
    assert [r.step for r in refs if r.role == "goat"] == sorted(r.step for r in refs if r.role == "goat")
    sp = list_checkpoints(str(_selfplay_run(tmp_path)))
    assert {r.role for r in sp} == {"both"} and len(sp) >= 2


def test_search_agents_can_be_reloaded_for_inference_search(tmp_path):
    for cls, name in ((AlphaZero, "alphazero"), (MuZero, "muzero")):
        run = _selfplay_run(tmp_path, name)
        ref = list_checkpoints(str(run))[-1]
        agent = cls.load(ref.path)
        assert agent.hidden == 32
        p = make_player(ref, "goat", "search4")
        from training.baghchal import encoding, rules
        s = rules.create_initial_state()
        import numpy as np
        assert p.act(s, encoding.get_legal_action_ids(s), np.random.default_rng(0)) in encoding.get_legal_action_ids(s)


def test_search_mode_refuses_a_checkpoint_trained_with_the_exact_potential(tmp_path):
    """Search players add the potential at every node, which for the exact potential is the solver: only greedy and sampled
    play, which load the policy alone, are allowed."""
    import pytest
    import torch

    for name in ("alphazero", "muzero"):
        run = _selfplay_run(tmp_path, name)
        ref = list_checkpoints(str(run))[-1]
        assert make_player(ref, "goat", "search4") is not None                       # the board potential is allowed
        data = torch.load(ref.path, map_location="cpu")
        data["meta"]["potential"] = "exact"
        torch.save(data, ref.path)
        for mode in ("search4", "search40", "search100"):
            with pytest.raises(ValueError, match="exact score at every search node"):
                make_player(ref, "goat", mode)
        assert make_player(ref, "goat", "greedy") is not None and make_player(ref, "tiger", "sampled") is not None


def test_arena_writes_rows_and_is_resumable(tmp_path):
    run = _cotrain_run(tmp_path)
    out = run / "eval.jsonl"
    argv = ["--run-dir", str(run), "--stride", "1", "--games", "2", "--anchors", "random", "ab1",
            "--modes", "greedy", "--workers", "1", "--max-plies", "60", "--out", str(out)]
    arena.main(argv)
    rows = [json.loads(line) for line in open(out)]
    assert rows and {"run", "algorithm", "seed", "role", "step", "mode", "opponent", "games", "wins", "draws", "losses",
                     "plies_mean", "captures_mean", "cpu_seconds", "arm"} <= set(rows[0])
    assert {r["opponent"] for r in rows} == {"random", "ab1"}
    n = len(rows)
    arena.main(argv)                                     # nothing new to do
    assert len(open(out).read().splitlines()) == n


def test_agents_face_identical_openings_against_an_anchor(tmp_path):
    """Paired design: the seed depends on (role, opponent), not on the agent."""
    assert arena.game_seed("goat", "ab3") == arena.game_seed("goat", "ab3")
    assert arena.game_seed("goat", "ab3") != arena.game_seed("tiger", "ab3")


def test_play_time_mask_mode_overrides_the_training_mask_for_goats_only(tmp_path):
    """``greedy+tactical`` plays a goat under the tactical mask although it was trained with the legal one."""
    run = _cotrain_run(tmp_path)
    goat_ref = [r for r in list_checkpoints(str(run)) if r.role == "goat"][-1]
    tiger_ref = [r for r in list_checkpoints(str(run)) if r.role == "tiger"][-1]
    assert goat_ref.goat_mask == "legal"
    assert make_player(goat_ref, "goat", "greedy").goat_mask == "legal"
    assert make_player(goat_ref, "goat", "greedy+tactical").goat_mask == "tactical"
    import pytest
    with pytest.raises(ValueError):
        make_player(tiger_ref, "tiger", "greedy+tactical")


def test_plan_evaluates_play_time_mask_modes_for_the_goat_role_only(tmp_path):
    run = _cotrain_run(tmp_path)
    tasks = arena.plan(str(run), stride=10**9, games=2, anchors=["random"], modes=["greedy", "greedy+tactical"])
    modes_by_role = {(t[1], t[2]) for t in tasks}
    assert ("goat", "greedy+tactical") in modes_by_role and ("tiger", "greedy+tactical") not in modes_by_role
    assert ("tiger", "greedy") in modes_by_role
