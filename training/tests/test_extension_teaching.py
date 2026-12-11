
import numpy as np
import pytest
import torch

from training.algorithms.alphazero import AlphaZero
from training.algorithms.muzero import MuZero
from training.baghchal import encoding, rules
from training.extension_teaching import SearchTeacher
from training.safety_teaching import TeachingConfig


@pytest.mark.parametrize('cls', [AlphaZero, MuZero])
def test_observer_preserves_search_decisions_and_rng(cls):
    a, b = cls(seed=4, sims=4, hidden=32), cls(seed=4, sims=4, hidden=32)
    seen = []
    ra = a.play_game(20)
    rb = b.play_game(20, on_decision=lambda s,o,l,search,c: seen.append((s.current,search,dict(c))))
    assert ra.actions == rb.actions
    assert all(np.array_equal(x,y) for x,y in zip(ra.pi, rb.pi))
    assert a.steps == b.steps and len(seen) == rb.plies
    assert seen[-1][2] == b.steps


@pytest.mark.parametrize('cls', [AlphaZero, MuZero])
def test_search_teacher_updates_after_action_selection_and_skips_unsearched_roots(cls):
    a, b = cls(seed=4, sims=4, hidden=32, random_frac=0), cls(seed=4, sims=4, hidden=32, random_frac=0)
    teacher = SearchTeacher(TeachingConfig('targeted', candidates=1, batch_size=1), 4, 1, 1)
    untouched = {name:p.detach().clone() for name,p in b.net.named_parameters()
                 if name.startswith(('value_head','dynamics_net','reward_head'))}
    ra = a.play_game(1)
    rb = b.play_game(1, on_decision=lambda s,o,l,searched,c: teacher.on_decision(s,o,l,searched,c,b))
    assert ra.actions == rb.actions and np.array_equal(ra.pi[0],rb.pi[0])
    assert teacher.counts['candidate_states'] == teacher.counts['auxiliary_updates'] == 1
    assert all(torch.equal(p,untouched[name]) for name,p in b.net.named_parameters() if name in untouched)
    before = teacher.snapshot()
    b.play_game(10, on_decision=lambda s,o,l,searched,c: teacher.on_decision(s,o,l,searched,c,b))
    assert teacher.snapshot() == before
    state = rules.create_initial_state()
    teacher.on_decision(state,encoding.encode_state(state),encoding.get_legal_action_mask(state),False,{'goat':0,'tiger':0},b)
    assert teacher.snapshot() == before


