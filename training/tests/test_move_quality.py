"""``training.move_quality``: the tracked position sets and the class-drop count."""

from __future__ import annotations

import os

import numpy as np
import pytest

from training import move_quality as mq
from training.baghchal import encoding, rules

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.parametrize("role", ["goat", "tiger"])
def test_each_tracked_set_has_1000_positions_per_stage_where_some_move_gives_up_value(role):
    stored_role, positions = mq.load_positions(os.path.join(ROOT, mq.POSITIONS[role]))
    assert stored_role == role
    stages = [mq.stage(state) for state, _, _ in positions]
    assert {st: stages.count(st) for st in mq.STAGES} == {st: 1000 for st in mq.STAGES}
    for state, legal, classes in positions[::97]:
        assert state.current == role and state.status == "playing"
        assert legal == encoding.get_legal_action_ids(state) and len(classes) == len(legal)
        assert classes.min() < classes.max() and set(classes.tolist()) <= {-1, 0, 1}


def test_states_round_trip_through_the_saved_format(tmp_path):
    state = rules.create_initial_state()
    legal = encoding.get_legal_action_ids(state)
    classes = np.zeros(len(legal), dtype=np.int64)
    classes[0] = 1
    path = str(tmp_path / "set.json.gz")
    mq.save_positions(path, "goat", [(state, legal, classes)])
    first = open(path, "rb").read()
    mq.save_positions(path, "goat", [(state, legal, classes)])
    assert open(path, "rb").read() == first                       # the same positions give the same bytes
    role, [(back, back_legal, back_classes)] = mq.load_positions(path)
    assert role == "goat" and back == state and back_legal == legal and (back_classes == classes).all()


def test_the_line_reports_the_mean_of_the_stage_rates():
    counts = {"place 0-9": [100, 10], "place 10-15": [100, 20], "place 16-19": [100, 30], "movement": [100, 40]}
    assert mq.line("x.pt", counts) == ("x.pt: drop 25.0% [+-4.2]  (place 0-9 10.0%, place 10-15 20.0%, place 16-19 30.0%, "
                                       "movement 40.0%)")
