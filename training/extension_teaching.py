"""Teaching for the search learners: fixed blocks of real decisions between searches, for one role or both."""

from __future__ import annotations

from types import SimpleNamespace

from .safety_teaching import SafetyTeacher


class SearchTeacher(SafetyTeacher):
    """Complete fixed decision blocks of one role between MCTS calls on real states."""

    def __init__(self, config, seed, active_until, block_size=512, role='goat'):
        super().__init__(config, seed, active_until)
        if block_size <= 0:
            raise ValueError('block size must be positive')
        if role not in ('goat', 'tiger'):
            raise ValueError("role must be 'goat' or 'tiger'")
        self.block_size = block_size
        self.role = role
        self.block_start = 0
        self.block_length = min(block_size, active_until)
        self.begin_rollout(self.block_length)

    def on_decision(self, state, obs, legal, searched, counters, agent):
        if state.current != self.role or not searched:
            return
        index = counters[self.role] - 1
        if index >= self.active_until:
            return
        self.observe(index - self.block_start, state, obs, legal)
        if index + 1 == self.block_start + self.block_length:
            student = SimpleNamespace(actor=agent.policy, optimizer=agent.optimizer, device=agent.device, max_grad_norm=.5)
            selected = self.select(student.actor, student.device)
            self.update(student, selected)
            self.block_start += self.block_length
            self.block_length = min(self.block_size, self.active_until - self.block_start)
            if self.block_length:
                self.begin_rollout(self.block_length)


class BothRoles:
    """One search teacher per role on the shared network; every decision goes to both, and each teaches its own role's roots."""

    def __init__(self, goat: SearchTeacher, tiger: SearchTeacher):
        self.teachers = {'goat': goat, 'tiger': tiger}

    def on_decision(self, *args):
        for teacher in self.teachers.values():
            teacher.on_decision(*args)

    def snapshot(self) -> dict:
        return {role: teacher.snapshot() for role, teacher in self.teachers.items()}
