"""Two-player MCTS with lazy node expansion (shared by AlphaZero and MuZero).

Conventions (stated once, here; the backup sign depends on them):

* ``Node.value_sum / Node.visits`` estimates V(node) **from the perspective of the
  side to move at that node**.
* An edge (parent -> child) carries an immediate ``reward`` credited to the
  *parent's* mover (0 for AlphaZero; MuZero's predicted reward).
* The action value seen by the parent is ``Q = reward - V(child)`` (the child's
  mover is the opponent), and back-up recurses as ``G_parent = reward - G_child``.
* Terminal positions are exact: +1 if the side to move won, -1 if it lost (normally the
  side to move is the loser), 0 for draws and stalls.
* A position where the side to move has a winning move under the rules is exact too: it is worth
  +1 to that side, and every simulation through it plays the win. Learned values are unbounded when
  they are shaped, so without this an estimate above +1 for a quiet move outranks the win itself,
  and the visit counts teach the policy to postpone it.

Unvisited actions inherit the parent's value (first-play urgency); without it a systematically
positive value scale (e.g. potential-initialised values) locks the search into its first child.

Children are created lazily: a state is only built (``apply_encoded_action``) when
its edge is first traversed, so a simulation costs one state + one network
evaluation regardless of the branching factor.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Protocol

import numpy as np

from ..baghchal import encoding, rules
from ..baghchal.adjudication import RepetitionTracker


class SearchModel(Protocol):
    def root(self, state: rules.GameState) -> tuple[Any, np.ndarray, float]:
        """(context, policy logits[650], value for the mover of ``state``)."""

    def child(
        self, parent_ctx: Any, action: int, child_state: rules.GameState
    ) -> tuple[Any, np.ndarray, float, float]:
        """(context, policy logits[650], value for the mover of ``child_state``, reward for the parent's mover)."""


def terminal_value(state: rules.GameState) -> float:
    """Value of a finished position for the side to move: +1 if that side won, -1 if it lost,
    0 for a draw/stall. (Usually the side to move is the loser -- the winner just moved -- but a
    tiger that traps its own tigers hands the goat side a win with the goat to move.)"""
    if state.status == "goats-win":
        return 1.0 if state.current == "goat" else -1.0
    if state.status == "tigers-win":
        return 1.0 if state.current == "tiger" else -1.0
    return 0.0


def winning_actions(state: rules.GameState, legal) -> tuple[int, ...]:
    """The legal actions after which the side to move has won: a fifth capture for the tigers, or a
    goat move that leaves no tiger a step or a jump.

    A goat move fills one point. Every other point a tiger can reach stays reachable: a step target
    stays empty, and a jump survives unless its goat moves away, which empties a point next to that
    tiger. So the goats can only win when the tigers reach at most one point, and only then are the
    goat moves tried."""
    if state.current == "tiger":
        if state.goats_captured < rules.TIGER_CAPTURES_TO_WIN - 1:
            return ()
        return tuple(a for a in legal if encoding.decode_action(a).kind == "capture")
    reachable = set()
    for piece in state.pieces.values():
        if piece[0] == "tiger":
            reachable.update(move.to for move in rules._moves_for_piece(state, piece[1:], piece))
            if len(reachable) > 1:
                return ()
    return tuple(a for a in legal if encoding.apply_encoded_action(state, a).status == "goats-win")


class Node:
    __slots__ = ("prior", "visits", "value_sum", "reward", "children", "state", "legal", "ctx", "terminal", "signature",
                 "win")

    def __init__(self, prior: float) -> None:
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.reward = 0.0
        self.children: Optional[dict[int, Node]] = None
        self.state: Optional[rules.GameState] = None
        self.legal: tuple[int, ...] = ()
        self.ctx: Any = None
        self.terminal = False
        self.signature = None
        self.win: Optional[int] = None      # a winning action for the side to move, if the rules give one


def _softmax_over(logits: np.ndarray, ids: list[int]) -> np.ndarray:
    sel = logits[ids].astype(np.float64)
    sel = np.exp(sel - sel.max())
    return sel / sel.sum()


def _expand(node: Node, logits: np.ndarray, noise: Optional[tuple[np.ndarray, float]] = None) -> None:
    ids = list(node.legal)
    priors = _softmax_over(logits, ids)
    if noise is not None:
        dirichlet, eps = noise
        priors = (1.0 - eps) * priors + eps * dirichlet
    node.children = {a: Node(float(p)) for a, p in zip(ids, priors)}


def _select(node: Node, c_puct: float) -> tuple[int, Node]:
    if node.win is not None:
        return node.win, node.children[node.win]
    sqrt_n = math.sqrt(max(1, node.visits))
    fpu = node.value_sum / max(1, node.visits)        # first-play urgency: an unvisited action is worth its parent
    best_score, best = -1e30, None
    for a, child in node.children.items():
        q = (child.reward - child.value_sum / child.visits) if child.visits else fpu
        score = q + c_puct * child.prior * sqrt_n / (1 + child.visits)
        if score > best_score:
            best_score, best = score, (a, child)
    return best


def search_tree(
    root_state: rules.GameState,
    model: SearchModel,
    num_sims: int,
    c_puct: float,
    rng: np.random.Generator,
    dirichlet: Optional[tuple[float, float]] = None,
    *, history: Optional[RepetitionTracker] = None, remaining: Optional[int] = None,
) -> Node:
    """Run ``num_sims`` simulations from ``root_state`` and return the root of the searched tree.

    ``dirichlet=(alpha, eps)`` adds AlphaZero root exploration noise. A root without legal moves
    is returned unexpanded (``children is None``)."""
    root = Node(1.0)
    root.state = root_state
    root.legal = tuple(encoding.get_legal_action_ids(root_state))
    root.ctx, logits, root_v = model.root(root_state)
    if not root.legal:
        return root
    noise = None
    if dirichlet is not None:
        alpha, eps = dirichlet
        noise = (rng.dirichlet([alpha] * len(root.legal)), eps)
    _expand(root, logits, noise)
    root.win = next(iter(winning_actions(root_state, root.legal)), None)
    root.visits = 1
    root.value_sum = 1.0 if root.win is not None else root_v

    for _ in range(num_sims):
        path = [root]
        node = root
        while node.children is not None and not node.terminal:
            action, child = _select(node, c_puct)
            path.append(child)
            if child.state is None:                       # first visit: build the state lazily
                child.state = encoding.apply_encoded_action(node.state, action)
                if history is not None and child.state.status == "playing":
                    child.signature = rules.position_signature(child.state)
                    # Real history includes the root. The path also includes the new child.
                    visits_here = history.counts[child.signature] + sum(
                        n.signature == child.signature for n in path[1:])
                    if visits_here >= 3 or (remaining is not None and len(path) - 1 >= remaining):
                        child.state.status = "draw"
                child.legal = tuple(encoding.get_legal_action_ids(child.state))
                if child.state.status != "playing" or not child.legal:
                    child.terminal = True
                    leaf_value = terminal_value(child.state)
                else:
                    child.ctx, child_logits, leaf_value, child.reward = model.child(node.ctx, action, child.state)
                    _expand(child, child_logits)
                    child.win = next(iter(winning_actions(child.state, child.legal)), None)
                    if child.win is not None:
                        leaf_value = 1.0
                node = child
                break
            node = child
        else:
            leaf_value = terminal_value(node.state) if node.terminal else node.value_sum / max(1, node.visits)
        g = leaf_value
        for n in reversed(path):
            n.visits += 1
            n.value_sum += g
            g = n.reward - g
    return root


def run_mcts(
    root_state: rules.GameState,
    model: SearchModel,
    num_sims: int,
    c_puct: float,
    rng: np.random.Generator,
    dirichlet: Optional[tuple[float, float]] = None,
    *, history: Optional[RepetitionTracker] = None, remaining: Optional[int] = None,
) -> tuple[np.ndarray, float]:
    """Run ``num_sims`` simulations from ``root_state``.

    Returns (visit counts over the 650 action ids, root value for the side to move)."""
    root = search_tree(root_state, model, num_sims, c_puct, rng, dirichlet, history=history, remaining=remaining)
    visits = np.zeros(encoding.ACTION_COUNT, dtype=np.float64)
    if root.children is None:
        return visits, 0.0
    for a, child in root.children.items():
        visits[a] = child.visits
    return visits, root.value_sum / max(1, root.visits)


def select_action(visit_counts: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """Pick an action from visit counts: argmax (random tie-break) at temperature 0,
    otherwise proportional to counts**(1/temperature)."""
    ids = np.flatnonzero(visit_counts)
    if temperature <= 1e-6:
        top = ids[visit_counts[ids] == visit_counts[ids].max()]
        return int(top[int(rng.integers(len(top)))])
    w = visit_counts[ids] ** (1.0 / temperature)
    return int(ids[int(rng.choice(len(ids), p=w / w.sum()))])
