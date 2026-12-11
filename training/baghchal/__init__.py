"""Bagh-Chal training package: rules mirror, canonical encodings, Gymnasium
environment, and opponents."""

from . import encoding, rules  # noqa: F401
from .environment import BaghChalEnv  # noqa: F401
from .opponents import EpisodePool, Opponent, PolicyOpponent, RandomOpponent  # noqa: F401
