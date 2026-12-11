"""RL algorithms for Bagh-Chal: PPO and A2C (model-free, legal-action masking) and the self-play search
learners AlphaZero and MuZero (``alphazero``, ``muzero``, ``search``)."""

from . import a2c, common, ppo  # noqa: F401

#: Model-free learners, trained by ``training.cotrain``.
ALGORITHMS = ("ppo", "a2c")
#: Every algorithm with a policy head that can be exported to ONNX and played in the browser.
EXPORT_ALGORITHMS = ALGORITHMS + ("alphazero", "muzero")

DISPLAY_NAMES = {
    "ppo": "PPO",
    "a2c": "A2C",
    "alphazero": "AlphaZero",
    "muzero": "MuZero",
}
