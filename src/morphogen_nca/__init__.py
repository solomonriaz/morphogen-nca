"""morphogen-nca: Self-healing, goal-conditioned differentiable Neural Cellular Automata."""

from morphogen_nca.model import MorphogenNCA, NCAConfig, make_seed
from morphogen_nca.targets import TARGET_NAMES, build_targets

__all__ = [
    "MorphogenNCA",
    "NCAConfig",
    "TARGET_NAMES",
    "build_targets",
    "make_seed",
]
