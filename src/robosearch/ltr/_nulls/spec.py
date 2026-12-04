"""The configured size and seeds of the null ensemble (ADR-0019 D-3).

``configs/ltr/promotion.yaml`` (``null_models``) carries the same numbers with loader bounds
(``n_* >= 99``, the seed bases and the bootstrap prefix literal); the gate passes them here. The
defaults are the literal values of the ADR, so a caller that passes nothing gets the rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

__all__ = [
    "BOOTSTRAP_SEED_PREFIX",
    "DEFAULT_SPEC",
    "N_BOOT",
    "N_RANDOM",
    "N_SHUFFLED",
    "RANDOM_SEED_BASE",
    "SHUFFLED_SEED_BASE",
    "NullSpec",
]

N_SHUFFLED: Final[int] = 99
SHUFFLED_SEED_BASE: Final[int] = 20000
N_RANDOM: Final[int] = 99
RANDOM_SEED_BASE: Final[int] = 30000
BOOTSTRAP_SEED_PREFIX: Final[int] = 2
N_BOOT: Final[int] = 10_000


@dataclass(frozen=True, slots=True)
class NullSpec:
    """How many members each null family has and where its seeds start."""

    n_shuffled: int = N_SHUFFLED
    shuffled_seed_base: int = SHUFFLED_SEED_BASE
    n_random: int = N_RANDOM
    random_seed_base: int = RANDOM_SEED_BASE

    def __post_init__(self) -> None:
        if self.n_shuffled < 1 or self.n_random < 1:
            raise ValueError("a null family needs at least one member")
        if self.shuffled_seed_base < 0 or self.random_seed_base < 0:
            raise ValueError("seed bases must be non-negative")

    @property
    def shuffled_seeds(self) -> tuple[int, ...]:
        """Member ``k`` shuffles with seed ``shuffled_seed_base + k``."""
        return tuple(self.shuffled_seed_base + k for k in range(self.n_shuffled))

    @property
    def random_seeds(self) -> tuple[int, ...]:
        """Member ``k`` of the random family scores with seed ``random_seed_base + k``."""
        return tuple(self.random_seed_base + k for k in range(self.n_random))


DEFAULT_SPEC: Final[NullSpec] = NullSpec()
