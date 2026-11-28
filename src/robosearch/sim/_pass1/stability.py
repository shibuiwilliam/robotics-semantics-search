"""Episode energy and ``physics_stability_score`` (CLAUDE.md 4.1 outcomes).

Pure NumPy over the arrays Pass 1 has just recorded; no MuJoCo import.

``total_energy_j`` = integral of the canonical ``mechanical_power_w`` channel over the episode,
``sum_k P[k] * dt`` (rectangle rule at the physics step; non-finite samples count as 0).

``physics_stability_score`` in ``[0, 1]`` (1 = clean, 0 = unusable). It starts at 1 and subtracts
four penalties; a diverged rollout scores exactly 0::

    score = clip(1 - NAN_WEIGHT * nan_flag
                   - PENETRATION_WEIGHT * penetration_term
                   - SOLVER_WEIGHT * solver_term
                   - COLLISION_WEIGHT * collision_term, 0, 1)         (0 when diverged)

* ``nan_flag`` = 1 if any stored ``qpos`` / ``qvel`` row is non-finite or the engine reset the
  state (MuJoCo's reaction to NaN / huge values), else 0. ``NAN_WEIGHT = 1``: one NaN step makes
  the episode unusable for training data.
* ``penetration_term`` = ``clip((peak - SOFT) / (HARD - SOFT), 0, 1)`` with ``peak`` the largest
  ``max_penetration_m`` of ``contact_summary`` (column 5), ``SOFT = 5 mm`` (below it contact is
  considered clean) and ``HARD = 0.1 m`` (the divergence threshold). Weight 0.4.
* ``solver_term`` = ``clip(saturated_fraction / SOLVER_SATURATION_TOLERANCE, 0, 1)`` where
  ``saturated_fraction`` is the share of steps whose constraint solver used every allowed
  iteration (``solver_niter >= opt.iterations``, i.e. did not converge below tolerance).
  Tolerance 10 % of the steps. Weight 0.3.
* ``collision_term`` = ``clip(fraction / COLLISION_TOLERANCE, 0, 1)`` with ``fraction`` the share
  of steps whose ``unexpected_collision_flag`` (``contact_summary`` column 7) is set. Tolerance
  10 % of the steps. Weight 0.3. The flag is raised by the same classifier that decides
  ``failure_mode == collision`` (``sim/_collision.py``: an unexpected contact pair above
  ``collision_force_n``), so every collision episode is penalised in proportion to the time spent
  in unexpected contact, and a clean grasp is not. The penalty is deliberately proportional, not
  a fixed deduction: ``physics_stability_score`` measures numerical / physical health of the
  rollout (CLAUDE.md 4.1), a brief bump is a task failure recorded in ``failure_mode`` rather
  than an instability, and ``collision_term`` only reaches 1 once 10 % of the episode is spent
  in unexpected contact.

The result is rounded to 6 decimals so the catalog value is identical across platforms that
differ in the last float bit of an intermediate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "COLLISION_TOLERANCE",
    "COLLISION_WEIGHT",
    "HARD_PENETRATION_M",
    "NAN_WEIGHT",
    "PENETRATION_WEIGHT",
    "SOFT_PENETRATION_M",
    "SOLVER_SATURATION_TOLERANCE",
    "SOLVER_WEIGHT",
    "StabilityBreakdown",
    "stability_breakdown",
    "total_energy_j",
]

NAN_WEIGHT: Final[float] = 1.0
PENETRATION_WEIGHT: Final[float] = 0.4
SOLVER_WEIGHT: Final[float] = 0.3
COLLISION_WEIGHT: Final[float] = 0.3
SOFT_PENETRATION_M: Final[float] = 0.005
HARD_PENETRATION_M: Final[float] = 0.1
SOLVER_SATURATION_TOLERANCE: Final[float] = 0.1
COLLISION_TOLERANCE: Final[float] = 0.1

_PENETRATION_COLUMN: Final[int] = 5
_COLLISION_COLUMN: Final[int] = 7
_POWER_COLUMN: Final[int] = 14

type F32 = NDArray[np.float32]


@dataclass(frozen=True)
class StabilityBreakdown:
    """The score and the measured facts it was computed from (all go into ``ground_truth.json``)."""

    score: float
    nonfinite_steps: int
    engine_reset: bool
    diverged: bool
    peak_penetration_m: float
    solver_saturated_fraction: float
    unexpected_collision_fraction: float

    def as_json(self) -> dict[str, float | int | bool]:
        return {
            "score": self.score,
            "nonfinite_steps": self.nonfinite_steps,
            "engine_reset": self.engine_reset,
            "diverged": self.diverged,
            "peak_penetration_m": self.peak_penetration_m,
            "solver_saturated_fraction": self.solver_saturated_fraction,
            "unexpected_collision_fraction": self.unexpected_collision_fraction,
        }


def total_energy_j(canonical: F32, timestep_sec: float) -> float:
    """``sum |tau * qdot| * dt`` in joules from ``canonical (T, 16)`` (finite, ``>= 0``)."""
    power = np.asarray(canonical[:, _POWER_COLUMN], dtype=np.float64)
    power = np.where(np.isfinite(power), power, 0.0)
    return max(0.0, float(power.sum()) * timestep_sec)


def _fraction(mask: NDArray[np.bool_]) -> float:
    return float(mask.mean()) if mask.size else 0.0


def stability_breakdown(
    *,
    qpos: NDArray[Any],
    qvel: NDArray[Any],
    contact_summary: F32,
    solver_niter: NDArray[Any],
    solver_iteration_limit: int,
    engine_reset: bool,
    diverged: bool,
) -> StabilityBreakdown:
    """Score one recorded episode (arrays cover exactly the ``T`` stored steps)."""
    nonfinite = ~(np.isfinite(qpos).all(axis=1) & np.isfinite(qvel).all(axis=1))
    nonfinite_steps = int(nonfinite.sum())
    penetration = np.asarray(contact_summary[:, _PENETRATION_COLUMN], dtype=np.float64)
    penetration = penetration[np.isfinite(penetration)]
    peak = float(penetration.max()) if penetration.size else 0.0
    saturated = _fraction(np.asarray(solver_niter) >= solver_iteration_limit)
    collision = _fraction(np.asarray(contact_summary[:, _COLLISION_COLUMN]) > 0.5)

    nan_flag = 1.0 if (nonfinite_steps > 0 or engine_reset) else 0.0
    pen_term = float(
        np.clip((peak - SOFT_PENETRATION_M) / (HARD_PENETRATION_M - SOFT_PENETRATION_M), 0.0, 1.0)
    )
    solver_term = float(np.clip(saturated / SOLVER_SATURATION_TOLERANCE, 0.0, 1.0))
    collision_term = float(np.clip(collision / COLLISION_TOLERANCE, 0.0, 1.0))
    raw = (
        1.0
        - NAN_WEIGHT * nan_flag
        - PENETRATION_WEIGHT * pen_term
        - SOLVER_WEIGHT * solver_term
        - COLLISION_WEIGHT * collision_term
    )
    score = 0.0 if diverged else round(float(np.clip(raw, 0.0, 1.0)), 6)
    return StabilityBreakdown(
        score=score,
        nonfinite_steps=nonfinite_steps,
        engine_reset=engine_reset,
        diverged=diverged,
        peak_penetration_m=peak,
        solver_saturated_fraction=saturated,
        unexpected_collision_fraction=collision,
    )
