"""Ground-truth based profile metrics: diversity, corrupted rollouts, parameter error (ADR-0009 D3).

All three read GROUND-TRUTH scenario fields only (episode parameters and outcomes from the
catalog, the object shape and the dominant phase from the Tier 1 segment table); never a vector,
never a judge grade, never a feature. :class:`GroundTruth` is the per-segment record; the pure
functions below take it plus the spans of :class:`~robosearch.ltr._eval.config.Spans`.

* **Diversity** (``training_data_mining``): ``d(a, b)`` is the mean of 8 per-field distances in
  [0, 1]; ``diversity@10(q)`` is the mean ``d`` over the ``C(n, 2)`` pairs of the first 10
  displayed segments (``n = min(10, |L|)``, skipped when ``n < 2``).
* **Corrupted** (``training_data_mining``): ``failure_mode == divergence`` or
  ``physics_stability_score < corrupt_stability_below`` (a missing stability counts as corrupted:
  the floor is a safety floor).
* **Parameter error** (``sim_config_match``): the normalised Chebyshev distance of the Tier 1
  ``band`` rule to the query's numeric targets, 1.0 when a categorical target differs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from robosearch.ltr._eval.config import Spans

__all__ = [
    "RANGE_FIELD_NAMES",
    "GroundTruth",
    "GroundTruthIndex",
    "diversity_at_k",
    "in_ranges",
    "is_corrupted",
    "pair_distance",
    "param_distance",
    "random_pair_diversity",
]


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """Ground truth of one segment (episode parameters / outcomes + shape and dominant phase)."""

    segment_id: str
    episode_id: str
    robot_model: str | None
    task_type: str | None
    ctrl_mode: str | None
    lighting_preset: str | None
    object_shape: str | None
    phase: str | None
    object_mass_kg: float | None
    surface_friction: float | None
    disturbance_force_n: float | None
    gravity_mps2: float | None
    failure_mode: str | None
    physics_stability_score: float | None
    task_success: bool | None


class GroundTruthIndex:
    """``segment_id -> GroundTruth`` lookup (a thin wrapper that fails loudly on an unknown id)."""

    def __init__(self, rows: Mapping[str, GroundTruth]) -> None:
        self._rows = dict(rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __contains__(self, segment_id: object) -> bool:
        return segment_id in self._rows

    def get(self, segment_id: str) -> GroundTruth:
        try:
            return self._rows[segment_id]
        except KeyError:
            raise KeyError(f"no ground truth for segment {segment_id!r}") from None

    def many(self, ids: Sequence[str]) -> list[GroundTruth]:
        return [self.get(i) for i in ids]

    def ids(self) -> list[str]:
        return sorted(self._rows)


# ---------------------------------------------------------------------------------- diversity
def _cat(a: str | None, b: str | None) -> float:
    return 0.0 if a == b else 1.0


def _num(a: float | None, b: float | None, span: float) -> float:
    if a is None or b is None:
        return 1.0
    return min(1.0, max(0.0, abs(a - b) / span))


def _log_num(a: float | None, b: float | None, span: float) -> float:
    if a is None or b is None or a <= 0.0 or b <= 0.0:
        return 1.0
    return min(1.0, max(0.0, abs(math.log(a) - math.log(b)) / span))


def pair_distance(a: GroundTruth, b: GroundTruth, spans: Spans) -> float:
    """Mean of the 8 per-field distances of ADR-0009 D3 (all in [0, 1]).

    Categorical (0 if equal else 1): robot_model, task_type, lighting_preset, object shape, phase
    (``None`` counts as its own value). Numeric: ``|ln m_a - ln m_b| / ln(1.5/0.05)`` for the mass,
    ``|f_a - f_b| / 1.3`` for the friction, ``|x_a - x_b| / 15`` for the disturbance force.
    """
    parts = (
        _cat(a.robot_model, b.robot_model),
        _cat(a.task_type, b.task_type),
        _cat(a.lighting_preset, b.lighting_preset),
        _cat(a.object_shape, b.object_shape),
        _cat(a.phase, b.phase),
        _log_num(a.object_mass_kg, b.object_mass_kg, spans.mass_log_range),
        _num(a.surface_friction, b.surface_friction, spans.friction_range),
        _num(a.disturbance_force_n, b.disturbance_force_n, spans.disturbance_range),
    )
    return math.fsum(parts) / len(parts)


def diversity_at_k(items: Sequence[GroundTruth], spans: Spans, k: int = 10) -> float | None:
    """Mean pair distance over the first ``k`` items; ``None`` when fewer than 2 are shown."""
    top = list(items[:k])
    if len(top) < 2:
        return None
    dists = [pair_distance(a, b, spans) for a, b in combinations(top, 2)]
    return math.fsum(dists) / len(dists)


def random_pair_diversity(
    pool: Sequence[GroundTruth], spans: Spans, n_pairs: int, seed: int
) -> float | None:
    """``div_random``: mean ``d`` of ``n_pairs`` seeded random pairs of distinct segments of
    ``pool`` (sorted by segment id before drawing, so the number is a function of the set)."""
    if len(pool) < 2 or n_pairs < 1:
        return None
    ordered = sorted(pool, key=lambda g: g.segment_id)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(ordered), size=n_pairs)
    j = rng.integers(0, len(ordered) - 1, size=n_pairs)
    j = j + (j >= i)  # a pair of two DISTINCT segments
    return math.fsum(
        pair_distance(ordered[int(a)], ordered[int(b)], spans) for a, b in zip(i, j, strict=True)
    ) / float(n_pairs)


# ---------------------------------------------------------------------------------- corrupted
def is_corrupted(gt: GroundTruth, stability_below: float) -> bool:
    """Divergence, or stability below the threshold (a missing stability is corrupted)."""
    if gt.failure_mode == "divergence":
        return True
    return gt.physics_stability_score is None or gt.physics_stability_score < stability_below


# ------------------------------------------------------------------------------ parameter error
def param_distance(gt: GroundTruth, targets: Mapping[str, float | str], spans: Spans) -> float:
    """``d_s`` of ADR-0009 D3: max over the present numeric targets of the normalised distance;
    1.0 when a targeted robot / task / ctrl differs or a targeted value is missing; capped at 1."""
    d = 0.0
    for key, value in targets.items():
        if key == "robot_model":
            if gt.robot_model != value:
                return 1.0
        elif key == "task_type":
            if gt.task_type != value:
                return 1.0
        elif key == "ctrl_mode":
            if gt.ctrl_mode != value:
                return 1.0
        elif key == "object_mass_kg":
            if gt.object_mass_kg is None or gt.object_mass_kg <= 0.0 or isinstance(value, str):
                return 1.0
            d = max(d, abs(math.log(gt.object_mass_kg / float(value))) / spans.mass_log_range)
        elif key == "surface_friction":
            if gt.surface_friction is None or isinstance(value, str):
                return 1.0
            d = max(d, abs(gt.surface_friction - float(value)) / spans.friction_range)
        else:
            raise ValueError(f"unknown param target {key!r}")
    return min(1.0, d)


_RANGE_FIELDS = {
    "object_mass_kg": "object_mass_kg",
    "surface_friction": "surface_friction",
    "disturbance_force_n": "disturbance_force_n",
    "gravity_mps2": "gravity_mps2",
    "physics_stability_score": "physics_stability_score",
}
RANGE_FIELD_NAMES: frozenset[str] = frozenset(_RANGE_FIELDS)
"""The fields ``intended.ranges`` may name (with or without the ``params.`` prefix)."""


def in_ranges(gt: GroundTruth, ranges: Mapping[str, Sequence[float]]) -> bool | None:
    """Whether the segment lies inside every hand-written ``intended.ranges`` entry (Tier 2
    ``in_range_rate``); ``None`` when the query has no usable range. A ``params.`` prefix is
    accepted; an unknown field name is an error, a missing segment value is outside the range."""
    checked = 0
    for raw_name, bounds in ranges.items():
        name = raw_name.removeprefix("params.")
        attr = _RANGE_FIELDS.get(name)
        if attr is None:
            raise ValueError(f"unknown range field {raw_name!r}")
        lo, hi = float(bounds[0]), float(bounds[1])
        value: float | None = getattr(gt, attr)
        checked += 1
        if value is None or not lo <= value <= hi:
            return False
    return True if checked else None
