"""Parameter targets and example-derived soft boosts (CLAUDE.md 4.6 ``param_targets``).

``QueryContext.param_targets`` feeds the parameter-proximity features (``delta_mass_abs``,
``robot_model_exact``, ...). Targets are the single value of an ``eq`` / one-element ``in`` filter,
or the midpoint of a closed ``[gte, lte]`` range; hard filters win over soft boosts, and an
example segment's own parameters fill the keys nothing else defined. Only the keys of
``PARAM_TARGET_FEATURES`` exist.
"""

from __future__ import annotations

from typing import Final

from robosearch.schemas import (
    FILTERABLE_FIELDS,
    PARAM_TARGET_FEATURES,
    FilterKind,
    ParsedSearchPlan,
    RangeFilter,
    SegmentDocument,
    SoftBoost,
)

from .config import SimilarConfig

__all__ = ["derive_param_targets", "example_soft_boosts"]

_KEY_OF_FIELD: Final[dict[str, str]] = {path: key for key, path in PARAM_TARGET_FEATURES.items()}


def _target_of(f: RangeFilter) -> float | str | None:
    kind = FILTERABLE_FIELDS[f.field]
    value: object = None
    if f.eq is not None:
        value = f.eq
    elif f.in_ is not None and len(f.in_) == 1:
        value = f.in_[0]
    elif f.gte is not None and f.lte is not None and kind is FilterKind.numeric:
        value = (f.gte + f.lte) / 2.0
    if isinstance(value, bool) or value is None:
        return None
    if kind is FilterKind.numeric:
        return float(value) if isinstance(value, (int, float)) else None
    return value if isinstance(value, str) else None


def derive_param_targets(
    plan: ParsedSearchPlan, example: SegmentDocument | None = None
) -> dict[str, float | str]:
    """Targets of the parameter-proximity features for ``plan`` (and the example, if any)."""
    targets: dict[str, float | str] = {}
    for f in (*plan.hard_filters, *(b.filter for b in plan.soft_boosts)):
        key = _KEY_OF_FIELD.get(f.field)
        if key is None or key in targets:
            continue
        value = _target_of(f)
        if value is not None:
            targets[key] = value
    if example is not None:
        p = example.params
        own: dict[str, float | str] = {
            "object_mass_kg": float(p.object_mass_kg),
            "surface_friction": float(p.surface_friction),
            "robot_model": str(p.robot_model),
            "ctrl_mode": str(p.ctrl_mode),
            "task_type": str(p.task_type),
        }
        for key, value in own.items():
            targets.setdefault(key, value)
    return targets


def _band(value: float, rel_tol: float, abs_floor: float) -> tuple[float, float]:
    half = max(abs(value) * rel_tol, abs_floor)
    return value - half, value + half


def example_soft_boosts(example: SegmentDocument, cfg: SimilarConfig) -> tuple[SoftBoost, ...]:
    """Soft boosts of the ``param_only`` leg that prefer segments with the example's parameters."""
    p = example.params
    mass_lo, mass_hi = _band(float(p.object_mass_kg), cfg.mass_rel_tol, cfg.abs_floor)
    fric_lo, fric_hi = _band(float(p.surface_friction), cfg.friction_rel_tol, cfg.abs_floor)
    return (
        SoftBoost(
            filter=RangeFilter(field="params.robot_model", eq=str(p.robot_model)),
            weight=cfg.robot_weight,
        ),
        SoftBoost(
            filter=RangeFilter(field="params.task_type", eq=str(p.task_type)),
            weight=cfg.task_weight,
        ),
        SoftBoost(
            filter=RangeFilter(field="params.ctrl_mode", eq=str(p.ctrl_mode)),
            weight=cfg.ctrl_weight,
        ),
        SoftBoost(
            filter=RangeFilter(field="params.object_mass_kg", gte=mass_lo, lte=mass_hi),
            weight=cfg.mass_weight,
        ),
        SoftBoost(
            filter=RangeFilter(field="params.surface_friction", gte=fric_lo, lte=fric_hi),
            weight=cfg.friction_weight,
        ),
    )
