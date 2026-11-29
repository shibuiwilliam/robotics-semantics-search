"""Per-profile default hard filters (``default_filters`` of ``profiles.yaml``; decision D-030).

A ranking model cannot guarantee a property such as "no corrupted rollout"; a hard filter can
(hard filters are exact on every backend). The orchestrator merges the profile's defaults into the
plan's ``hard_filters`` once per query, on every entry path, so the recall legs receive them
exactly like user filters.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from robosearch.schemas import RangeFilter

__all__ = ["MergedFilters", "describe_filter", "merge_default_filters"]


@dataclass(frozen=True, slots=True)
class MergedFilters:
    """``filters`` = the plan's own filters followed by the applied defaults."""

    filters: tuple[RangeFilter, ...]
    applied: tuple[RangeFilter, ...]
    overridden: tuple[RangeFilter, ...]  # defaults skipped: the plan has a filter on that field


def describe_filter(f: RangeFilter) -> str:
    """A compact, stable text of one filter, e.g. ``params.physics_stability_score>=0.8``."""
    parts: list[str] = []
    if f.gte is not None:
        parts.append(f"{f.field}>={f.gte:g}")
    if f.lte is not None:
        parts.append(f"{f.field}<={f.lte:g}")
    if f.eq is not None:
        parts.append(f"{f.field}={str(f.eq).lower() if isinstance(f.eq, bool) else f.eq}")
    if f.in_ is not None:
        parts.append(
            f"{f.field} in {[str(v).lower() if isinstance(v, bool) else v for v in f.in_]}"
        )
    return " ".join(parts)


def merge_default_filters(
    plan_filters: Sequence[RangeFilter], defaults: Sequence[RangeFilter]
) -> MergedFilters:
    """Add every default whose field the plan does not filter on yet (the plan's filter wins)."""
    present = {f.field for f in plan_filters}
    applied = tuple(d for d in defaults if d.field not in present)
    overridden = tuple(d for d in defaults if d.field in present)
    return MergedFilters((*plan_filters, *applied), applied, overridden)
