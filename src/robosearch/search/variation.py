"""Variation search for similar-to-segment queries (L4; ADR-0021 D-9, P6-C5).

From a seed segment, a resolved :class:`~robosearch.schemas.VariationRequest` becomes:

* **keep** axes (``effective_keep``: ``keep`` plus ``task_success`` for ``outcome=same``) ->
  exact hard filters built from the seed's values (one extra filter tier, between the request's
  filters and the preset's ``default_filters``);
* **vary** axes (``effective_vary``: ``vary`` plus ``task_success`` for ``outcome=opposite``) ->
  display filters with the suppression reason ``vary_axis`` that keep only candidates whose
  value differs from the seed's, except ``task_success``, which becomes the exact hard filter
  ``params.task_success eq not seed`` (equivalent for a bool, better recall).

Axis mapping (D-9 table):

============== ====================================== =========================================
Axis           Seed value                             keep filter
============== ====================================== =========================================
robot_model    ``params.robot_model``                 ``params.robot_model eq seed``
task_type      ``params.task_type``                   ``params.task_type eq seed``
object         ``object_entity(seed.mjcf_entities)``  ``mjcf_entities eq seed`` (list field)
task_success   ``params.task_success``                ``params.task_success eq seed``
friction_bin   ``value_bin(surface_friction, ...)``   ``params.surface_friction`` on the bin
mass_bin       ``value_bin(object_mass_kg, ...)``     ``params.object_mass_kg`` on the bin
============== ====================================== =========================================

A bin filter is ``gte`` the bin's lower edge (omitted for bin 0) and ``lte
math.nextafter(upper, -inf)`` (omitted for the last bin), i.e. exactly the bin interval
``[lower, upper)`` of :func:`~robosearch.schemas.value_bin`. A vary predicate on ``object``
keeps a candidate only when its own ``object_entity`` is defined and differs from the seed's.
An ``object`` axis on a seed without an ``object_*`` entity raises
:class:`SeedHasNoObjectError` (API: 422 ``seed_has_no_object``); a variation hard filter on a
scalar field the request already filters on raises :class:`VariationConflictsFilterError`
(API: 422 ``variation_conflicts_filter``).

Every axis is an episode-level value (all segments of an episode share it), so the vary
predicates are episode-level display filters, which keeps "NMS first" equivalent to "NMS after
the filters" (:mod:`robosearch.search.postprocess`). Pure and deterministic; no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from robosearch.schemas import (
    FRICTION_BIN_EDGES,
    LIST_FILTERABLE_FIELDS,
    MASS_BIN_EDGES_KG,
    CandidatePayload,
    RangeFilter,
    SegmentDocument,
    VariationAxis,
    VariationRequest,
    object_entity,
    value_bin,
)
from robosearch.search.postprocess import DisplayFilter

__all__ = [
    "AXIS_FIELD",
    "NO_VARIATION",
    "SeedHasNoObjectError",
    "VariationConflictsFilterError",
    "VariationError",
    "VariationPlan",
    "axis_value",
    "check_conflicts",
    "describe_variation",
    "keep_filter",
    "plan_variation",
    "vary_filter",
]

NO_VARIATION: Final[VariationRequest] = VariationRequest()
"""The default variation (no keep, no vary, ``outcome=any``): adds nothing."""

AXIS_FIELD: Final[Mapping[VariationAxis, str]] = MappingProxyType(
    {
        VariationAxis.robot_model: "params.robot_model",
        VariationAxis.task_type: "params.task_type",
        VariationAxis.object_entity: "mjcf_entities",
        VariationAxis.task_success: "params.task_success",
        VariationAxis.friction_bin: "params.surface_friction",
        VariationAxis.mass_bin: "params.object_mass_kg",
    }
)
"""The filterable field each axis filters on (``mjcf_entities`` is a list field)."""

_BIN_EDGES: Final[Mapping[VariationAxis, tuple[float, ...]]] = MappingProxyType(
    {
        VariationAxis.friction_bin: FRICTION_BIN_EDGES,
        VariationAxis.mass_bin: MASS_BIN_EDGES_KG,
    }
)

AxisValue = str | bool | int
"""A seed's value on one axis: a name, the outcome flag or a bin index."""


class VariationError(ValueError):
    """A variation request that cannot be applied to its seed; ``code`` is the API error code."""

    code: str = "invalid_variation"


class SeedHasNoObjectError(VariationError):
    """The ``object`` axis was requested but the seed has no ``object_*`` entity."""

    code = "seed_has_no_object"

    def __init__(self, segment_id: str) -> None:
        self.segment_id = segment_id
        super().__init__(
            f"seed segment {segment_id!r} has no object_* entity; "
            "the 'object' axis cannot be kept or varied"
        )


class VariationConflictsFilterError(VariationError):
    """A keep axis (or ``task_success`` from ``vary`` / ``outcome``) filters a scalar field the
    request already filters on; ``fields`` lists them in axis order."""

    code = "variation_conflicts_filter"

    def __init__(self, fields: Sequence[str]) -> None:
        self.fields: tuple[str, ...] = tuple(fields)
        super().__init__(
            f"the variation filters fields the request already filters on: {list(self.fields)}; "
            "drop the request filter or the axis"
        )


def _require_object(doc: SegmentDocument) -> str:
    entity = object_entity(doc.mjcf_entities)
    if entity is None:
        raise SeedHasNoObjectError(doc.segment_id)
    return entity


def axis_value(doc: SegmentDocument, axis: VariationAxis) -> AxisValue | None:
    """The value of ``doc`` on ``axis`` (``None`` only for ``object`` without an entity)."""
    p = doc.params
    if axis is VariationAxis.robot_model:
        return p.robot_model
    if axis is VariationAxis.task_type:
        return p.task_type
    if axis is VariationAxis.object_entity:
        return object_entity(doc.mjcf_entities)
    if axis is VariationAxis.task_success:
        return p.task_success
    if axis is VariationAxis.friction_bin:
        return value_bin(p.surface_friction, FRICTION_BIN_EDGES)
    return value_bin(p.object_mass_kg, MASS_BIN_EDGES_KG)


def _bin_filter(field: str, edges: Sequence[float], index: int) -> RangeFilter:
    """``field`` restricted to bin ``index`` of ``edges`` (``[lower, upper)``)."""
    lower = None if index == 0 else edges[index - 1]
    upper = None if index >= len(edges) else math.nextafter(edges[index], -math.inf)
    return RangeFilter(field=field, gte=lower, lte=upper)


def keep_filter(seed: SegmentDocument, axis: VariationAxis) -> RangeFilter:
    """The exact hard filter that keeps ``axis`` equal to the seed's value."""
    field = AXIS_FIELD[axis]
    if axis is VariationAxis.object_entity:
        return RangeFilter(field=field, eq=_require_object(seed))
    if axis in _BIN_EDGES:
        edges = _BIN_EDGES[axis]
        bin_index = axis_value(seed, axis)
        assert isinstance(bin_index, int)
        return _bin_filter(field, edges, bin_index)
    return RangeFilter(field=field, eq=axis_value(seed, axis))


def vary_filter(seed: SegmentDocument, axis: VariationAxis) -> DisplayFilter:
    """The display filter (reason ``vary_axis``) that keeps candidates differing from the seed
    on ``axis``. Not used for ``task_success`` (an exact hard filter, see
    :func:`plan_variation`), though it is correct for it as well."""
    if axis is VariationAxis.object_entity:
        seed_entity = _require_object(seed)

        def keep_object(c: CandidatePayload) -> bool:
            entity = object_entity(c.segment.mjcf_entities)
            return entity is not None and entity != seed_entity

        return DisplayFilter(reason="vary_axis", keep=keep_object)
    seed_value = axis_value(seed, axis)

    def keep(c: CandidatePayload) -> bool:
        return axis_value(c.segment, axis) != seed_value

    return DisplayFilter(reason="vary_axis", keep=keep)


@dataclass(frozen=True, slots=True)
class VariationPlan:
    """What a variation adds to one similar-segment query.

    ``hard_filters``: the keep filters in ``effective_keep`` order, then the ``task_success``
    filter of a varied outcome (the variation filter tier). ``display_filters``: one
    ``vary_axis`` predicate per varied axis other than ``task_success``, in ``effective_vary``
    order. ``notes``: the response notes stating the variation (empty for the default).
    """

    hard_filters: tuple[RangeFilter, ...] = ()
    display_filters: tuple[DisplayFilter, ...] = ()
    notes: tuple[str, ...] = ()


def describe_variation(variation: VariationRequest) -> str:
    """A stable one-line text, e.g. ``keep=['robot_model'], vary=[], outcome=any``."""
    return (
        f"keep={[a.value for a in variation.keep]}, vary={[a.value for a in variation.vary]}, "
        f"outcome={variation.outcome.value}"
    )


def plan_variation(seed: SegmentDocument, variation: VariationRequest) -> VariationPlan:
    """The filters of ``variation`` around ``seed`` (module docstring).

    The default variation gives an empty plan (no filter, no note). Raises
    :class:`SeedHasNoObjectError` when ``object`` is kept or varied on a seed without an
    ``object_*`` entity.
    """
    if variation == NO_VARIATION:
        return VariationPlan()
    hard = [keep_filter(seed, axis) for axis in variation.effective_keep]
    display: list[DisplayFilter] = []
    for axis in variation.effective_vary:
        if axis is VariationAxis.task_success:
            hard.append(RangeFilter(field=AXIS_FIELD[axis], eq=not seed.params.task_success))
        else:
            display.append(vary_filter(seed, axis))
    axes = (*variation.effective_keep, *variation.effective_vary)
    seed_values = ", ".join(f"{a.value}={_show(axis_value(seed, a))}" for a in axes)
    notes = (f"variation: {describe_variation(variation)}", f"variation seed: {seed_values}")
    return VariationPlan(tuple(hard), tuple(display), notes)


def _show(value: AxisValue | None) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def check_conflicts(plan: VariationPlan, request_filters: Sequence[RangeFilter]) -> None:
    """Raise :class:`VariationConflictsFilterError` when a variation hard filter and a request
    filter are on the same scalar field (ADR-0021 D-9: a contradiction, never silently merged)."""
    requested = {f.field for f in request_filters if f.field not in LIST_FILTERABLE_FIELDS}
    clash = [f.field for f in plan.hard_filters if f.field in requested]
    if clash:
        raise VariationConflictsFilterError(clash)
