"""Use-case presets, result shaping and variation search contracts (ADR-0021 D-9, D-10).

L1 module: imports only sibling schema modules and the standard library. The L4 semantics
(precedence, filter merging, display filters, the axis-to-filter mapping) live in ``search/``;
this module fixes the vocabulary, the validation rules and the shared bin and entity helpers so
that the search layer, the API and the acceptance checks agree on them.
"""

from __future__ import annotations

import bisect
import itertools
import math
from collections.abc import Sequence
from enum import StrEnum
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from .episode import NonEmptyStr
from .ltr import RankingProfile
from .search import LIST_FILTERABLE_FIELDS, RangeFilter, UseCaseName


class VariationAxis(StrEnum):
    """Episode-level axes of ``keep`` / ``vary`` on ``GET /v1/similar/{segment_id}``.

    ``object`` is the target-object entity (:func:`object_entity` of ``mjcf_entities``);
    ``friction_bin`` and ``mass_bin`` are :func:`value_bin` of ``params.surface_friction`` over
    :data:`FRICTION_BIN_EDGES` and of ``params.object_mass_kg`` over :data:`MASS_BIN_EDGES_KG`.
    """

    robot_model = "robot_model"
    task_type = "task_type"
    object_entity = "object"
    task_success = "task_success"
    friction_bin = "friction_bin"
    mass_bin = "mass_bin"


class OutcomeRelation(StrEnum):
    """Outcome of a hit relative to the seed: ``same`` = keep ``task_success``, ``opposite`` =
    vary ``task_success``, ``any`` = no constraint."""

    same = "same"
    opposite = "opposite"
    any = "any"


FRICTION_BIN_EDGES: Final[tuple[float, float]] = (0.5, 1.0)
"""Friction bins: 0 = low ``[0, 0.5)``, 1 = mid ``[0.5, 1.0)``, 2 = high ``[1.0, inf)``. The edges
equal the router qualifiers ``low_friction`` (lte 0.5) and ``high_friction`` (gte 1.0)."""

MASS_BIN_EDGES_KG: Final[tuple[float, float]] = (0.1, 0.65)
"""Mass bins: 0 = light ``[0, 0.1)``, 1 = medium ``[0.1, 0.65)``, 2 = heavy ``[0.65, inf)``. The
edges equal the router qualifiers ``light`` (lte 0.1) and ``heavy`` (gte 0.65)."""

OBJECT_ENTITY_PREFIX: Final[str] = "object_"
"""Prefix of the target-object entity in ``mjcf_entities`` (``object_box``, ``object_sphere``)."""


def value_bin(value: float, edges: Sequence[float]) -> int:
    """Index of the bin of ``value``: ``bisect_right(edges, value)``, in ``0..len(edges)``.

    A value equal to an edge falls into the upper bin (bins are ``[lower, upper)``); a value
    below the first edge (negative included) is bin 0. Raises ``ValueError`` for a NaN value or
    for edges that are not finite and strictly increasing.
    """
    if math.isnan(value):
        raise ValueError("value_bin needs a non-NaN value")
    if not all(math.isfinite(e) for e in edges) or any(
        b <= a for a, b in itertools.pairwise(edges)
    ):
        raise ValueError(f"bin edges must be finite and strictly increasing, got {tuple(edges)}")
    return bisect.bisect_right(edges, value)


def object_entity(entities: Sequence[str]) -> str | None:
    """The first entity starting with :data:`OBJECT_ENTITY_PREFIX`; ``None`` if there is none."""
    return next((e for e in entities if e.startswith(OBJECT_ENTITY_PREFIX)), None)


def _check_variation(
    keep: tuple[VariationAxis, ...], vary: tuple[VariationAxis, ...], outcome: OutcomeRelation
) -> None:
    for name, axes in (("keep", keep), ("vary", vary)):
        if len(set(axes)) != len(axes):
            raise ValueError(f"{name} must not repeat an axis, got {[a.value for a in axes]}")
    both = sorted(a.value for a in set(keep) & set(vary))
    if both:
        raise ValueError(f"an axis cannot be both kept and varied: {both}")
    if outcome is not OutcomeRelation.any and VariationAxis.task_success in (*keep, *vary):
        raise ValueError(
            f"outcome={outcome.value!r} already constrains task_success; "
            "drop task_success from keep/vary or use outcome='any'"
        )


class VariationRequest(BaseModel):
    """Resolved ``keep`` / ``vary`` / ``outcome`` of a similar-segment request (ADR-0021 D-9).

    Rules: no axis repeats inside ``keep`` or ``vary``; ``keep`` and ``vary`` are disjoint; an
    ``outcome`` other than ``any`` forbids ``task_success`` in ``keep`` and ``vary``. The default
    (empty, empty, ``any``) adds no filter.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    keep: tuple[VariationAxis, ...] = ()
    vary: tuple[VariationAxis, ...] = ()
    outcome: OutcomeRelation = OutcomeRelation.any

    @model_validator(mode="after")
    def _rules(self) -> VariationRequest:
        _check_variation(self.keep, self.vary, self.outcome)
        return self

    @property
    def effective_keep(self) -> tuple[VariationAxis, ...]:
        """``keep`` plus ``task_success`` when ``outcome`` is ``same``."""
        extra = (VariationAxis.task_success,) if self.outcome is OutcomeRelation.same else ()
        return (*self.keep, *extra)

    @property
    def effective_vary(self) -> tuple[VariationAxis, ...]:
        """``vary`` plus ``task_success`` when ``outcome`` is ``opposite``."""
        extra = (VariationAxis.task_success,) if self.outcome is OutcomeRelation.opposite else ()
        return (*self.vary, *extra)


class ResultShaping(BaseModel):
    """The resolved display shaping L4 applies after NMS (ADR-0021 D-9).

    ``max_per_episode=None`` means no cap; the default instance reproduces today's output.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_per_episode: int | None = Field(default=None, ge=1, le=1000)
    exclude_same_episode: bool = False


class UseCaseExample(BaseModel):
    """One example query of a preset, in English and Japanese."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    en: NonEmptyStr
    ja: NonEmptyStr


class UseCasePreset(BaseModel):
    """A use-case preset (``configs/search/usecases/<name>.yaml``; ADR-0021 D-9, D-10).

    Every optional field left at ``None`` (or empty) means "not set by the preset": the request
    value, else today's default, applies. ``keep`` / ``vary`` / ``outcome`` are used only with a
    seed segment (``/v1/similar``) and obey the :class:`VariationRequest` rules
    (``outcome=None`` counts as ``any``). ``default_filters`` holds at most one filter per scalar
    field (filters on list fields such as ``mjcf_entities`` may repeat and are ANDed).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: UseCaseName
    description: NonEmptyStr
    ranking_profile: RankingProfile | None = None
    default_filters: tuple[RangeFilter, ...] = ()
    top_k: int | None = Field(default=None, ge=1, le=200)  # at most the API hard cap MAX_TOP_K
    mmr_lambda: FiniteFloat | None = Field(default=None, ge=0.0, le=1.0)
    max_per_episode: int | None = Field(default=None, ge=1, le=1000)
    exclude_same_episode: bool | None = None
    keep: tuple[VariationAxis, ...] = ()
    vary: tuple[VariationAxis, ...] = ()
    outcome: OutcomeRelation | None = None
    example_queries: tuple[UseCaseExample, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _rules(self) -> UseCasePreset:
        _check_variation(self.keep, self.vary, self.outcome or OutcomeRelation.any)
        scalar = [f.field for f in self.default_filters if f.field not in LIST_FILTERABLE_FIELDS]
        repeated = sorted({f for f in scalar if scalar.count(f) > 1})
        if repeated:
            raise ValueError(f"default_filters repeat scalar fields: {repeated}")
        return self
