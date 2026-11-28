"""Pass 2 episode selection: stratified quotas + farthest-point sampling (CLAUDE.md 4.2 Pass 2.1).

L2 (``sim``): imports ``schemas``, numpy, pydantic and yaml only (no mujoco, no catalog DB: the
caller passes ``EpisodeRecord`` rows, e.g. from ``Catalog.query_episodes``). The render
orchestration (P1-10, ``sim/pass2_render.py``) consumes :func:`select_for_render`.

Strata. ``stratum_of`` maps an episode to ``"success"`` (``task_success``) or to its
``failure_mode`` (``slip | drop | collision | timeout``; ``none`` = unsuccessful without a failure
mode). ``divergence`` episodes are never rendered (they are also excluded from every count except
the denominator of ``render_fraction``).

Budget. ``B = render_count`` or ``floor(render_fraction * len(episodes) + 0.5)``, clamped to the
number of eligible (non-divergence) episodes. Already rendered episodes count towards ``B``
(idempotent resume): only ``R = max(0, B - already_rendered)`` new episodes are returned, so a
re-run after rendering returns nothing.

Quota algorithm (all integer arithmetic, deterministic; ``apportion`` = largest-remainder with
exact rational shares, ties broken by stratum name):

1. ``target = apportion(B_eff, stratum_weights, caps=stratum sizes)`` with ``B_eff = rendered +
   R``. A stratum smaller than its quota hands the remainder to the others (re-split by weight).
2. ``need_s = clip(target_s - rendered_s, 0, unrendered_s)``. If ``sum(need) > R`` the needs are
   trimmed proportionally (``apportion(R, need, caps=need)``); if ``< R`` the shortfall is topped
   up over strata with spare candidates by weight.
3. Clean quota: ``C = ceil(min_clean_fraction * B_eff) - rendered_clean`` (clamped to ``[0, R]``)
   picks must have ``physics_stability_score >= stability_threshold``. They are allocated over
   strata by ``need`` (capped by the stratum's clean candidates); clean candidates that do not fit
   inside a stratum's need overflow into strata with spare clean candidates (so a clean
   constraint may shift a stratum by a few episodes) and the other picks shrink accordingly.
   If there are fewer clean candidates than ``C`` all of them are used (best effort,
   ``report.clean_selected < report.clean_requested``).
4. Inside a stratum, picks are made by farthest-point sampling (FPS): clean picks first (from the
   clean candidates), then the rest; rendered episodes of the stratum seed the FPS as existing
   centers, so a resumed run extends the coverage instead of repeating it. With no center yet the
   first pick is the candidate farthest from the candidates' centroid.

Metric (:func:`feature_matrix`). Continuous: ``log(object_mass_kg)``, ``surface_friction``,
``gravity_mps2``, ``disturbance_force_n``, each min-max scaled to ``[0, 1]`` and clipped; the
range is the observed min/max over the eligible catalog unless pinned in ``param_ranges`` (raw
units, e.g. the DR bounds of ``configs/sim/dr/default.yaml``); a zero-width range gives an
all-zero column. Categorical: ``robot_model, task_type, ctrl_mode, lighting_preset`` one-hot,
scaled by ``sqrt(categorical_weight / 2)`` so a single mismatch adds exactly
``categorical_weight`` to the squared Euclidean distance (a weighted Hamming term). The distance
is Euclidean in that space.

Determinism. Episodes are processed sorted by ``episode_id`` (unique), so the result does not depend
on input row order. The only randomness is an explicit ``np.random.Generator(config.seed)`` used to
break exact distance ties (``|d - d_max| <= 1e-12``) among the sorted tied candidates.

Order. ``episode_ids`` interleaves the strata proportionally to their pick counts (key
``(i + 0.5) / n_s``, ties by stratum name), so any prefix of the list is stratified and
diverse: interrupting Pass 2 early still leaves a balanced rendered subset.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.sim.robot_descriptor import repo_root

__all__ = [
    "CONTINUOUS_PARAMS",
    "DEFAULT_CONFIG_PATH",
    "STRATA",
    "Pass2SelectConfig",
    "Pass2Selection",
    "SelectionReport",
    "StratumReport",
    "apportion",
    "feature_matrix",
    "load_pass2_select_config",
    "select_for_render",
    "stratum_of",
]

type F64 = NDArray[np.float64]

STRATA: Final[tuple[str, ...]] = ("success", "slip", "drop", "collision", "timeout", "none")
"""Renderable strata (``divergence`` is never rendered)."""

CONTINUOUS_PARAMS: Final[tuple[str, ...]] = (
    "object_mass_kg",
    "surface_friction",
    "gravity_mps2",
    "disturbance_force_n",
)
"""Continuous FPS dimensions in column order (mass enters on a log scale)."""

_CATEGORICAL_FIELDS: Final[tuple[str, ...]] = (
    "robot_model",
    "task_type",
    "ctrl_mode",
    "lighting_preset",
)
_TIE_TOL: Final[float] = 1e-12
DEFAULT_CONFIG_PATH: Final[Path] = repo_root() / "configs" / "sim" / "pass2.yaml"

type Stratum = Literal["success", "slip", "drop", "collision", "timeout", "none"]


def _as_str_dict(value: object) -> dict[str, Any] | None:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else None


class Pass2SelectConfig(BaseModel):
    """Selection parameters (``selection:`` section of ``configs/sim/pass2.yaml``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    render_fraction: FiniteFloat | None = Field(default=0.10, gt=0.0, le=1.0)
    render_count: int | None = Field(default=None, ge=0)
    min_clean_fraction: FiniteFloat = Field(default=0.30, ge=0.0, le=1.0)
    stability_threshold: FiniteFloat = Field(default=0.90, ge=0.0, le=1.0)
    stratum_weights: dict[str, FiniteFloat] = Field(default_factory=lambda: {})
    param_ranges: dict[str, tuple[FiniteFloat, FiniteFloat]] = Field(default_factory=lambda: {})
    categorical_weight: FiniteFloat = Field(default=0.5, ge=0.0)
    seed: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _count_replaces_default_fraction(cls, data: object) -> object:
        raw = _as_str_dict(data)
        if raw is not None and raw.get("render_count") is not None and "render_fraction" not in raw:
            return {**raw, "render_fraction": None}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> Pass2SelectConfig:
        if (self.render_fraction is None) == (self.render_count is None):
            raise ValueError("set exactly one of render_fraction and render_count")
        for name, weight in self.stratum_weights.items():
            if name not in STRATA:
                raise ValueError(f"unknown stratum {name!r}; expected one of {STRATA}")
            if not weight > 0.0:
                raise ValueError(f"stratum weight for {name!r} must be > 0")
        for name, (low, high) in self.param_ranges.items():
            if name not in CONTINUOUS_PARAMS:
                raise ValueError(f"unknown parameter {name!r}; expected one of {CONTINUOUS_PARAMS}")
            if not high > low:
                raise ValueError(f"param_ranges[{name!r}] needs high > low, got ({low}, {high})")
            if name == "object_mass_kg" and not low > 0.0:
                raise ValueError(
                    "param_ranges['object_mass_kg'] is on a log scale: low must be > 0"
                )
        return self


def load_pass2_select_config(path: Path | None = None) -> Pass2SelectConfig:
    """Load and validate the ``selection:`` section (default ``configs/sim/pass2.yaml``)."""
    source = DEFAULT_CONFIG_PATH if path is None else path
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or "selection" not in loaded:
        raise ValueError(f"{source.name}: missing top-level 'selection' section")
    section = cast("dict[str, Any]", loaded)["selection"]
    return Pass2SelectConfig.model_validate(section)


@dataclass(frozen=True)
class StratumReport:
    """Per-stratum accounting. ``requested`` = new renders the quota asked for in this stratum."""

    stratum: str
    weight: float
    total: int  # eligible episodes of the stratum (rendered + unrendered)
    already_rendered: int
    available: int  # eligible and not yet rendered
    target: int  # share of the full budget (step 1 of the module docs)
    requested: int  # quota still to fill after subtracting rendered episodes (step 2-3)
    selected: int


@dataclass(frozen=True)
class SelectionReport:
    budget: int  # B after clamping (rendered episodes included)
    already_rendered: int
    remaining_budget: int  # R: new episodes the run was asked for
    excluded_divergence: int
    clean_requested: int
    clean_selected: int
    strata: tuple[StratumReport, ...]


@dataclass(frozen=True)
class Pass2Selection:
    """Ordered episode ids to render (see module docs, "Order") and the accounting."""

    episode_ids: tuple[str, ...]
    report: SelectionReport


def stratum_of(episode: EpisodeRecord) -> str:
    """``"success"`` for successful episodes, else the failure mode (``"none"`` if unlabeled)."""
    return "success" if episode.task_success else episode.failure_mode.value


def apportion(total: int, weights: Mapping[str, float], caps: Mapping[str, int]) -> dict[str, int]:
    """Split ``total`` units over the keys of ``caps`` proportionally to ``weights``.

    Largest-remainder method with exact rational shares; ``alloc[k] <= caps[k]``; units a capped
    key cannot take are re-split over the rest by weight; ties on the remainder go to the
    alphabetically first key. Allocates ``min(total, sum(caps))`` units. Keys with a
    non-positive weight or cap receive nothing.
    """
    alloc = dict.fromkeys(caps, 0)
    remaining = min(max(total, 0), sum(max(c, 0) for c in caps.values()))
    exact = {k: Fraction(weights.get(k, 0.0)) for k in caps}
    while remaining > 0:
        active = sorted(k for k in caps if alloc[k] < caps[k] and exact[k] > 0)
        if not active:
            break
        wsum = sum((exact[k] for k in active), Fraction(0))
        shares = {k: remaining * exact[k] / wsum for k in active}
        given = {k: min(math.floor(shares[k]), caps[k] - alloc[k]) for k in active}
        for k, g in given.items():
            alloc[k] += g
        remaining -= sum(given.values())
        if remaining <= 0:
            break
        by_remainder = sorted(active, key=lambda k: (-(shares[k] - math.floor(shares[k])), k))
        for k in by_remainder:
            if remaining <= 0:
                break
            if alloc[k] < caps[k]:
                alloc[k] += 1
                remaining -= 1
    return alloc


def feature_matrix(episodes: Sequence[EpisodeRecord], config: Pass2SelectConfig) -> F64:
    """FPS coordinates ``(n, 4 + n_onehot)`` in row order of ``episodes`` (see module docs)."""
    n = len(episodes)
    raw = np.array(
        [
            [
                math.log(e.object_mass_kg),
                e.surface_friction,
                e.gravity_mps2,
                e.disturbance_force_n,
            ]
            for e in episodes
        ],
        dtype=np.float64,
    ).reshape(n, len(CONTINUOUS_PARAMS))
    cont = np.zeros_like(raw)
    for j, name in enumerate(CONTINUOUS_PARAMS):
        pinned = config.param_ranges.get(name)
        if pinned is not None:
            low, high = pinned
            if name == "object_mass_kg":
                low, high = math.log(low), math.log(high)
        elif n:
            low, high = float(raw[:, j].min()), float(raw[:, j].max())
        else:
            low = high = 0.0
        width = high - low
        if width > 0.0:
            cont[:, j] = np.clip((raw[:, j] - low) / width, 0.0, 1.0)
    columns = [cont]
    scale = math.sqrt(config.categorical_weight / 2.0)
    for field in _CATEGORICAL_FIELDS:
        values = [str(getattr(e, field)) for e in episodes]
        levels = sorted(set(values))
        onehot = np.zeros((n, len(levels)), dtype=np.float64)
        index = {v: i for i, v in enumerate(levels)}
        for row, v in enumerate(values):
            onehot[row, index[v]] = scale
        columns.append(onehot)
    return np.concatenate(columns, axis=1)


def _fps(
    x: F64,
    candidates: list[int],
    centers: list[int],
    k: int,
    rng: np.random.Generator,
) -> list[int]:
    """``k`` farthest-point picks among ``candidates`` (row indices into ``x``, sorted)."""
    picks: list[int] = []
    if k <= 0 or not candidates:
        return picks
    cand = np.asarray(candidates, dtype=np.int64)
    points = x[cand]
    min_dist = np.full(len(cand), np.inf)
    for c in centers:
        center = np.asarray(x[c], dtype=np.float64)
        min_dist = np.minimum(min_dist, np.linalg.norm(points - center, axis=1))
    taken = np.zeros(len(cand), dtype=bool)
    # no seed yet: start at the candidate farthest from the candidates' centroid
    score = min_dist if centers else np.linalg.norm(points - points.mean(axis=0), axis=1)
    for _ in range(min(k, len(cand))):
        masked = np.where(taken, -np.inf, score)
        best = float(masked.max())
        tied = np.flatnonzero(masked >= best - _TIE_TOL) if math.isfinite(best) else np.array([])
        if tied.size == 0:  # all scores inf (cannot happen with finite data) -> first free
            tied = np.flatnonzero(~taken)
        pick = int(tied[int(rng.integers(tied.size))]) if tied.size > 1 else int(tied[0])
        taken[pick] = True
        picks.append(int(cand[pick]))
        min_dist = np.minimum(min_dist, np.linalg.norm(points - points[pick], axis=1))
        score = min_dist
    return picks


def select_for_render(
    episodes: Sequence[EpisodeRecord], config: Pass2SelectConfig
) -> Pass2Selection:
    """Choose the episodes to render next (see module docs for the full algorithm).

    Raises:
        ValueError: duplicate ``episode_id`` in ``episodes``.
    """
    ids = [e.episode_id for e in episodes]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode_id in the catalog rows")
    n_all = len(episodes)
    ordered = sorted(
        (e for e in episodes if e.failure_mode is not FailureMode.divergence),
        key=lambda e: e.episode_id,
    )
    excluded = n_all - len(ordered)
    stratum_weights = {s: float(config.stratum_weights.get(s, 1.0)) for s in STRATA}

    if config.render_count is not None:
        wanted = config.render_count
    else:
        assert config.render_fraction is not None  # validated: exactly one is set
        wanted = math.floor(config.render_fraction * n_all + 0.5)
    budget = min(wanted, len(ordered))

    members: dict[str, list[int]] = {s: [] for s in STRATA}
    for i, e in enumerate(ordered):
        members[stratum_of(e)].append(i)
    rendered = {s: [i for i in m if ordered[i].rendered] for s, m in members.items()}
    pending = {s: [i for i in m if not ordered[i].rendered] for s, m in members.items()}
    rendered_total = sum(len(v) for v in rendered.values())
    remaining = max(0, budget - rendered_total)
    budget_eff = rendered_total + remaining

    def is_clean(i: int) -> bool:
        return ordered[i].physics_stability_score >= config.stability_threshold

    caps_total = {s: len(members[s]) for s in STRATA}
    target = apportion(budget_eff, stratum_weights, caps_total)
    deficit = {s: max(0, min(target[s] - len(rendered[s]), len(pending[s]))) for s in STRATA}
    need = dict(deficit)
    if sum(deficit.values()) > remaining:
        need = apportion(remaining, {s: float(v) for s, v in deficit.items()}, deficit)
    elif sum(deficit.values()) < remaining:
        spare = {s: len(pending[s]) - deficit[s] for s in STRATA}
        extra = apportion(remaining - sum(deficit.values()), stratum_weights, spare)
        need = {s: deficit[s] + extra[s] for s in STRATA}

    clean_pending = {s: [i for i in pending[s] if is_clean(i)] for s in STRATA}
    rendered_clean = sum(1 for s in STRATA for i in rendered[s] if is_clean(i))
    clean_requested = min(
        remaining, max(0, math.ceil(config.min_clean_fraction * budget_eff - 1e-9) - rendered_clean)
    )
    clean_cap = {s: min(need[s], len(clean_pending[s])) for s in STRATA}
    clean_alloc = apportion(clean_requested, {s: float(need[s]) for s in STRATA}, clean_cap)
    leftover = min(clean_requested, sum(len(v) for v in clean_pending.values())) - sum(
        clean_alloc.values()
    )
    if leftover > 0:
        spare_clean = {s: len(clean_pending[s]) - clean_alloc[s] for s in STRATA}
        more = apportion(leftover, stratum_weights, spare_clean)
        clean_alloc = {s: clean_alloc[s] + more[s] for s in STRATA}
    rest_budget = remaining - sum(clean_alloc.values())
    rest = {s: max(0, need[s] - clean_alloc[s]) for s in STRATA}
    if sum(rest.values()) > rest_budget:
        rest = apportion(rest_budget, {s: float(v) for s, v in rest.items()}, rest)
    elif sum(rest.values()) < rest_budget:
        spare_rest = {s: len(pending[s]) - clean_alloc[s] - rest[s] for s in STRATA}
        extra = apportion(rest_budget - sum(rest.values()), stratum_weights, spare_rest)
        rest = {s: rest[s] + extra[s] for s in STRATA}

    x = feature_matrix(ordered, config)
    rng = np.random.default_rng(config.seed)
    chosen: dict[str, list[int]] = {s: [] for s in STRATA}
    for s in STRATA:  # fixed order: the rng stream is consumed deterministically
        centers = list(rendered[s])
        first = _fps(x, clean_pending[s], centers, clean_alloc[s], rng)
        centers += first
        taken = set(first)
        others = [i for i in pending[s] if i not in taken]
        second = _fps(x, others, centers, rest[s], rng)
        chosen[s] = first + second

    keyed = [
        ((pos + 0.5) / len(picks), s, ordered[i].episode_id)
        for s, picks in chosen.items()
        for pos, i in enumerate(picks)
    ]
    episode_ids = tuple(eid for _, _, eid in sorted(keyed))

    strata_report = tuple(
        StratumReport(
            stratum=s,
            weight=stratum_weights[s],
            total=len(members[s]),
            already_rendered=len(rendered[s]),
            available=len(pending[s]),
            target=target[s],
            requested=need[s],
            selected=len(chosen[s]),
        )
        for s in STRATA
    )
    clean_selected = sum(1 for picks in chosen.values() for i in picks if is_clean(i))
    report = SelectionReport(
        budget=budget,
        already_rendered=rendered_total,
        remaining_budget=remaining,
        excluded_divergence=excluded,
        clean_requested=clean_requested,
        clean_selected=clean_selected,
        strata=strata_report,
    )
    return Pass2Selection(episode_ids=episode_ids, report=report)
