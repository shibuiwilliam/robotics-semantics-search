"""ER-Sim-Bench scorer: stored ER records against the physics ground truth (ADR-0023 D-3/D-4/D-9).

L3 (``pipeline``). Reads :class:`~robosearch.schemas.er.ERRecord` items that were written by the
bench runner and scores every answer against the objects of
:mod:`robosearch.pipeline._er.ground_truth` (masks, boxes, counts, contact pixels, goal times,
progress buckets). **Nothing here calls a provider, the guard, the network or a renderer**: the
inputs are lake records and the lake (invariants 11 and 15), so a report regenerates byte-for-byte
offline (G7-3).

What is scored (the item kinds are data, ``configs/pipeline/er/scoring.yaml``)
------------------------------------------------------------------------------
``point_named`` (hit rate, pixel distance), ``point_all`` (precision, recall), ``boxes``
(precision at IoU 0.5, recall, mean IoU), ``count`` (exact rate, absolute error), ``contact``
(share within 10 px scaled by ``W / 320``, median error), ``trajectory`` (2D valid rate, each test),
``outcome_binary`` and ``outcome_mode`` (accuracy, per-failure-mode recall, unclear rate),
``completion`` and ``failure_time`` (share within each tolerance, MAE, null-correct rate on episodes
without a ground-truth time), ``progress`` and ``progress_within1`` (exact, within one bucket, mean
bucket distance, confusion matrix, ambiguous share), ``counterfactual`` (accuracy against the base
rate and the monotone prior) and the report-only ``moment_mp4`` (documented-prompt comparability).

Statistics (D-4)
----------------
Rates carry a Wilson 95 % interval from :func:`robosearch.schemas.er.wilson_lower` (the upper bound
is ``1 - wilson_lower(n - k, n)``; no second implementation). Several items of one episode are not
independent: the interval and the trust bound use the pooled rate ``p = k / N`` with the sample size
``E`` = the number of distinct units (episodes; pairs for counterfactuals) and ``k_eff =
round(p * E)``. Means and MAE carry an episode-level percentile bootstrap (2,000 resamples) from an
explicit ``np.random.Generator`` that is seeded per cell (invariant 9). A cell with fewer than
``min_units`` units is flagged ``insufficient``; it is reported, never dropped. Failed items,
excluded items (with a reason code), ambiguous progress cuts and episodes without ground truth are
counted, never scored by hand and never silent. No NaN: empty slices give ``None`` and zero-variance
samples give a collapsed interval.

Time (invariant 2): a returned frame label maps to the stored ``t_sec`` of the frame that carried
it in the item (``item.frames``), a frame is addressed by its persisted timestamp, a progress cut is
the stored time of its last frame. Nothing is derived from ``k / fps``.

Partitions never mix (invariant 15, D-5): :func:`score_records` takes the records of exactly one
partition and raises :class:`MixedPartitionError` otherwise.

Trust (D-9): :func:`evaluate_trust` and :func:`build_trust_policy` are pure functions from measured
counts to the tier (``hard_filter`` / ``pseudo_label`` / ``soft_boost`` / ``audit_only`` or ``none``
for an unmeasured capability) using the helpers of :mod:`robosearch.schemas.er`; with an existing
:class:`~robosearch.schemas.er.TrustPolicy`, :func:`policy_conflicts` lists every use the policy
grants that the measurement does not support.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.pipeline._er.config import DEFAULT_GT_CONFIG_PATH, GtConfig
from robosearch.pipeline._er.errors import GtUnavailableError
from robosearch.pipeline._er.ground_truth import (
    CompletionStatus,
    EpisodeFacts,
    FrameGroundTruth,
    GroundTruthReader,
)
from robosearch.pipeline._er.temporal import binary_outcome_correct, outcome_mode_agrees
from robosearch.schemas.er import (
    ER_ANSWER_MODELS,
    TRUST_CAPABILITIES,
    TRUST_DEFAULT_CAP_DIMENSIONS,
    TRUST_DIMENSIONS,
    ERBoxList,
    ERCount,
    ERCounterfactualAnswer,
    ERMoment,
    EROutcome,
    ERPartition,
    ERPointList,
    ERProgress,
    ERProgressAnswer,
    ERRecord,
    ERRecordItem,
    ERTemporalAnswer,
    ERTrajectory,
    TrustCapability,
    TrustCell,
    TrustPolicy,
    TrustStratum,
    TrustThresholds,
    TrustUse,
    canonical_json_bytes,
    default_trust_tier,
    trust_tier,
    wilson_lower,
)
from robosearch.storage.er_store import PartitionManifest, partition_manifest

__all__ = [
    "BENCH_CAPABILITIES",
    "DEFAULT_SCORING_CONFIG_PATH",
    "REPORT_ONLY_CAPABILITIES",
    "CapabilityTrust",
    "CounterfactualTruth",
    "EpisodeScore",
    "Exclusion",
    "MeasuredCapability",
    "MeasuredCell",
    "MetricSpec",
    "MixedPartitionError",
    "Obs",
    "PolicyConflict",
    "ScoreSet",
    "ScoringConfig",
    "ScoringError",
    "Summary",
    "TrustDecision",
    "TruthFactory",
    "build_trust_policy",
    "default_strata",
    "evaluate_trust",
    "load_scoring_config",
    "metric_specs",
    "policy_conflicts",
    "score_episode",
    "score_records",
    "summarise",
    "trust_metric_id",
]

F64 = NDArray[np.float64]
type Json = dict[str, Any]

DEFAULT_SCORING_CONFIG_PATH: Final[Path] = DEFAULT_GT_CONFIG_PATH.parent / "scoring.yaml"

BENCH_CAPABILITIES: Final[tuple[str, ...]] = tuple(
    c for c in TRUST_CAPABILITIES if not c.startswith("media_parse.")
)
"""The capabilities this scorer measures (the ``media_parse.*`` rows belong to the D3 addendum)."""
REPORT_ONLY_CAPABILITIES: Final[tuple[str, ...]] = ("moment_mp4",)
"""Measured and reported, but not part of the trust policy's closed list."""

_ITEM_ID: Final[re.Pattern[str]] = re.compile(r"^(?P<base>[^#]+)(?:#r(?P<repeat>[1-9][0-9]*))?$")
_ANSWER_LABEL: Final[re.Pattern[str]] = re.compile(r"^(F[0-9]{2})[A-Z]?$")
_TIME_GUARD_SEC: Final[float] = 1e-9


# ====================================================================================== errors
class ScoringError(RuntimeError):
    """The records or the configuration cannot be scored (messages carry ids, never paths)."""


class MixedPartitionError(ScoringError):
    """Records of more than one partition (or two records of one episode) were given (D-5)."""


# ===================================================================================== config
class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


ItemKind = Literal[
    "point_named",
    "point_all",
    "boxes",
    "count",
    "contact",
    "trajectory",
    "temporal",
    "progress",
    "moment_mp4",
    "counterfactual",
]


class BootstrapConfig(_Frozen):
    resamples: int = Field(gt=0)
    seed: int = Field(ge=0)
    tag: int = Field(ge=0)
    lower_percentile: FiniteFloat = Field(ge=0.0, le=100.0)
    upper_percentile: FiniteFloat = Field(ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _ordered(self) -> BootstrapConfig:
        if not self.lower_percentile < self.upper_percentile:
            raise ValueError("bootstrap.lower_percentile must be below upper_percentile")
        return self


class StrataConfig(_Frozen):
    dimensions: tuple[str, ...] = Field(min_length=1)
    min_units: int = Field(ge=1)

    @model_validator(mode="after")
    def _known(self) -> StrataConfig:
        bad = [d for d in self.dimensions if d not in TRUST_DIMENSIONS]
        if bad or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError(f"strata.dimensions must be distinct members of {TRUST_DIMENSIONS}")
        return self


class PointAllConfig(_Frozen):
    hit_kinds: tuple[str, ...] = Field(min_length=1)


class ContactConfig(_Frozen):
    within_px_at_reference: FiniteFloat = Field(gt=0.0)
    reference_width_px: int = Field(gt=0)


class TemporalScoringConfig(_Frozen):
    tolerances_sec: tuple[FiniteFloat, ...] = Field(min_length=1)
    primary_tolerance_sec: FiniteFloat = Field(gt=0.0)

    @model_validator(mode="after")
    def _primary_listed(self) -> TemporalScoringConfig:
        if any(t <= 0.0 for t in self.tolerances_sec):
            raise ValueError("temporal.tolerances_sec must be positive")
        if self.primary_tolerance_sec not in self.tolerances_sec:
            raise ValueError("temporal.primary_tolerance_sec must be one of tolerances_sec")
        return self


class ProgressScoringConfig(_Frozen):
    within_buckets: int = Field(ge=0)


class CounterfactualScoringConfig(_Frozen):
    base_rate: FiniteFloat = Field(gt=0.0, lt=1.0)


class ScoringConfig(_Frozen):
    """``configs/pipeline/er/scoring.yaml`` (module docs). Unknown keys are rejected."""

    version: Literal[1]
    description: str = ""
    bootstrap: BootstrapConfig
    strata: StrataConfig
    items: Mapping[str, ItemKind]
    units: Mapping[str, Literal["episode", "item"]]
    point_all: PointAllConfig
    contact: ContactConfig
    temporal: TemporalScoringConfig
    progress: ProgressScoringConfig
    counterfactual: CounterfactualScoringConfig
    failure_modes: tuple[str, ...] = Field(min_length=1)
    gt_unavailable_flags: tuple[str, ...]
    rounding_digits: int = Field(ge=0, le=12)

    @model_validator(mode="after")
    def _known_capabilities(self) -> ScoringConfig:
        known = {*BENCH_CAPABILITIES, *REPORT_ONLY_CAPABILITIES}
        for name in (*self.units, *self.gt_unavailable_flags):
            if name not in known:
                raise ValueError(f"unknown capability {name!r} in scoring config")
        return self

    def sha256(self) -> str:
        """Digest of the validated values (enters the report, so a changed config is visible)."""
        return hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()


def load_scoring_config(path: str | Path = DEFAULT_SCORING_CONFIG_PATH) -> ScoringConfig:
    """Parse and validate a scoring YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return ScoringConfig.model_validate(cast("Mapping[str, object]", raw))


# ============================================================================= metric registry
MetricKind = Literal["rate", "mean", "median"]


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """One metric of a capability: how to aggregate it and whether strata cells are reported."""

    kind: MetricKind
    description: str
    by_stratum: bool = False


def _tol_name(tol: float) -> str:
    return f"within_{tol:g}s"


def metric_specs(cfg: ScoringConfig) -> dict[str, dict[str, MetricSpec]]:
    """Capability -> metric -> spec, in report order (``primary`` first; it feeds the trust)."""
    px = f"{cfg.contact.within_px_at_reference:g}"
    ptol = cfg.temporal.primary_tolerance_sec

    def moment(what: str) -> dict[str, MetricSpec]:
        out = {
            "primary": MetricSpec(
                "rate",
                f"share within {ptol:g} s of the ground-truth {what} (a null answer misses)",
                True,
            )
        }
        for tol in cfg.temporal.tolerances_sec:
            out[_tol_name(tol)] = MetricSpec("rate", f"share within {tol:g} s", False)
        out["abs_error_sec"] = MetricSpec(
            "mean", f"mean absolute {what} error [s] over answered episodes with a truth", True
        )
        out["null_correct"] = MetricSpec(
            "rate", f"null answer on episodes without a ground-truth {what}", False
        )
        return out

    mode_recall = {
        f"mode_recall.{m}": MetricSpec("rate", f"recall of failure mode {m} (unclear is a miss)")
        for m in cfg.failure_modes
    }
    return {
        "point_named": {
            "primary": MetricSpec("rate", "hit rate of the first point on the target", True),
            "pixel_distance_px": MetricSpec(
                "mean", "mean distance [px] of the first point to the target mask", True
            ),
            "extra_points": MetricSpec("mean", "mean number of points beyond the first"),
            "empty": MetricSpec("rate", "empty answer for a visible target"),
            "refusal_correct": MetricSpec(
                "rate", "empty answer where the target is not visible (correct refusal)"
            ),
        },
        "point_all": {
            "primary": MetricSpec("rate", "precision: share of returned points on an item", True),
            "recall": MetricSpec("rate", "share of visible scene objects hit by a point", True),
            "n_returned": MetricSpec("mean", "mean number of returned points"),
            "empty": MetricSpec("rate", "empty answer"),
        },
        "boxes": {
            "primary": MetricSpec("rate", "precision at IoU >= 0.5 (Hungarian, same family)", True),
            "recall": MetricSpec("rate", "recall at IoU >= 0.5", True),
            "mean_iou": MetricSpec("mean", "mean IoU of the matched pairs", True),
            "empty": MetricSpec("rate", "empty answer"),
        },
        "count": {
            "primary": MetricSpec("rate", "exact count rate", True),
            "abs_error": MetricSpec("mean", "mean absolute count error", True),
            "signed_error": MetricSpec("mean", "mean signed count error (ER minus truth)"),
        },
        "contact": {
            "primary": MetricSpec("rate", f"share within {px} px at 320 wide (scaled)", True),
            "error_px_mean": MetricSpec("mean", "mean contact error [px]", True),
            "error_px_median": MetricSpec("median", "median contact error [px]"),
            "empty": MetricSpec("rate", "empty answer"),
        },
        "trajectory": {
            "primary": MetricSpec("rate", "2D valid rate (every applicable test holds)", True),
            "start_on_object": MetricSpec("rate", "start inside the target mask"),
            "end_in_region": MetricSpec("rate", "end inside the target region (where one exists)"),
            "clear_of_obstacles": MetricSpec("rate", "polyline clear of obstacles and distractors"),
        },
        "outcome_binary": {
            "primary": MetricSpec(
                "rate", "binary success accuracy (unclear counts as wrong)", True
            ),
            "unclear_rate": MetricSpec("rate", "share of unclear answers"),
        },
        "outcome_mode": {
            "primary": MetricSpec("rate", "failure-mode agreement, unclear excluded", True),
            **mode_recall,
        },
        "completion": moment("completion time"),
        "failure_time": moment("failure time"),
        "progress": {
            "primary": MetricSpec("rate", "exact progress bucket rate", True),
            "bucket_distance": MetricSpec("mean", "mean bucket distance", True),
        },
        "progress_within1": {
            "primary": MetricSpec(
                "rate", f"share within {cfg.progress.within_buckets} bucket(s)", True
            ),
        },
        "counterfactual": {
            "primary": MetricSpec(
                "rate", f"accuracy against the base rate {cfg.counterfactual.base_rate:g}", True
            ),
            "prior_accuracy": MetricSpec(
                "rate", "accuracy of the monotone prior on the same pairs"
            ),
        },
        "moment_mp4": moment("completion time (documented MP4 prompt)"),
    }


def trust_metric_id(capability: str, cfg: ScoringConfig) -> str:
    """The metric id written to a trust policy for ``capability`` (ADR-0023 D-9)."""
    ptol = _tol_name(cfg.temporal.primary_tolerance_sec)
    ids = {
        "point_named": "hit_rate",
        "point_all": "precision",
        "boxes": "precision_iou50",
        "count": "exact_rate",
        "contact": "share_within_px",
        "trajectory": "valid_rate",
        "outcome_binary": "accuracy",
        "outcome_mode": "mode_accuracy",
        "completion": f"share_{ptol}",
        "failure_time": f"share_{ptol}",
        "progress": "exact_rate",
        "progress_within1": f"share_within_{cfg.progress.within_buckets}_bucket",
        "counterfactual": "accuracy",
    }
    try:
        return ids[capability]
    except KeyError:
        raise ValueError(f"{capability!r} is not a capability measured by the scorer") from None


# ====================================================================================== types
TruthFactory = Callable[[str], GroundTruthReader]
"""``episode_id -> GroundTruthReader`` (a context manager); the scorer closes every reader."""


@dataclass(frozen=True, slots=True)
class CounterfactualTruth:
    """Truth of one counterfactual pair item: which attempt fails, the varied axis, the prior.

    ``failing_choice`` is the letter (``A`` / ``B``) of the attempt that fails in the simulation
    (the A/B position is drawn by the bench runner with a seeded generator); ``prior_choice`` is
    the letter that the monotone prior (lower friction, higher mass fails) names, or ``None`` where
    the axis has no monotone prior (shape, controller style).
    """

    failing_choice: Literal["A", "B"]
    axis: str
    prior_choice: Literal["A", "B"] | None = None


@dataclass(frozen=True, slots=True)
class Obs:
    """One scored observation: ``num`` of ``den``.

    A rate: successes of trials; a mean: a value of 1 (``den == 1``).

    ``item_id`` has no repeat suffix; ``repeat`` is 1 for the base run. ``tags`` are extra strata
    of this observation only (the varied axis of a counterfactual pair).
    """

    capability: str
    metric: str
    episode_id: str
    item_id: str
    repeat: int
    num: float
    den: float
    tags: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class Exclusion:
    """An item (or a capability of it) that could not be scored, with a stable reason code."""

    capability: str
    reason: str
    episode_id: str
    item_id: str
    repeat: int = 1


@dataclass(frozen=True, slots=True)
class EpisodeScore:
    """Everything the scorer learned from one episode record."""

    episode_id: str
    strata: tuple[tuple[str, str], ...]
    task_type: str | None
    task_success: bool | None
    failure_mode: str | None
    completion_status: str | None
    observations: tuple[Obs, ...] = ()
    exclusions: tuple[Exclusion, ...] = ()
    confusion: tuple[tuple[int, int], ...] = ()
    """``(truth bucket index, ER bucket index)`` of every scored progress cut."""
    items_by_prompt: tuple[tuple[str, int, int], ...] = ()
    """``(prompt id, ok, failed)`` per prompt id."""
    notes: tuple[str, ...] = ()
    episode_excluded: str | None = None
    goal_true_at_end: bool | None = None
    """The goal predicate holds at the last stored sample (A-8 diagnostic of the outcome label)."""


@dataclass(frozen=True)
class ScoreSet:
    """The scored episodes of ONE partition plus the record manifest (counts and digest).

    ``sample_episode_ids`` are the ids of the benchmark sample (``None``: not stated). The scored
    episodes are the sample plus the counterfactual hosts outside it, so the report states the
    sample size and the scored count separately (ADR-0023 D-4).
    """

    partition: ERPartition
    episodes: tuple[EpisodeScore, ...]
    manifest: PartitionManifest
    sample_episode_ids: tuple[str, ...] | None = None


# ================================================================================= strata
def default_strata(facts: EpisodeFacts) -> dict[str, str]:
    """The strata the ground truth itself knows: scenario, shape, robot and outcome.

    ``scenario`` is the task type (the seven Phase 6 scenarios), ``outcome`` is ``success`` or the
    failure mode. Material, controller style and lighting come from the catalog (the caller).
    """
    return {
        "scenario": facts.task_type,
        "shape": facts.target_shape,
        "robot": facts.robot_model,
        "outcome": "success" if facts.task_success else facts.failure_mode,
    }


def _strata_pairs(
    facts: EpisodeFacts | None, provided: Mapping[str, str] | None, cfg: ScoringConfig
) -> tuple[tuple[str, str], ...]:
    merged: dict[str, str] = {} if facts is None else default_strata(facts)
    merged.update(provided or {})
    for dim, value in merged.items():
        if dim not in cfg.strata.dimensions:
            raise ValueError(f"unknown stratum dimension {dim!r}; known: {cfg.strata.dimensions}")
        if not isinstance(value, str) or not value.strip():  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"stratum {dim!r} needs a non-empty string value")
    order = {d: i for i, d in enumerate(cfg.strata.dimensions)}
    return tuple(sorted(merged.items(), key=lambda kv: order[kv[0]]))


# =============================================================================== item scoring
class _Skip(Exception):
    """An item or a capability of it is excluded; ``reason`` is a stable code."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


_KIND_CAPABILITIES: Final[dict[str, tuple[str, ...]]] = {
    "point_named": ("point_named",),
    "point_all": ("point_all",),
    "boxes": ("boxes",),
    "count": ("count",),
    "contact": ("contact",),
    "trajectory": ("trajectory",),
    "temporal": ("outcome_binary", "outcome_mode", "completion", "failure_time"),
    "progress": ("progress", "progress_within1"),
    "moment_mp4": ("moment_mp4",),
    "counterfactual": ("counterfactual",),
}


def _split_item_id(item_id: str) -> tuple[str, int]:
    match = _ITEM_ID.match(item_id)
    if match is None:  # ERRecordItem validates the pattern; defensive for a hand-built record
        raise ScoringError(f"malformed item id {item_id!r}")
    repeat = match.group("repeat")
    return match.group("base"), 1 if repeat is None else int(repeat)


def _label_times(item: ERRecordItem) -> dict[str, float]:
    """Answer label (``F07``; ``F07T`` and ``F07W`` of a two-view request answer as ``F07``) ->
    the stored ``t_sec`` of the frame that carried it."""
    out: dict[str, float] = {}
    for ref in item.frames:
        match = _ANSWER_LABEL.match(ref.label)
        if match is not None:
            out.setdefault(match.group(1), float(ref.t_sec))
    return out


class _EpisodeScorer:
    """Scores the items of one record against one reader (see :func:`score_episode`)."""

    def __init__(
        self,
        record: ERRecord,
        reader: GroundTruthReader,
        cfg: ScoringConfig,
        cf_truth: Mapping[tuple[str, str], CounterfactualTruth],
    ) -> None:
        self.record = record
        self.reader = reader
        self.cfg = cfg
        self.cf_truth = cf_truth
        self.gt: GtConfig = reader.config
        self.facts: EpisodeFacts = reader.facts
        self.episode_id = record.episode_id
        self.obs: list[Obs] = []
        self.exclusions: list[Exclusion] = []
        self.confusion: list[tuple[int, int]] = []
        self.notes: list[str] = []
        self._item: ERRecordItem | None = None
        self._base = ""
        self._repeat = 1

    # ---------------------------------------------------------------- bookkeeping
    def _add(
        self,
        capability: str,
        metric: str,
        num: float,
        den: float = 1.0,
        tags: tuple[tuple[str, str], ...] = (),
    ) -> None:
        if not (math.isfinite(num) and math.isfinite(den)):
            raise _Skip("non_finite_value")
        self.obs.append(
            Obs(capability, metric, self.episode_id, self._base, self._repeat, num, den, tags)
        )

    def _rate(
        self,
        capability: str,
        metric: str,
        ok: bool,
        tags: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self._add(capability, metric, 1.0 if ok else 0.0, 1.0, tags)

    def _exclude(self, capability: str, reason: str) -> None:
        self.exclusions.append(
            Exclusion(capability, reason, self.episode_id, self._base, self._repeat)
        )

    def _guard(self, capability: str, fn: Callable[[], None]) -> None:
        """Run ``fn``; a skip or a missing ground-truth quantity becomes an exclusion."""
        try:
            fn()
        except _Skip as exc:
            self._exclude(capability, exc.reason)
        except GtUnavailableError as exc:
            self._exclude(capability, exc.reason)

    def _answer[M: BaseModel](self, model: type[M]) -> M:
        item = self._need_item()
        name = item.schema_name
        if name is None or name != model.__name__ or item.answer is None:
            raise _Skip("schema_mismatch")
        if ER_ANSWER_MODELS.get(name) is not model:
            raise _Skip("schema_mismatch")
        return model.model_validate(item.answer)

    def _need_item(self) -> ERRecordItem:
        if self._item is None:  # pragma: no cover - internal misuse
            raise RuntimeError("no current item")
        return self._item

    def _frame(self) -> tuple[FrameGroundTruth, int]:
        item = self._need_item()
        if not item.frames:
            raise _Skip("no_frames")
        ref = item.frames[0]
        try:
            j = self.reader.frame_index_at_time(float(ref.t_sec))
        except ValueError:
            raise _Skip("frame_time_not_stored") from None
        return self.reader.frame_ground_truth(j), j

    # ---------------------------------------------------------------------- run
    def run(self) -> None:
        for item in self.record.items:
            if item.status != "ok":
                continue
            base, repeat = _split_item_id(item.item_id)
            self._item, self._base, self._repeat = item, base, repeat
            prompt_id = base.split("/", 1)[0]
            kind = self.cfg.items.get(prompt_id)
            if kind is None:
                self._exclude("unknown", "unknown_prompt")
                continue
            handler: Callable[[], None] = getattr(self, f"_score_{kind}")
            capabilities = _KIND_CAPABILITIES[kind]
            if kind == "temporal":
                handler()
                continue
            try:
                handler()
            except _Skip as exc:
                for cap in capabilities:
                    self._exclude(cap, exc.reason)
            except GtUnavailableError as exc:
                for cap in capabilities:
                    self._exclude(cap, exc.reason)
        self._note_coinciding_frames()

    def _note_coinciding_frames(self) -> None:
        """Two spatial items of the base run on the same stored frame (K1 may equal K2, A-1)."""
        stamps: list[float] = []
        for item in self.record.items:
            base, repeat = _split_item_id(item.item_id)
            kind = self.cfg.items.get(base.split("/", 1)[0])
            if item.status == "ok" and item.frames and kind == "point_named" and repeat == 1:
                stamps.append(float(item.frames[0].t_sec))
        if len(set(stamps)) < len(stamps):
            self.notes.append("spatial_frames_coincide")

    # --------------------------------------------------------------------- spatial
    def _score_point_named(self) -> None:
        answer = self._answer(ERPointList)
        fgt, _ = self._frame()
        target = fgt.target
        points = answer.items
        if target is None or not target.visible:
            self._rate("point_named", "refusal_correct", len(points) == 0)
            raise _Skip("target_not_visible")
        if not points:
            self._rate("point_named", "primary", False)
            self._rate("point_named", "empty", True)
            return
        first = points[0]
        self._rate("point_named", "primary", fgt.point_hit(target.name, first.y, first.x))
        self._rate("point_named", "empty", False)
        distance = fgt.point_distance(target.name, first.y, first.x)
        if distance is not None:
            self._add("point_named", "pixel_distance_px", distance)
        self._add("point_named", "extra_points", float(len(points) - 1))

    def _score_point_all(self) -> None:
        answer = self._answer(ERPointList)
        fgt, _ = self._frame()
        points = answer.items
        hit_kinds = set(self.cfg.point_all.hit_kinds)
        recall_kinds = set(fgt.geometry.count_kinds)
        hit_entities = [e for e in fgt.entities if e.visible and e.kind in hit_kinds]
        self._add("point_all", "n_returned", float(len(points)))
        self._rate("point_all", "empty", len(points) == 0)
        if points:
            correct = sum(
                1 for p in points if any(fgt.point_hit(e.name, p.y, p.x) for e in hit_entities)
            )
            self._add("point_all", "primary", float(correct), float(len(points)))
        visible = [e for e in fgt.entities if e.visible and e.kind in recall_kinds]
        if visible:
            found = sum(1 for e in visible if any(fgt.point_hit(e.name, p.y, p.x) for p in points))
            self._add("point_all", "recall", float(found), float(len(visible)))

    def _score_boxes(self) -> None:
        answer = self._answer(ERBoxList)
        fgt, _ = self._frame()
        result = fgt.match_boxes(answer.items)
        self._rate("boxes", "empty", result.n_returned == 0)
        if result.n_returned > 0:
            self._add("boxes", "primary", float(result.matched), float(result.n_returned))
        if result.n_truth > 0:
            self._add("boxes", "recall", float(result.matched), float(result.n_truth))
        if result.matched > 0:
            self._add(
                "boxes", "mean_iou", float(sum(p.iou for p in result.pairs)), float(result.matched)
            )

    def _score_count(self) -> None:
        answer = self._answer(ERCount)
        fgt, _ = self._frame()
        truth = fgt.counts().total
        self._rate("count", "primary", answer.count == truth)
        self._add("count", "abs_error", float(abs(answer.count - truth)))
        self._add("count", "signed_error", float(answer.count - truth))

    def _score_contact(self) -> None:
        answer = self._answer(ERPointList)
        fgt, j = self._frame()
        truth = self.reader.contact_pixel(j)
        if truth is None:
            raise _Skip("no_contact_truth")
        if not truth.in_image:
            raise _Skip("contact_outside_image")
        if not answer.items:
            self._rate("contact", "primary", False)
            self._rate("contact", "empty", True)
            return
        u, v = answer.items[0].to_pixel(fgt.width, fgt.height)
        error = math.hypot(u - truth.u, v - truth.v)
        limit = (
            self.cfg.contact.within_px_at_reference
            * fgt.width
            / self.cfg.contact.reference_width_px
        )
        self._rate("contact", "primary", error <= limit + _TIME_GUARD_SEC)
        self._rate("contact", "empty", False)
        self._add("contact", "error_px_mean", error)
        self._add("contact", "error_px_median", error)

    def _score_trajectory(self) -> None:
        answer = self._answer(ERTrajectory)
        fgt, _ = self._frame()
        checks = fgt.validate_trajectory(answer.steps)
        self._rate("trajectory", "primary", checks.valid)
        self._rate("trajectory", "start_on_object", checks.start_on_object)
        if checks.end_in_region is not None:
            self._rate("trajectory", "end_in_region", checks.end_in_region)
        self._rate("trajectory", "clear_of_obstacles", checks.clear_of_obstacles)

    # -------------------------------------------------------------------- temporal
    def _label_time(self, label: str | None, times: Mapping[str, float]) -> float | None:
        if label is None:
            return None
        found = times.get(label)
        if found is None:
            self.notes.append("unknown_frame_label")
        return found

    def _moment_metrics(
        self, capability: str, truth_sec: float | None, er_sec: float | None
    ) -> None:
        atol = self.gt.temporal.time_atol_sec
        if truth_sec is None:
            self._rate(capability, "null_correct", er_sec is None)
            return
        error = None if er_sec is None else abs(er_sec - truth_sec)
        for tol in self.cfg.temporal.tolerances_sec:
            self._rate(capability, _tol_name(tol), error is not None and error <= tol + atol)
        primary = self.cfg.temporal.primary_tolerance_sec
        self._rate(capability, "primary", error is not None and error <= primary + atol)
        if error is not None:
            self._add(capability, "abs_error_sec", error)

    def _score_temporal(self) -> None:
        item = self._need_item()
        try:
            answer = self._answer(ERTemporalAnswer)
        except _Skip as exc:
            for cap in _KIND_CAPABILITIES["temporal"]:
                self._exclude(cap, exc.reason)
            return
        facts = self.facts
        self._rate(
            "outcome_binary", "primary", binary_outcome_correct(answer.outcome, facts.task_success)
        )
        self._rate("outcome_binary", "unclear_rate", answer.outcome is EROutcome.unclear)
        agrees = outcome_mode_agrees(answer.outcome, facts.failure_mode, self.gt.outcome)
        if agrees is None:
            self._exclude("outcome_mode", "unclear")
        else:
            self._rate("outcome_mode", "primary", agrees)
        if facts.failure_mode in self.cfg.failure_modes:
            self._rate("outcome_mode", f"mode_recall.{facts.failure_mode}", bool(agrees))
        else:
            self.notes.append("unknown_failure_mode")
        times = _label_times(item)
        completion_er = self._label_time(answer.completion_frame, times)
        failure_er = self._label_time(answer.failure_frame, times)

        def completion() -> None:
            result = self.reader.completion()
            if result.status is CompletionStatus.gt_unavailable:
                raise _Skip("gt_unavailable")
            self._moment_metrics("completion", result.time_sec, completion_er)

        def failure() -> None:
            self._moment_metrics(
                "failure_time", self.reader.failure_times().monitor_sec, failure_er
            )

        self._guard("completion", completion)
        self._guard("failure_time", failure)

    def _score_moment_mp4(self) -> None:
        answer = self._answer(ERMoment)
        result = self.reader.completion()
        if result.status is CompletionStatus.gt_unavailable:
            raise _Skip("gt_unavailable")
        er_sec: float | None = None
        if answer.completion_time_seconds is not None:
            stamps = self.reader.frame_timestamps_sec
            index = self.reader.nearest_frame_index(
                float(stamps[0]) + float(answer.completion_time_seconds)
            )
            er_sec = float(stamps[index])
        self._moment_metrics("moment_mp4", result.time_sec, er_sec)

    def _score_progress(self) -> None:
        answer = self._answer(ERProgressAnswer)
        item = self._need_item()
        if not item.frames:
            raise _Skip("no_frames")
        t_cut = float(item.frames[-1].t_sec)
        try:
            truth = self.reader.progress_at(t_cut)
        except ValueError:
            raise _Skip("cut_not_stored") from None
        if truth.ambiguous or truth.bucket is None:
            raise _Skip("ambiguous")
        t_idx = truth.bucket.bucket_index
        e_idx = answer.progress.bucket_index
        distance = abs(t_idx - e_idx)
        self._rate("progress", "primary", distance == 0)
        self._add("progress", "bucket_distance", float(distance))
        self._rate("progress_within1", "primary", distance <= self.cfg.progress.within_buckets)
        self.confusion.append((t_idx, e_idx))

    def _score_counterfactual(self) -> None:
        answer = self._answer(ERCounterfactualAnswer)
        truth = self.cf_truth.get((self.episode_id, self._base))
        if truth is None:
            raise _Skip("no_counterfactual_truth")
        tags = (("axis", truth.axis),)
        self._rate("counterfactual", "primary", answer.choice == truth.failing_choice, tags)
        if truth.prior_choice is not None:
            self._rate(
                "counterfactual", "prior_accuracy", truth.prior_choice == truth.failing_choice, tags
            )


def score_episode(
    record: ERRecord,
    reader: GroundTruthReader,
    cfg: ScoringConfig | None = None,
    *,
    strata: Mapping[str, str] | None = None,
    cf_truth: Mapping[tuple[str, str], CounterfactualTruth] | None = None,
) -> EpisodeScore:
    """Score every ``ok`` item of ``record`` against ``reader`` (one open episode).

    ``strata`` adds to / overrides :func:`default_strata` (catalog values: material, controller
    style, lighting, ...). ``cf_truth`` maps ``(episode_id, item_id without repeat)`` to the truth
    of a counterfactual pair. Never raises for a bad ER answer: an unscorable item becomes an
    :class:`Exclusion` with a reason code.
    """
    config = load_scoring_config() if cfg is None else cfg
    if reader.episode_id != record.episode_id:
        raise ScoringError(
            f"reader of episode {reader.episode_id} given for the record of {record.episode_id}"
        )
    scorer = _EpisodeScorer(record, reader, config, cf_truth or {})
    scorer.run()
    prompts: Counter[tuple[str, str]] = Counter()
    for item in record.items:
        prompts[(_split_item_id(item.item_id)[0].split("/", 1)[0], item.status)] += 1
    names = sorted({p for p, _ in prompts})
    return EpisodeScore(
        episode_id=record.episode_id,
        strata=_strata_pairs(reader.facts, strata, config),
        task_type=reader.facts.task_type,
        task_success=reader.facts.task_success,
        failure_mode=reader.facts.failure_mode,
        completion_status=reader.completion().status.value,
        observations=tuple(scorer.obs),
        exclusions=tuple(scorer.exclusions),
        confusion=tuple(scorer.confusion),
        items_by_prompt=tuple((p, prompts[(p, "ok")], prompts[(p, "failed")]) for p in names),
        notes=tuple(sorted(scorer.notes)),
        goal_true_at_end=bool(reader.goal_series()[-1]),
    )


def _excluded_episode(
    record: ERRecord, reason: str, provided: Mapping[str, str] | None, cfg: ScoringConfig
) -> EpisodeScore:
    prompts: Counter[tuple[str, str]] = Counter()
    for item in record.items:
        prompts[(_split_item_id(item.item_id)[0].split("/", 1)[0], item.status)] += 1
    names = sorted({p for p, _ in prompts})
    return EpisodeScore(
        episode_id=record.episode_id,
        strata=_strata_pairs(None, provided, cfg),
        task_type=None,
        task_success=None,
        failure_mode=None,
        completion_status=None,
        items_by_prompt=tuple((p, prompts[(p, "ok")], prompts[(p, "failed")]) for p in names),
        episode_excluded=reason,
    )


def score_records(
    records: Iterable[ERRecord],
    truth_factory: TruthFactory,
    *,
    cfg: ScoringConfig | None = None,
    strata: Mapping[str, Mapping[str, str]] | None = None,
    cf_truth: Mapping[tuple[str, str], CounterfactualTruth] | None = None,
    sample_ids: Iterable[str] | None = None,
) -> ScoreSet:
    """Score the records of ONE partition (episodes in ascending id order).

    ``strata`` should hold the catalog strata (material, controller style, lighting) of EVERY
    record's episode, counterfactual hosts outside the sample included; ``sample_ids`` names the
    benchmark sample so that the report can separate it from the scored count.

    Raises :class:`MixedPartitionError` for records of two partitions or two records of one
    episode, and :class:`ScoringError` for no records. An episode whose ground truth is undefined
    (:class:`GtUnavailableError` on open, e.g. no rendered camera) is excluded with its reason and
    counted; a :class:`~robosearch.pipeline._er.errors.ConfigMismatchError` (the simulator used
    other goal files) is NOT absorbed: scoring against the wrong goal must not produce a report.
    """
    config = load_scoring_config() if cfg is None else cfg
    ordered = sorted(records, key=lambda r: r.episode_id)
    if not ordered:
        raise ScoringError("no ER records to score")
    first = ordered[0].partition
    for record in ordered:
        if record.partition != first:
            raise MixedPartitionError(
                f"records of mixed partitions ({first.partition_id} and "
                f"{record.partition.partition_id}); partitions never mix (invariant 15)"
            )
    ids = [r.episode_id for r in ordered]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise MixedPartitionError(f"two records of one episode: {duplicates}")
    manifest = partition_manifest(ordered)
    provided = strata or {}
    scores: list[EpisodeScore] = []
    for record in ordered:
        try:
            opened = truth_factory(record.episode_id)
        except GtUnavailableError as exc:
            scores.append(
                _excluded_episode(record, exc.reason, provided.get(record.episode_id), config)
            )
            continue
        with opened as reader:
            scores.append(
                score_episode(
                    record,
                    reader,
                    config,
                    strata=provided.get(record.episode_id),
                    cf_truth=cf_truth,
                )
            )
    return ScoreSet(
        partition=first,
        episodes=tuple(scores),
        manifest=manifest,
        sample_episode_ids=None if sample_ids is None else tuple(sorted(set(sample_ids))),
    )


# ================================================================================ statistics
def _round(value: float | None, digits: int) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        raise ScoringError("a statistic is not finite")
    return round(float(value), digits) + 0.0


def _bootstrap_rng(cfg: ScoringConfig, label: str) -> np.random.Generator:
    h = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "big")
    return np.random.default_rng(
        np.random.SeedSequence(cfg.bootstrap.seed, spawn_key=(cfg.bootstrap.tag, h))
    )


def _bootstrap_interval(
    num: F64, den: F64, rng: np.random.Generator, cfg: ScoringConfig
) -> tuple[float, float] | None:
    """Percentile interval of ``sum(num) / sum(den)`` over episode resamples (``None``: < 2 units
    or no resample with a positive denominator)."""
    units = int(num.shape[0])
    if units < 2:
        return None
    idx = rng.integers(0, units, size=(cfg.bootstrap.resamples, units))
    n_s = num[idx].sum(axis=1)
    d_s = den[idx].sum(axis=1)
    ok = d_s > 0.0
    if not bool(ok.any()):
        return None
    stats = n_s[ok] / d_s[ok]
    lo, hi = np.percentile(stats, [cfg.bootstrap.lower_percentile, cfg.bootstrap.upper_percentile])
    return float(lo), float(hi)


def _unit_key(o: Obs, unit: str) -> str:
    return o.episode_id if unit == "episode" else f"{o.episode_id}/{o.item_id}"


@dataclass(frozen=True, slots=True)
class MeasuredCell:
    """``successes`` (``k_eff``) of ``n`` units of one cell (the trust policy's inputs)."""

    n: int
    successes: int


@dataclass(frozen=True, slots=True)
class MeasuredCapability:
    """The primary rate of one capability: overall and per stratum (trust dimensions only)."""

    capability: str
    metric: str
    overall: MeasuredCell
    strata: tuple[tuple[str, str, MeasuredCell], ...] = ()


@dataclass(frozen=True)
class Summary:
    """The aggregation of a :class:`ScoreSet`: a JSON-ready dict and the measured trust inputs."""

    capabilities: Json
    data_quality: Json
    inputs: Json
    measured: dict[str, MeasuredCapability]
    flagged_tasks: tuple[str, ...] = ()


def _rate_cell(
    obs: Sequence[Obs], unit: str, min_units: int, digits: int, forced: str | None
) -> tuple[Json, MeasuredCell]:
    rows = [o for o in obs if o.den > 0.0]
    k = round(sum(o.num for o in rows))
    n_trials = round(sum(o.den for o in rows))
    units = len({_unit_key(o, unit) for o in rows})
    if n_trials == 0 or units == 0:
        cell: Json = {
            "n_units": 0,
            "n_trials": 0,
            "successes": 0,
            "k_eff": 0,
            "rate": None,
            "lower": None,
            "upper": None,
            "insufficient": True,
            "insufficient_reason": forced or "no_data",
        }
        return cell, MeasuredCell(0, 0)
    rate = k / n_trials
    # ADR D-4 ``k_eff = round(p * E)``: Python's round (half to even), on the exact quotient
    # ``k * E / N``; 21 of 40 trials over 20 units is 10.5 -> 10 (half-up would give 11).
    k_eff = min(units, max(0, round(k * units / n_trials)))
    lower = wilson_lower(k_eff, units)
    upper = 1.0 - wilson_lower(units - k_eff, units)
    reason = forced or ("n_below_min" if units < min_units else None)
    cell = {
        "n_units": units,
        "n_trials": n_trials,
        "successes": k,
        "k_eff": k_eff,
        "rate": _round(rate, digits),
        "lower": _round(lower, digits),
        "upper": _round(upper, digits),
        "insufficient": reason is not None,
    }
    if reason is not None:
        cell["insufficient_reason"] = reason
    return cell, MeasuredCell(units, k_eff)


def _mean_cell(
    obs: Sequence[Obs],
    unit: str,
    min_units: int,
    digits: int,
    forced: str | None,
    rng: np.random.Generator,
    cfg: ScoringConfig,
) -> Json:
    rows = [o for o in obs if o.den > 0.0]
    total_den = sum(o.den for o in rows)
    keys = sorted({_unit_key(o, unit) for o in rows})
    if not rows or total_den <= 0.0:
        return {
            "n_units": 0,
            "n_obs": 0,
            "mean": None,
            "lower": None,
            "upper": None,
            "insufficient": True,
            "insufficient_reason": forced or "no_data",
        }
    index = {k: i for i, k in enumerate(keys)}
    num = np.zeros(len(keys), dtype=np.float64)
    den = np.zeros(len(keys), dtype=np.float64)
    for o in rows:
        i = index[_unit_key(o, unit)]
        num[i] += o.num
        den[i] += o.den
    mean = float(num.sum() / den.sum())
    interval = _bootstrap_interval(num, den, rng, cfg)
    reason = forced or ("n_below_min" if len(keys) < min_units else None)
    cell: Json = {
        "n_units": len(keys),
        "n_obs": round(total_den),
        "mean": _round(mean, digits),
        "lower": None if interval is None else _round(interval[0], digits),
        "upper": None if interval is None else _round(interval[1], digits),
        "insufficient": reason is not None,
    }
    if reason is not None:
        cell["insufficient_reason"] = reason
    return cell


def _median_cell(
    obs: Sequence[Obs], unit: str, min_units: int, digits: int, forced: str | None
) -> Json:
    rows = [o for o in obs if o.den > 0.0]
    if not rows:
        return {
            "n_units": 0,
            "n_obs": 0,
            "median": None,
            "insufficient": True,
            "insufficient_reason": forced or "no_data",
        }
    units = len({_unit_key(o, unit) for o in rows})
    values = np.array([o.num / o.den for o in rows], dtype=np.float64)
    reason = forced or ("n_below_min" if units < min_units else None)
    cell: Json = {
        "n_units": units,
        "n_obs": len(rows),
        "median": _round(float(np.median(values)), digits),
        "insufficient": reason is not None,
    }
    if reason is not None:
        cell["insufficient_reason"] = reason
    return cell


# =============================================================================== aggregation
def summarise(
    score_set: ScoreSet, cfg: ScoringConfig | None = None, gt_cfg: GtConfig | None = None
) -> Summary:
    """Aggregate a :class:`ScoreSet` into the cells of ADR-0023 D-4 / D-7 (module docs).

    Only the base run (``repeat == 1``) enters the capability cells; items with repeats feed the
    separate ``repeatability`` block. A capability or stratum without data is present with
    ``n_units == 0`` and ``insufficient``; nothing is dropped.
    """
    config = load_scoring_config() if cfg is None else cfg
    if gt_cfg is None:
        from robosearch.pipeline._er.config import load_gt_config

        gt_cfg = load_gt_config()
    digits = config.rounding_digits
    specs = metric_specs(config)
    episodes = score_set.episodes
    strata_of = {e.episode_id: dict(e.strata) for e in episodes}
    dim_order = {d: i for i, d in enumerate(config.strata.dimensions)}

    def order(pair: tuple[str, str]) -> tuple[int, str]:
        return (dim_order.get(pair[0], len(dim_order)), pair[1])

    base_obs = [o for e in episodes for o in e.observations if o.repeat == 1]
    by_metric: dict[tuple[str, str], list[Obs]] = {}
    for o in base_obs:
        by_metric.setdefault((o.capability, o.metric), []).append(o)
    base_excl = [x for e in episodes for x in e.exclusions if x.repeat == 1]

    present = sorted({p for e in episodes for p in e.strata}, key=order)
    tag_pairs: dict[str, list[tuple[str, str]]] = {}
    for o in base_obs:
        for t in o.tags:
            tag_pairs.setdefault(o.capability, [])
            if t not in tag_pairs[o.capability]:
                tag_pairs[o.capability].append(t)

    # data quality: successful episodes without a completion time, per task (D-3)
    quality = _data_quality(episodes, gt_cfg)
    flagged_tasks = {t for t, q in quality["gt_unavailable"].items() if q["flagged"]}
    quality["outcome_binary_diagnostic"] = _outcome_diagnostic(
        episodes, by_metric.get(("outcome_binary", "primary"), []), config
    )

    def in_stratum(o: Obs, sel: tuple[str, str]) -> bool:
        return strata_of.get(o.episode_id, {}).get(sel[0]) == sel[1] or sel in o.tags

    push_tasks = {t for t, c in gt_cfg.tasks.items() if c.progress == "push"}
    capabilities: Json = {}
    measured: dict[str, MeasuredCapability] = {}
    for cap in (*BENCH_CAPABILITIES, *REPORT_ONLY_CAPABILITIES):
        unit = config.units.get(cap, "episode")
        cap_specs = specs[cap]
        metrics_out: Json = {}
        primary_cell: MeasuredCell | None = None
        primary_strata: list[tuple[str, str, MeasuredCell]] = []
        selectors = sorted({*present, *tag_pairs.get(cap, [])}, key=order)

        for metric, spec in cap_specs.items():
            rows = by_metric.get((cap, metric), [])
            overall, meas_overall = _make_cell(
                spec.kind, rows, None, cap, metric, unit, flagged_tasks, config
            )
            entry: Json = {
                "kind": spec.kind,
                "description": spec.description,
                "overall": overall,
            }
            cuts = metric == "primary" and cap in _CUT_CAPABILITIES
            cap_excl = [x for x in base_excl if x.capability == cap]
            if cuts:
                overall.update(_cut_counts(rows, cap_excl, None, strata_of, digits))
            if spec.by_stratum:
                strata_cells: list[Json] = []
                for sel in selectors:
                    subset = [o for o in rows if in_stratum(o, sel)]
                    cell, meas = _make_cell(
                        spec.kind, subset, sel, cap, metric, unit, flagged_tasks, config
                    )
                    if cuts:
                        cell.update(_cut_counts(rows, cap_excl, sel, strata_of, digits))
                        if sel[0] == "scenario" and sel[1] in push_tasks:
                            cell["bucket_semantics"] = "pushed_fraction"
                    strata_cells.append({"dimension": sel[0], "value": sel[1], **cell})
                    if metric == "primary" and meas is not None and sel[0] in TRUST_DIMENSIONS:
                        primary_strata.append((sel[0], sel[1], meas))
                entry["strata"] = strata_cells
            if metric == "primary":
                primary_cell = meas_overall
            metrics_out[metric] = entry

        excluded = Counter(x.reason for x in base_excl if x.capability == cap)
        cap_entry: Json = {
            "trust_capability": cap in TRUST_CAPABILITIES,
            "metrics": metrics_out,
            "excluded": dict(sorted(excluded.items())),
        }
        by_stratum = Counter(
            (dim, val, x.reason)
            for x in base_excl
            if x.capability == cap
            for dim, val in sorted(strata_of.get(x.episode_id, {}).items(), key=order)
        )
        cap_entry["excluded_by_stratum"] = [
            {"dimension": d, "value": v, "reason": r, "count": c}
            for (d, v, r), c in sorted(
                by_stratum.items(), key=lambda kv: (order((kv[0][0], kv[0][1])), kv[0][2])
            )
        ]
        if cap in _CUT_CAPABILITIES:
            cap_entry["ambiguous"] = _cut_counts(
                by_metric.get((cap, "primary"), []),
                [x for x in base_excl if x.capability == cap],
                None,
                strata_of,
                digits,
            )
        if cap == "progress":
            cap_entry["confusion"] = _confusion(episodes)
        if cap == "counterfactual":
            cap_entry["base_rate"] = config.counterfactual.base_rate
            overall_primary = metrics_out["primary"]["overall"]
            lower = overall_primary["lower"]
            cap_entry["above_base_rate"] = bool(
                lower is not None and lower > config.counterfactual.base_rate
            )
        rep = _repeatability(episodes, cap, digits)
        if rep is not None:
            cap_entry["repeatability"] = rep
        capabilities[cap] = cap_entry
        if cap in BENCH_CAPABILITIES and primary_cell is not None:
            measured[cap] = MeasuredCapability(
                capability=cap,
                metric=trust_metric_id(cap, config),
                overall=primary_cell,
                strata=tuple(s for s in primary_strata if s[2].n > 0),
            )

    items: Counter[tuple[str, str]] = Counter()
    for e in episodes:
        for prompt, ok, failed in e.items_by_prompt:
            items[(prompt, "ok")] += ok
            items[(prompt, "failed")] += failed
    prompts = sorted({p for p, _ in items})
    scored_ids = [e.episode_id for e in episodes if e.episode_excluded is None]
    sample_ids = score_set.sample_episode_ids
    sample_set = frozenset(sample_ids or ())
    missing_dims = {
        e.episode_id: [d for d in config.strata.dimensions if d not in dict(e.strata)]
        for e in episodes
        if e.episode_excluded is None
    }
    inputs: Json = {
        "episodes": len(episodes),
        # sample + counterfactual hosts outside it (the episodes whose items were scored)
        "episodes_scored": len(scored_ids),
        # the benchmark sample (D-4: 200) and the scored episodes outside it; null = not stated
        "sample_size": None if sample_ids is None else len(sample_ids),
        "episodes_scored_in_sample": (
            None if sample_ids is None else sum(1 for i in scored_ids if i in sample_set)
        ),
        "episodes_scored_outside_sample": (
            None if sample_ids is None else sum(1 for i in scored_ids if i not in sample_set)
        ),
        # scored episodes that lack a stratum dimension (their cells would be silently partial)
        "episodes_missing_strata": [
            {"episode_id": i, "missing": m} for i, m in sorted(missing_dims.items()) if m
        ],
        "episodes_excluded": [
            {"episode_id": e.episode_id, "reason": e.episode_excluded}
            for e in episodes
            if e.episode_excluded is not None
        ],
        "items": score_set.manifest.n_items,
        "items_ok": score_set.manifest.n_ok,
        "items_failed": score_set.manifest.n_failed,
        "failed_by_class": dict(score_set.manifest.failed_by_class),
        "by_prompt": {p: {"ok": items[(p, "ok")], "failed": items[(p, "failed")]} for p in prompts},
        "served_model_versions": list(score_set.manifest.served_model_versions),
        "records_digest": score_set.manifest.digest,
        "unscored": dict(
            sorted(Counter(x.reason for x in base_excl if x.capability == "unknown").items())
        ),
    }
    return Summary(
        capabilities=capabilities,
        data_quality=quality,
        inputs=inputs,
        measured=measured,
        flagged_tasks=tuple(sorted(flagged_tasks)),
    )


def _make_cell(
    kind: MetricKind,
    subset: Sequence[Obs],
    selector: tuple[str, str] | None,
    capability: str,
    metric: str,
    unit: str,
    flagged_tasks: set[str],
    cfg: ScoringConfig,
) -> tuple[Json, MeasuredCell | None]:
    """One cell (overall when ``selector is None``) of a metric; rates also give the measured
    ``(n, k_eff)`` for the trust policy."""
    digits, min_units = cfg.rounding_digits, cfg.strata.min_units
    forced = (
        "gt_unavailable_share"
        if selector is not None
        and selector[0] == "scenario"
        and selector[1] in flagged_tasks
        and capability in cfg.gt_unavailable_flags
        else None
    )
    if kind == "rate":
        cell, measured = _rate_cell(subset, unit, min_units, digits, forced)
        return cell, measured
    if kind == "mean":
        dim, value = selector if selector is not None else ("", "")
        rng = _bootstrap_rng(cfg, f"{capability}|{metric}|{dim}|{value}")
        return _mean_cell(subset, unit, min_units, digits, forced, rng, cfg), None
    return _median_cell(subset, unit, min_units, digits, forced), None


def _data_quality(episodes: Sequence[EpisodeScore], gt_cfg: GtConfig) -> Json:
    by_task: dict[str, list[EpisodeScore]] = {}
    for e in episodes:
        if e.task_type is not None and e.task_success:
            by_task.setdefault(e.task_type, []).append(e)
    limit = float(gt_cfg.temporal.max_unavailable_share)
    gt_unavailable: Json = {}
    for task in sorted(by_task):
        eps = by_task[task]
        missing = sum(
            1 for e in eps if e.completion_status == CompletionStatus.gt_unavailable.value
        )
        share = missing / len(eps)
        gt_unavailable[task] = {
            "successful_episodes": len(eps),
            "gt_unavailable": missing,
            "share": round(share, 6),
            "flagged": share > limit,
        }
    notes = Counter(n for e in episodes for n in e.notes)
    return {
        "gt_unavailable": gt_unavailable,
        "max_unavailable_share": limit,
        "notes": dict(sorted(notes.items())),
    }


_CUT_CAPABILITIES: Final[tuple[str, ...]] = ("progress", "progress_within1")


def _cut_counts(
    rows: Sequence[Obs],
    excluded: Sequence[Exclusion],
    selector: tuple[str, str] | None,
    strata_of: Mapping[str, Mapping[str, str]],
    digits: int,
) -> Json:
    """Cuts of a stratum (ADR-0023 A-2): scorable, ambiguous, all, and the ambiguous share.

    ``n_cuts`` counts every progress item of the stratum (scored or excluded for any reason);
    ``n_ambiguous`` those whose ground truth is ambiguous (``RECOVERY`` window, toppled push).
    """

    def inside(episode_id: str) -> bool:
        return selector is None or strata_of.get(episode_id, {}).get(selector[0]) == selector[1]

    scorable = {(o.episode_id, o.item_id) for o in rows if o.den > 0.0 and inside(o.episode_id)}
    ambiguous = sum(1 for x in excluded if x.reason == "ambiguous" and inside(x.episode_id))
    other = sum(1 for x in excluded if x.reason != "ambiguous" and inside(x.episode_id))
    n_cuts = len(scorable) + ambiguous + other
    return {
        "n_cuts": n_cuts,
        "n_scorable": len(scorable),
        "n_ambiguous": ambiguous,
        "ambiguous_share": None if n_cuts == 0 else _round(ambiguous / n_cuts, digits),
    }


def _outcome_diagnostic(
    episodes: Sequence[EpisodeScore], rows: Sequence[Obs], cfg: ScoringConfig
) -> Json:
    """Binary outcome accuracy with and without the failed episodes whose goal predicate holds at
    the last sample (ADR-0023 A-8; a diagnostic, not a trust stratum).

    The count and both accuracy cells refer to the same units: the episodes that carry an
    ``outcome_binary`` observation (the sample). Counterfactual hosts outside the sample are
    scored for other capabilities but have no such observation, so they never enter the count.
    """
    scored = {o.episode_id for o in rows}
    odd = {
        e.episode_id
        for e in episodes
        if e.episode_id in scored and e.task_success is False and e.goal_true_at_end is True
    }
    digits, min_units = cfg.rounding_digits, cfg.strata.min_units
    every, _ = _rate_cell(rows, "episode", min_units, digits, None)
    kept, _ = _rate_cell(
        [o for o in rows if o.episode_id not in odd], "episode", min_units, digits, None
    )
    return {
        "failed_episodes_goal_true_at_end": len(odd),
        "accuracy_all": every,
        "accuracy_without": kept,
    }


def _confusion(episodes: Sequence[EpisodeScore]) -> Json:
    buckets = [b.value for b in ERProgress]
    matrix = [[0] * len(buckets) for _ in buckets]
    for e in episodes:
        for t, r in e.confusion:
            matrix[t][r] += 1
    return {"buckets": buckets, "rows": "truth", "columns": "er", "matrix": matrix}


def _repeatability(episodes: Sequence[EpisodeScore], capability: str, digits: int) -> Json | None:
    """Agreement of the primary outcome across runs of one item (``#r<k>``), if any item repeats."""
    groups: dict[tuple[str, str], dict[int, tuple[float, float]]] = {}
    for e in episodes:
        for o in e.observations:
            if o.capability == capability and o.metric == "primary":
                groups.setdefault((o.episode_id, o.item_id), {})[o.repeat] = (o.num, o.den)
    repeated = {k: v for k, v in groups.items() if len(v) >= 2}
    if not repeated:
        return None
    agreeing = sum(1 for v in repeated.values() if len({x for x in v.values()}) == 1)
    n = len(repeated)
    return {
        "groups": n,
        "agreeing": agreeing,
        "share": _round(agreeing / n, digits),
        "lower": _round(wilson_lower(agreeing, n), digits),
        "upper": _round(1.0 - wilson_lower(n - agreeing, n), digits),
    }


# ==================================================================================== trust
@dataclass(frozen=True, slots=True)
class TrustDecision:
    """The tier of one capability cell; ``tier is None`` means not measured (``none``)."""

    capability: str
    dimension: str | None
    value: str | None
    n: int
    successes: int
    wilson_lower: float
    tier: TrustUse | None
    reason: str


@dataclass(frozen=True, slots=True)
class CapabilityTrust:
    """Default (stratum-agnostic) and per-stratum decisions of one capability."""

    capability: str
    metric: str
    default: TrustDecision
    strata: tuple[TrustDecision, ...]


def _stratum_objects(
    measured: MeasuredCapability, thresholds: TrustThresholds
) -> list[TrustStratum]:
    out: list[TrustStratum] = []
    for dim, value, cell in measured.strata:
        if cell.n <= 0 or dim not in TRUST_DIMENSIONS:
            continue
        lower = wilson_lower(cell.successes, cell.n)
        tier = trust_tier(lower, cell.n, thresholds)
        out.append(
            TrustStratum(
                dimension=cast("Any", dim),
                value=value,
                n=cell.n,
                successes=cell.successes,
                wilson_lower=round(lower, 6),
                allowed_uses=tier.allowed_uses(),
            )
        )
    return out


def evaluate_trust(
    measured: Mapping[str, MeasuredCapability], thresholds: TrustThresholds | None = None
) -> dict[str, CapabilityTrust]:
    """Tier per capability (stratum-agnostic default) and per stratum (ADR-0023 D-9; pure).

    Stratum rule: the tier of the Wilson lower bound, ``audit_only`` below ``min_n`` units.
    Default rule: the tier of the overall lower bound, capped by the worst stratum of the scenario,
    shape and robot dimensions with ``n >= min_n`` whose POINT estimate is read like a lower bound
    (:func:`robosearch.schemas.er.default_trust_tier`). A capability without units is ``none``
    (``tier None``): not measured, which every consumer treats as ``audit_only``.
    """
    thr = thresholds or TrustThresholds()
    out: dict[str, CapabilityTrust] = {}
    for name in sorted(measured, key=_capability_order):
        m = measured[name]
        if m.overall.n <= 0:
            none = TrustDecision(name, None, None, 0, 0, 0.0, None, "not_measured")
            out[name] = CapabilityTrust(name, m.metric, none, ())
            continue
        strata = _stratum_objects(m, thr)
        decisions = tuple(
            TrustDecision(
                name,
                s.dimension,
                s.value,
                s.n,
                s.successes,
                s.wilson_lower,
                trust_tier(wilson_lower(s.successes, s.n), s.n, thr),
                "insufficient_n" if s.n < thr.min_n else "lower_bound",
            )
            for s in strata
        )
        n, k = m.overall.n, m.overall.successes
        lower = wilson_lower(k, n)
        overall_tier = trust_tier(lower, n, thr)
        tier = default_trust_tier(n, k, strata, thr)
        if n < thr.min_n:
            reason = "insufficient_n"
        elif tier is overall_tier:
            reason = "overall_lower_bound"
        else:
            capping = [
                s
                for s in strata
                if s.dimension in TRUST_DEFAULT_CAP_DIMENSIONS and s.n >= thr.min_n
            ]
            worst = min(capping, key=lambda s: (s.successes / s.n, s.dimension, s.value))
            reason = f"capped_by:{worst.dimension}={worst.value}"
        out[name] = CapabilityTrust(
            name,
            m.metric,
            TrustDecision(name, None, None, n, k, round(lower, 6), tier, reason),
            decisions,
        )
    return out


def _capability_order(name: str) -> int:
    return BENCH_CAPABILITIES.index(name) if name in BENCH_CAPABILITIES else len(BENCH_CAPABILITIES)


def build_trust_policy(
    measured: Mapping[str, MeasuredCapability],
    *,
    partitions: Sequence[str],
    model: str,
    thresholds: TrustThresholds | None = None,
    version: int = 1,
) -> TrustPolicy:
    """A validated :class:`TrustPolicy` from measured counts (a proposal for the architect).

    Every cell holds ``n``, ``successes``, the Wilson lower bound and the allowed uses that
    :func:`evaluate_trust` derived; the schema re-derives and checks all of them on construction.
    Capabilities without units are omitted (a missing capability is ``audit_only``).
    """
    thr = thresholds or TrustThresholds()
    decisions = evaluate_trust(measured, thr)
    capabilities: dict[str, TrustCapability] = {}
    for name, cap in decisions.items():
        default = cap.default
        default_tier = default.tier
        if default_tier is None:
            continue
        strata = tuple(
            TrustStratum(
                dimension=cast("Any", d.dimension),
                value=cast("str", d.value),
                n=d.n,
                successes=d.successes,
                wilson_lower=d.wilson_lower,
                allowed_uses=(d.tier or TrustUse.audit_only).allowed_uses(),
            )
            for d in cap.strata
        )
        capabilities[name] = TrustCapability(
            metric=cap.metric,
            default=TrustCell(
                n=default.n,
                successes=default.successes,
                wilson_lower=default.wilson_lower,
                allowed_uses=default_tier.allowed_uses(),
            ),
            strata=strata,
        )
    return TrustPolicy(
        version=version,
        model=model,
        partitions=tuple(partitions),
        thresholds=thr,
        capabilities=capabilities,
    )


@dataclass(frozen=True, slots=True)
class PolicyConflict:
    """A use that a policy grants and the measurement does not support."""

    capability: str
    dimension: str | None
    value: str | None
    granted: TrustUse
    supported: TrustUse | None
    reason: str


def _best(uses: Sequence[TrustUse]) -> TrustUse:
    return max(uses, key=lambda u: u.rank)


def policy_conflicts(
    measured: Mapping[str, MeasuredCapability],
    policy: TrustPolicy,
    *,
    partition_id: str | None = None,
) -> tuple[PolicyConflict, ...]:
    """Every grant of ``policy`` that exceeds what ``measured`` supports (pure).

    Compared with the thresholds of the policy itself. A stratum or capability that the
    measurement does not contain supports nothing; a ``version == 0`` policy grants nothing; a
    ``partition_id`` that the policy does not list is a conflict of its own.
    """
    conflicts: list[PolicyConflict] = []
    if policy.version == 0:
        return ()
    if partition_id is not None and partition_id not in policy.partitions:
        conflicts.append(
            PolicyConflict("*", None, None, TrustUse.audit_only, None, "partition_not_in_policy")
        )
    decisions = evaluate_trust(measured, policy.thresholds)
    for name in sorted(policy.capabilities, key=_capability_order):
        cap = policy.capabilities[name]
        have = decisions.get(name)
        granted = _best(cap.default.allowed_uses)
        supported = None if have is None else have.default.tier
        if granted.rank > (supported.rank if supported is not None else 0):
            conflicts.append(
                PolicyConflict(
                    name,
                    None,
                    None,
                    granted,
                    supported,
                    "not_measured" if supported is None else "default_not_supported",
                )
            )
        by_key = {} if have is None else {(d.dimension, d.value): d for d in have.strata}
        for s in cap.strata:
            granted_s = _best(s.allowed_uses)
            found = by_key.get((s.dimension, s.value))
            supported_s = None if found is None else found.tier
            if granted_s.rank > (supported_s.rank if supported_s is not None else 0):
                conflicts.append(
                    PolicyConflict(
                        name,
                        s.dimension,
                        s.value,
                        granted_s,
                        supported_s,
                        "stratum_not_measured" if found is None else "stratum_not_supported",
                    )
                )
    return tuple(conflicts)
