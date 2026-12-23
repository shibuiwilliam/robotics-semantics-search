"""ER-Sim-Bench runner: sample, requests, dry run, pilot, full run, batch, resume (ADR-0023).

L3 (``pipeline``), task ``er_bench`` (or ``er_baseline`` for the local Qwen2-VL-2B baseline). ER
is calibrated against the physics ground truth of the lake: this module asks ER the labelled
requests of D-1 for 200 rendered ``bench-diverse`` episodes and stores every answer as a lake record
(:mod:`robosearch.storage.er_store`); the scorer (``pipeline/_er/scoring.py``) and the report
generator read those records offline. Nothing here scores, and nothing here renders: frames are
decoded from the stored MP4 through the injected :class:`BenchEpisodeSource`, the t = 0 frames of
counterfactual members come from the injected :class:`T0FrameSource` (a keyframe render is a
separate step in a spawned worker under the heavy lock, invariant 10).

Parts (configuration: ``configs/pipeline/er/{bench,prompts,gt}.yaml``; no numeric constants):

1. **Sampler** (:func:`draw_sample`, D-4): 200 of the 600 rendered episodes, quota per scenario
   (29 for the first scenarios in name order, 28 for the rest), a greedy rare-value-first rule
   within a scenario with seeded tie breaks, the pilot (8 episodes) and the seeded ablation
   permutation. Every draw comes from an explicit ``np.random.Generator`` built from
   ``SeedSequence(7001, spawn_key=(TAG,))`` (invariant 9): TAG 1 sample, 2 ablation permutation, 3
   counterfactual pairs.
2. **Requests** (``pipeline/_er/requests.py``): the labelled requests of D-1 for one episode.
3. **Dry run** (:func:`dry_run`): requests, estimated tokens (``configs/pipeline/er/tokens.yaml``)
   and USD from an injected price lookup; with no price entry for an ``api`` model it says so and
   :attr:`DryRunSummary.exit_code` is :data:`EXIT_NO_PRICE`. It never calls the reasoner.
4. **Runner** (:class:`BenchRunner`): pilot, full run and the ablations; every answer is written to
   the lake record of its (episode, partition) as soon as it exists (atomic; the temporal item
   first), so a killed run resumes at the first item without a record and a finished item is never
   asked twice. A run-stopping error (authentication, budget, policy, unknown failure) propagates; a
   failed item is recorded with its class. The run directory holds the sample, the plan, the
   counterfactual truth and an event log (no timestamps, no absolute paths, no secrets).
5. **Batch** (:func:`collect_batch_items`, :func:`submit_batch`): the item list of a spec handed to
   a ``gemini_batch.BatchRunner``-like object; after the import the same spec is run interactively
   and every request is a response-cache hit (the response cache only makes re-runs free; the lake
   record is written by the interactive pass, invariant 15).

Layering: ``pipeline`` imports ``sim``, ``storage`` and ``providers`` downward only; model access is
the injected :class:`~robosearch.providers.base.EmbodiedReasoner` (the API guard stays in the
provider); never ``search`` or ``api``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol, Self, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

from robosearch.pipeline._er.config import GtConfig, load_gt_config
from robosearch.pipeline._er.errors import GroundTruthError
from robosearch.pipeline._er.ground_truth import GroundTruthReader
from robosearch.pipeline._er.requests import (
    BenchEpisode,
    BenchRequest,
    CounterfactualPair,
    EpisodeRequestBuilder,
    Family,
    FamilyRow,
    KeyframeConfig,
    PromptSet,
    RequestError,
    RequestOptions,
    T0Frame,
    build_counterfactual_request,
    choose_counterfactual_pairs,
    families_from_rows,
)
from robosearch.pipeline.vlm_captioner import KeyframeMedia, KeyframeStream, LakeKeyframeMedia
from robosearch.providers.base import EmbodiedReasoner, ERRequest, ProviderInfo
from robosearch.providers.gemini_robotics import (
    ERCallResult,
    build_request,
    error_class_of,
    load_token_config,
    run_must_stop,
)
from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.er import (
    ER_ANSWER_MODELS,
    ERErrorClass,
    ERPartition,
    ERRecord,
    ERRecordItem,
    ERUsage,
    ThinkingLevel,
    canonical_json_bytes,
    er_options,
    er_schemas_sha256,
)
from robosearch.schemas.events import PhysicsEventType
from robosearch.storage.catalog import Catalog
from robosearch.storage.er_store import merge_items, read_er_record, write_er_record
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.video_io import VideoError, find_ffmpeg

if TYPE_CHECKING:  # the guard-facing batch module is imported lazily (see collect_batch_items)
    from robosearch.providers.gemini_batch import BatchDryRun, BatchItem, BatchRunReport
    from robosearch.providers.gemini_robotics import GeminiRequest

__all__ = [
    "BENCH_TASKS",
    "DEFAULT_BENCH_CONFIG_PATH",
    "EXIT_NEEDS_CONFIRMATION",
    "EXIT_NO_PRICE",
    "EXIT_OK",
    "BatchLike",
    "BatchOutcome",
    "BenchConfig",
    "BenchEpisodeSource",
    "BenchError",
    "BenchRunner",
    "BenchSample",
    "DryRunSummary",
    "FramesNotRendered",
    "LakeBenchSource",
    "LakeT0Frames",
    "PriceLookup",
    "PriceQuote",
    "RunDir",
    "RunReport",
    "RunSpec",
    "SampleCandidate",
    "T0FrameSource",
    "T0Unavailable",
    "ablation_spec",
    "bench_partition",
    "catalog_strata_reader",
    "collect_batch_items",
    "decoder_info",
    "draw_sample",
    "dry_run",
    "fewest_visible_subset",
    "full_spec",
    "load_bench_config",
    "load_cf_truth",
    "pilot_spec",
    "read_counterfactual_pairs",
    "read_report_strata",
    "read_sample_candidates",
    "request_options",
    "run_dir_for",
    "submit_batch",
]

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

BENCH_TASKS: Final[frozenset[str]] = frozenset({"er_bench", "er_baseline"})
"""Provider tasks the runner accepts: the paid row and the local baseline row (ADR D-6)."""

EXIT_OK: Final[int] = 0
EXIT_NO_PRICE: Final[int] = 3
"""Exit code of a dry run of an ``api`` model that has no entry in ``configs/api_prices.yaml``
(the user fills the prices; no entry, no call)."""
EXIT_NEEDS_CONFIRMATION: Final[int] = 4
"""Informational: the estimate is above $1 or 1,000 calls, so the orchestrator must ask the user
first (CLAUDE.md 2.2 rail 4). ``DryRunSummary.exit_code`` itself stays 0 in that case."""

_CONFIRM_USD: Final[float] = 1.0
_CONFIRM_CALLS: Final[int] = 1000
_SCHEMA_SAMPLE: Final[str] = "er-bench-sample-v1"
_SCHEMA_PLAN: Final[str] = "er-bench-plan-v1"
_SCHEMA_CF: Final[str] = "er-bench-cf-truth-v1"
_HEX: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{7,64}")


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above er_bench.py")


DEFAULT_BENCH_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "er" / "bench.yaml"


class BenchError(RuntimeError):
    """The bench cannot continue with the given inputs (messages carry ids, never paths)."""


# ===================================================================================== config
class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CorpusConfig(_Frozen):
    run_id: str = Field(min_length=1)
    rendered_only: bool = True


class DistractorBucket(_Frozen):
    label: str = Field(min_length=1)
    low: int = Field(ge=0)
    high: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.high < self.low:
            raise ValueError("bucket high must not be below low")
        return self


SAMPLE_DIMENSIONS: Final[tuple[str, ...]] = (
    "shape",
    "material",
    "controller_style",
    "robot",
    "lighting_preset",
    "distractor_bucket",
    "outcome",
)


class SampleConfig(_Frozen):
    size: int = Field(gt=0)
    seed: int = Field(ge=0)
    tag: int = Field(ge=0)
    dimensions: tuple[str, ...] = Field(min_length=1)
    report_dimensions: tuple[str, ...] = Field(min_length=1)
    distractor_buckets: tuple[DistractorBucket, ...] = Field(min_length=1)
    missing_value: str = Field(min_length=1)

    @model_validator(mode="after")
    def _known(self) -> Self:
        unknown = [
            d for d in (*self.dimensions, *self.report_dimensions) if d not in SAMPLE_DIMENSIONS
        ]
        if unknown or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError(f"dimensions must be distinct values of {SAMPLE_DIMENSIONS}")
        return self


class PilotConfig(_Frozen):
    size: int = Field(gt=0)


class SeedsConfig(_Frozen):
    base: int = Field(ge=0)
    ablation_permutation: int = Field(ge=0)
    counterfactual: int = Field(ge=0)


class PartitionBase(_Frozen):
    thinking_level: ThinkingLevel
    resolution: tuple[int, int]
    views: tuple[str, ...] = Field(min_length=1)
    tools: tuple[str, ...] = ()
    cap_set: Literal["low", "high"]

    @model_validator(mode="after")
    def _positive(self) -> Self:
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError("resolution must be (width, height) with positive sizes")
        return self


class CounterfactualConfig(_Frozen):
    axes: tuple[str, ...] = Field(min_length=1)
    max_pairs_per_axis: int = Field(gt=0)
    prior: Mapping[str, str]


class AblationOverrides(_Frozen):
    thinking_level: ThinkingLevel | None = None
    cap_set: Literal["low", "high"] | None = None
    resolution: tuple[int, int] | None = None
    views: tuple[str, ...] | None = None
    tools: tuple[str, ...] | None = None


class AblationConfig(_Frozen):
    subset: int = Field(gt=0)
    subset_rule: Literal["fewest_visible_px_at_k1"] | None = None
    min_visible_px_floor: bool = False
    items: tuple[str, ...] = ()
    exclude_prompts: tuple[str, ...] = ()
    repeats: tuple[int, ...] = ()
    overrides: AblationOverrides


class RunConfig(_Frozen):
    timeout_sec: FiniteFloat = Field(gt=0.0)
    max_retries: int = Field(ge=0)


class DryRunConfig(_Frozen):
    expected_output_tokens: int = Field(gt=0)


class BatchConfig(_Frozen):
    enabled: bool


class BenchConfig(_Frozen):
    """``configs/pipeline/er/bench.yaml`` (module docs of the file)."""

    version: Literal[1]
    description: str = ""
    corpus: CorpusConfig
    sample: SampleConfig
    pilot: PilotConfig
    seeds: SeedsConfig
    keyframes: KeyframeConfig
    partition: PartitionBase
    counterfactual: CounterfactualConfig
    ablations: Mapping[str, AblationConfig]
    run: RunConfig
    dry_run: DryRunConfig
    batch: BatchConfig

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.keyframes.camera not in self.partition.views:
            raise ValueError("keyframes.camera must be one of partition.views")
        if self.sample.tag == self.seeds.ablation_permutation == self.seeds.counterfactual:
            raise ValueError("seed tags must differ")
        return self

    def digest(self) -> str:
        """sha256 of the canonical JSON of the parsed config (independent of YAML comments)."""
        return hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()


def load_bench_config(path: str | Path = DEFAULT_BENCH_CONFIG_PATH) -> BenchConfig:
    """Parse and validate ``bench.yaml`` (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return BenchConfig.model_validate(cast("Mapping[str, object]", raw))


def _rng(seed: int, tag: int) -> np.random.Generator:
    """``np.random.default_rng(SeedSequence(seed, spawn_key=(tag,)))`` (ADR D-4, invariant 9)."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(tag,)))


# ===================================================================================== sampler
@dataclass(frozen=True, slots=True)
class SampleCandidate:
    """A rendered episode with the stratification values of the sample dimensions.

    ``values`` also carries ``material``, ``controller_style`` and ``lighting_preset`` for the
    report strata whether or not they are sample dimensions.
    """

    episode_id: str
    scenario: str
    values: Mapping[str, str]


def _bucket_label(n: object, cfg: SampleConfig) -> str:
    count = int(n) if isinstance(n, (int, float)) and not isinstance(n, bool) else 0
    for bucket in cfg.distractor_buckets:
        if bucket.low <= count <= bucket.high:
            return bucket.label
    raise BenchError(f"n_distractors {n!r} falls in no configured distractor bucket")


def _catalog_values(rec: EpisodeRecord, cfg: SampleConfig) -> dict[str, str]:
    """The stratification values of one catalog row (sample dimensions and report strata)."""
    params = rec.controller_params

    def text(key: str) -> str:
        value = params.get(key)
        return value if isinstance(value, str) and value else cfg.missing_value

    return {
        "shape": text("target_object"),
        "material": text("material_class"),
        "controller_style": text("controller_style"),
        "robot": rec.robot_model,
        "lighting_preset": rec.lighting_preset,
        "distractor_bucket": _bucket_label(params.get("n_distractors", 0), cfg),
        "outcome": "success" if rec.task_success else rec.failure_mode.value,
    }


def read_report_strata(
    lake: LakePaths,
    config: BenchConfig,
    episode_ids: Iterable[str],
    *,
    catalog: Catalog | None = None,
) -> dict[str, dict[str, str]]:
    """``episode -> {dimension: value}`` of ``sample.report_dimensions`` read from the lake catalog.

    Works for ANY catalog episode, not only the sample: the counterfactual hosts outside the
    200-sample get the same material, controller style and lighting strata as sampled episodes
    (the scorer takes scenario, shape, robot and outcome from the ground truth itself). Read-only;
    ``BenchError`` for an id that the catalog does not know (a silent gap would make the host's
    cells partial).
    """
    cat = Catalog(lake) if catalog is None else catalog
    out: dict[str, dict[str, str]] = {}
    for eid in sorted(set(episode_ids)):
        rec = cat.get_episode(eid)
        if rec is None:
            raise BenchError(f"episode {eid} is not in the catalog: its report strata are unknown")
        values = _catalog_values(rec, config.sample)
        out[eid] = {d: values[d] for d in config.sample.report_dimensions}
    return out


def catalog_strata_reader(
    lake: LakePaths, config: BenchConfig, *, catalog: Catalog | None = None
) -> Callable[[Sequence[str]], dict[str, dict[str, str]]]:
    """A ``StrataReader`` (``_er.report.generate_report(strata_reader=...)``) over the catalog."""
    cat = Catalog(lake) if catalog is None else catalog

    def reader(episode_ids: Sequence[str]) -> dict[str, dict[str, str]]:
        return read_report_strata(lake, config, episode_ids, catalog=cat)

    return reader


def read_sample_candidates(
    lake: LakePaths, config: BenchConfig, *, catalog: Catalog | None = None
) -> tuple[SampleCandidate, ...]:
    """Rendered episodes of the corpus with their stratification values (read-only, by id)."""
    cat = Catalog(lake) if catalog is None else catalog
    cfg = config.sample
    rendered = True if config.corpus.rendered_only else None
    found: list[SampleCandidate] = []
    for rec in cat.query_episodes(run_id=config.corpus.run_id, rendered=rendered):
        found.append(SampleCandidate(rec.episode_id, rec.task_type, _catalog_values(rec, cfg)))
    found.sort(key=lambda c: c.episode_id)
    return tuple(found)


@dataclass(frozen=True, slots=True)
class BenchSample:
    """The drawn sample (D-4) and everything derived from it.

    ``ranked[scenario]`` are the picks of a scenario in greedy rank order; ``episode_ids`` is the
    sample in ascending id order; ``permutation`` is the seeded order of the ablation subsets;
    ``strata`` holds every dimension value of every sampled episode for the report.
    """

    config_sha256: str
    seed: int
    tag: int
    n_candidates: int
    quotas: Mapping[str, int]
    shortfall: Mapping[str, int]
    ranked: Mapping[str, tuple[str, ...]]
    episode_ids: tuple[str, ...]
    pilot_ids: tuple[str, ...]
    permutation: tuple[str, ...]
    strata: Mapping[str, Mapping[str, str]]

    def subset(self, n: int) -> tuple[str, ...]:
        """The first ``n`` episodes of the seeded permutation (nested subsets, D-1)."""
        if n < 0:
            raise ValueError("subset size must be >= 0")
        return self.permutation[:n]

    def stratum_counts(self, dimensions: Sequence[str]) -> dict[str, dict[str, int]]:
        """Episodes per value of each dimension (scenario included under ``scenario``)."""
        out: dict[str, dict[str, int]] = {"scenario": {}}
        for dim in dimensions:
            out[dim] = {}
        scenario_of = {e: s for s, ids in self.ranked.items() for e in ids}
        for eid in self.episode_ids:
            sc = scenario_of[eid]
            out["scenario"][sc] = out["scenario"].get(sc, 0) + 1
            for dim in dimensions:
                v = self.strata[eid][dim]
                out[dim][v] = out[dim].get(v, 0) + 1
        return {d: dict(sorted(c.items())) for d, c in out.items()}

    def report_strata(self, dimensions: Sequence[str]) -> dict[str, dict[str, str]]:
        """``episode -> {dimension: value}`` for the scorer's ``strata`` argument (the catalog-only
        dimensions, ``bench.yaml sample.report_dimensions``)."""
        return {e: {d: self.strata[e][d] for d in dimensions} for e in self.episode_ids}

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "schema": _SCHEMA_SAMPLE,
            "config_sha256": self.config_sha256,
            "seed": self.seed,
            "tag": self.tag,
            "n_candidates": self.n_candidates,
            "quotas": dict(sorted(self.quotas.items())),
            "shortfall": dict(sorted(self.shortfall.items())),
            "ranked": {k: list(v) for k, v in sorted(self.ranked.items())},
            "episode_ids": list(self.episode_ids),
            "pilot_ids": list(self.pilot_ids),
            "permutation": list(self.permutation),
            "strata": {e: dict(sorted(v.items())) for e, v in sorted(self.strata.items())},
        }

    def digest(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.to_json())).hexdigest()


def draw_sample(candidates: Sequence[SampleCandidate], config: BenchConfig) -> BenchSample:
    """Stratified sample of ``config.sample.size`` episodes (D-4; module docs).

    Quota per scenario: ``size // n`` plus one for the first ``size % n`` scenarios in name
    order. A scenario with fewer candidates than its quota contributes all of them and the
    difference is reported in ``shortfall`` (the sample is then smaller than ``size``; nothing is
    redistributed, so the draw stays a pure function of the candidate set). Within a scenario the
    pick is greedy: repeatedly the candidate maximising
    ``sum over dimensions of 1 / (1 + n[dimension = value])`` (exact fractions, ``n`` counted over
    the picks of this scenario so far); ties go to the candidate with the lowest priority of one
    seeded uniform draw per candidate (candidates sorted by id, one ``rng.random(k)`` per scenario
    in name order), so the result depends only on the candidate set and the config, never on the
    input order.
    """
    cfg = config.sample
    if not candidates:
        raise BenchError("no candidates to sample from")
    by_scenario: dict[str, list[SampleCandidate]] = {}
    for cand in sorted(candidates, key=lambda c: c.episode_id):
        by_scenario.setdefault(cand.scenario, []).append(cand)
    scenarios = tuple(sorted(by_scenario))
    base, extra = divmod(cfg.size, len(scenarios))
    quotas = {s: base + (1 if i < extra else 0) for i, s in enumerate(scenarios)}
    rng = _rng(cfg.seed, cfg.tag)
    ranked: dict[str, tuple[str, ...]] = {}
    shortfall: dict[str, int] = {}
    for scenario in scenarios:
        pool = by_scenario[scenario]
        priority = rng.random(len(pool))
        remaining = list(range(len(pool)))
        counts: dict[tuple[str, str], int] = {}
        picks: list[str] = []
        take = min(quotas[scenario], len(pool))
        if take < quotas[scenario]:
            shortfall[scenario] = quotas[scenario] - take
        for _ in range(take):
            best = min(
                remaining,
                key=lambda i: (
                    -sum(
                        (Fraction(1, 1 + counts.get((d, pool[i].values[d]), 0)))
                        for d in cfg.dimensions
                    ),
                    float(priority[i]),
                ),
            )
            remaining.remove(best)
            picks.append(pool[best].episode_id)
            for d in cfg.dimensions:
                key = (d, pool[best].values[d])
                counts[key] = counts.get(key, 0) + 1
        ranked[scenario] = tuple(picks)
    chosen = sorted(e for ids in ranked.values() for e in ids)
    pilot: list[str] = []
    for k in range(config.pilot.size):
        scenario = scenarios[k % len(scenarios)]
        rank = k // len(scenarios)
        if rank < len(ranked[scenario]):
            pilot.append(ranked[scenario][rank])
    perm_rng = _rng(config.seeds.base, config.seeds.ablation_permutation)
    order = perm_rng.permutation(len(chosen))
    permutation = tuple(chosen[int(i)] for i in order)
    value_of = {c.episode_id: dict(c.values) for c in candidates}
    return BenchSample(
        config_sha256=config.digest(),
        seed=cfg.seed,
        tag=cfg.tag,
        n_candidates=len(candidates),
        quotas=quotas,
        shortfall=shortfall,
        ranked=ranked,
        episode_ids=tuple(chosen),
        pilot_ids=tuple(pilot),
        permutation=permutation,
        strata={e: value_of[e] for e in chosen},
    )


def fewest_visible_subset(
    visible_px: Mapping[str, int], *, n: int, min_visible_px: int | None = None
) -> tuple[str, ...]:
    """The ``n`` episodes with the fewest visible K1 target pixels (``code_execution`` ablation).

    ``min_visible_px`` (the ground-truth visibility floor) drops episodes whose target is not
    visible at all; ties by episode id.
    """
    pool = [
        (px, eid)
        for eid, px in visible_px.items()
        if min_visible_px is None or px >= min_visible_px
    ]
    pool.sort()
    return tuple(eid for _, eid in pool[:n])


# ================================================================================= partitions
def request_options(
    base: PartitionBase, overrides: AblationOverrides | None = None
) -> RequestOptions:
    """The partition options of a spec: the base partition with the ablation's overrides."""
    o = overrides or AblationOverrides()
    return RequestOptions(
        thinking_level=o.thinking_level or base.thinking_level,
        cap_set=o.cap_set or base.cap_set,
        resolution=o.resolution or base.resolution,
        views=o.views or base.views,
        tools=base.tools if o.tools is None else o.tools,
    )


def bench_partition(
    info: ProviderInfo, prompts: PromptSet, config: BenchConfig, options: RequestOptions
) -> ERPartition:
    """The lake partition of (provider identity, prompt set, options) (D-5).

    ``keyframe_rule`` is ``<rule>+k1=<k1 rule>`` (A-1), so a different K1 rule is a different
    partition. A pinned local model's hex ``revision`` enters the slug; the mock's does not.
    """
    part_options = er_options(
        thinking_level=options.thinking_level,
        caps=prompts.caps(options.cap_set),
        keyframe_rule=config.keyframes.rule_id,
        resolution=options.resolution,
        views=options.views,
        tools=options.tools,
        schema_sha256=er_schemas_sha256(
            ER_ANSWER_MODELS[name] for name in prompts.schema_model_names()
        ),
    )
    revision = info.revision if info.revision and _HEX.fullmatch(info.revision) else None
    return ERPartition.build(
        provider=info.provider,
        model=info.model,
        prompt_version=prompts.prompt_version,
        options=part_options,
        revision=revision,
    )


@dataclass(frozen=True, slots=True)
class RunSpec:
    """What one invocation asks: episodes, the partition options and which items.

    ``items`` (None = all) are item ids without a repeat suffix; ``exclude_prompts`` removes prompt
    ids; ``repeats`` are the run numbers to emit; counterfactual pairs are part of the spec only for
    the full run and the local baseline.
    """

    name: str
    episode_ids: tuple[str, ...]
    options: RequestOptions
    items: frozenset[str] | None = None
    exclude_prompts: frozenset[str] = frozenset()
    repeats: tuple[int, ...] = (1,)
    with_counterfactual: bool = False

    def wants(self, item_id: str) -> bool:
        if self.items is not None and item_id not in self.items:
            return False
        return item_id.split("/", 1)[0] not in self.exclude_prompts

    def wanted_digest(self) -> str:
        """sha256 of what this spec asks per episode (name, item filter, exclusions, repeats).

        The ``episode_done`` shortcut of a run directory is keyed by it, so two specs that share a
        partition (a full run and an ablation with an explicit ``--run-id``) never skip each
        other's items.
        """
        payload = {
            "name": self.name,
            "items": None if self.items is None else sorted(self.items),
            "exclude_prompts": sorted(self.exclude_prompts),
            "repeats": list(self.repeats),
            "with_counterfactual": self.with_counterfactual,
        }
        return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def pilot_spec(sample: BenchSample, config: BenchConfig) -> RunSpec:
    """The pilot: the pilot episodes under the BASE options (the full run reuses its records)."""
    return RunSpec("pilot", sample.pilot_ids, request_options(config.partition))


def full_spec(sample: BenchSample, config: BenchConfig) -> RunSpec:
    """The full run: every sampled episode and the counterfactual pairs, base options."""
    return RunSpec(
        "full", sample.episode_ids, request_options(config.partition), with_counterfactual=True
    )


def ablation_spec(
    name: str,
    sample: BenchSample,
    config: BenchConfig,
    *,
    subset_ids: Sequence[str] | None = None,
) -> RunSpec:
    """The spec of an ablation of ``bench.yaml``.

    ``subset_ids`` replaces the permutation prefix (needed by the data-dependent
    ``fewest_visible_px_at_k1`` rule: compute it with :func:`fewest_visible_subset`). The local
    baseline runs everything except its ``exclude_prompts`` with the BASE options.
    """
    cfg = config.ablations.get(name)
    if cfg is None:
        raise BenchError(f"unknown ablation {name!r}; known: {sorted(config.ablations)}")
    if cfg.subset_rule is not None and subset_ids is None:
        raise BenchError(f"ablation {name!r} needs subset_ids (rule {cfg.subset_rule})")
    episodes = tuple(subset_ids) if subset_ids is not None else sample.subset(cfg.subset)
    unknown = sorted(set(episodes) - set(sample.episode_ids))
    if unknown:
        raise BenchError(f"subset_ids outside the sample: {unknown[:3]}")
    repeats = tuple(cfg.repeats) if cfg.repeats else (1,)
    return RunSpec(
        name=name,
        episode_ids=episodes,
        options=request_options(config.partition, cfg.overrides),
        items=frozenset(cfg.items) if cfg.items else None,
        exclude_prompts=frozenset(cfg.exclude_prompts),
        repeats=repeats,
        with_counterfactual=name == "local_baseline",
    )


# ================================================================================ episode source
class FramesNotRendered(BenchError):
    """Frames of another size than the stored ones are not rendered yet (heavy-lock step).

    ``size`` and ``times_sec`` say what the orchestrator renders with
    ``robosearch.sim.er_keyframes.render_keyframes_batch`` before running again.
    """

    def __init__(self, episode_id: str, size: tuple[int, int], times_sec: Sequence[float]) -> None:
        self.episode_id = episode_id
        self.size = size
        self.times_sec = tuple(float(t) for t in times_sec)
        super().__init__(
            f"{episode_id}: keyframes at {size[0]}x{size[1]} for {len(self.times_sec)} stored "
            "time(s) are not rendered"
        )


class T0Unavailable(BenchError):
    """The t = 0 frame of an episode is neither stored nor rendered (``reason``: stable code)."""

    def __init__(self, episode_id: str, reason: str = "t0_not_rendered") -> None:
        self.episode_id = episode_id
        self.reason = reason
        super().__init__(f"{episode_id}: {reason}")


class BenchEpisodeSource(Protocol):
    """Opens one episode for the request builder; ``close`` releases it."""

    def open(self, episode_id: str) -> BenchEpisode: ...


class T0FrameSource(Protocol):
    """The t = 0 frame of an episode (counterfactual pairs); raises :class:`T0Unavailable`."""

    def t0_frame(self, episode_id: str) -> T0Frame: ...


class _LakeEpisode:
    """:class:`BenchEpisode` over a :class:`GroundTruthReader` and the stored videos."""

    def __init__(
        self,
        lake: LakePaths,
        reader: GroundTruthReader,
        media: KeyframeMedia,
        keyframes: KeyframeConfig,
        native_size: tuple[int, int],
    ) -> None:
        self._lake = lake
        self._reader = reader
        self._media = media
        self._kf = keyframes
        self._native = native_size
        self._streams: dict[str, KeyframeStream | None] = {}
        self._contact: float | Literal["unset"] | None = "unset"
        self._earliest: float | Literal["unset"] | None = "unset"

    @property
    def episode_id(self) -> str:
        return self._reader.episode_id

    @property
    def task_type(self) -> str:
        return self._reader.facts.task_type

    @property
    def target_shape(self) -> str:
        return self._reader.facts.target_shape

    @property
    def contact_start_sec(self) -> float | None:
        if self._contact == "unset":
            self._contact = self._reader.first_event_time(PhysicsEventType.CONTACT_START)
        return self._contact

    @property
    def earliest_event_sec(self) -> float | None:
        if self._earliest == "unset":
            events = self._reader.detector_events()
            self._earliest = min((e.t_sec for e in events), default=None)
        return self._earliest

    def _stream(self, camera: str) -> KeyframeStream | None:
        if camera not in self._streams:
            self._streams[camera] = self._media.open_stream(self.episode_id, camera)
        return self._streams[camera]

    def timestamps_sec(self, camera: str) -> F64 | None:
        stream = self._stream(camera)
        return None if stream is None else np.asarray(stream.timestamps_sec, dtype=np.float64)

    def read_frames(self, camera: str, indices: Sequence[int], size: tuple[int, int]) -> U8:
        stream = self._stream(camera)
        if stream is None:
            raise RequestError("no_rendered_frames", self.episode_id)
        if size == self._native:
            return np.asarray(stream.read_frames(indices), dtype=np.uint8)
        from robosearch.sim.er_keyframes import er_frames_uri, read_keyframes

        times = [float(stream.timestamps_sec[int(i)]) for i in indices]
        try:
            ks = read_keyframes(
                er_frames_uri(self._lake, self.episode_id, camera, size[0], size[1])
            )
        except FileNotFoundError:
            raise FramesNotRendered(self.episode_id, size, times) from None
        stamps = np.asarray(ks.frame_timestamps_sec, dtype=np.float64)
        pos = np.searchsorted(stamps, np.asarray(times), side="left")
        missing = [
            t
            for t, p in zip(times, pos, strict=True)
            if int(p) >= stamps.shape[0] or float(stamps[int(p)]) != t
        ]
        if missing:
            raise FramesNotRendered(self.episode_id, size, missing)
        return np.stack([ks.rgb(int(p)) for p in pos]).astype(np.uint8)

    def visible_object_count(self, index: int) -> int:
        return int(self._reader.frame_ground_truth(int(index)).counts().total)

    def contact_in_image(self, index: int) -> bool:
        pixel = self._reader.contact_pixel(int(index))
        return pixel is not None and bool(pixel.in_image)

    def read_video(self, camera: str) -> bytes:
        return read_bytes(str(self._lake.video(self.episode_id, camera)))

    def close(self) -> None:
        self._reader.close()


class LakeBenchSource:
    """:class:`BenchEpisodeSource` over a data lake (read-only; nothing is rendered or written).

    Opens the :class:`GroundTruthReader` (labels, detector events, masks, contact points) and the
    stored third-person video. Another frame size than ``native_size`` is read from a keyframe set
    that a render worker published earlier (:class:`FramesNotRendered` otherwise).
    """

    def __init__(
        self,
        lake: LakePaths,
        keyframes: KeyframeConfig,
        *,
        native_size: tuple[int, int] = (320, 240),
        media: KeyframeMedia | None = None,
        gt_config: GtConfig | None = None,
    ) -> None:
        self._lake = lake
        self._kf = keyframes
        self._native = native_size
        self._media: KeyframeMedia = LakeKeyframeMedia(lake) if media is None else media
        self._gt = load_gt_config() if gt_config is None else gt_config

    def open(self, episode_id: str) -> BenchEpisode:
        reader = GroundTruthReader.open(self._lake, episode_id, config=self._gt)
        return _LakeEpisode(self._lake, reader, self._media, self._kf, self._native)


class LakeT0Frames:
    """:class:`T0FrameSource`: stored frame 0 of a rendered episode, else a published step-0
    keyframe set; otherwise :class:`T0Unavailable` (the orchestrator renders it under the heavy
    lock with ``robosearch.sim.er_keyframes.render_t0``)."""

    def __init__(
        self,
        lake: LakePaths,
        keyframes: KeyframeConfig,
        *,
        native_size: tuple[int, int] = (320, 240),
        media: KeyframeMedia | None = None,
    ) -> None:
        self._lake = lake
        self._kf = keyframes
        self._native = native_size
        self._media: KeyframeMedia = LakeKeyframeMedia(lake) if media is None else media

    def t0_frame(self, episode_id: str) -> T0Frame:
        stream = self._media.open_stream(episode_id, self._kf.camera)
        if stream is not None:
            image = np.asarray(stream.read_frames([0]), dtype=np.uint8)[0]
            return T0Frame(image=image, t_sec=float(stream.timestamps_sec[0]), frame_index=0)
        from robosearch.sim.er_keyframes import er_frames_uri, read_keyframes

        width, height = self._native
        try:
            ks = read_keyframes(
                er_frames_uri(self._lake, episode_id, self._kf.camera, width, height)
            )
        except FileNotFoundError:
            raise T0Unavailable(episode_id) from None
        if ks.n_frames == 0 or int(ks.step_index[0]) != 0:
            raise T0Unavailable(episode_id, "t0_not_in_keyframe_set")
        return T0Frame(image=ks.rgb(0), t_sec=float(ks.frame_timestamps_sec[0]), frame_index=0)


def read_counterfactual_pairs(
    lake: LakePaths, config: BenchConfig, *, catalog: Catalog | None = None
) -> tuple[CounterfactualPair, ...]:
    """The counterfactual pairs of the corpus (D-1): families of the sweep axes, seeded choice.

    Reads every episode of the corpus run (rendered or not). The seeded generator is tag 3 of D-4.
    """
    cat = Catalog(lake) if catalog is None else catalog
    cf = config.counterfactual
    rows: list[FamilyRow] = []
    for rec in cat.query_episodes(run_id=config.corpus.run_id):
        params = rec.controller_params
        fid = params.get("variation_family_id")
        axis = params.get("variation_axis")
        member = params.get("variation_member")
        if not isinstance(fid, str) or not isinstance(axis, str) or axis not in cf.axes:
            continue
        if not isinstance(member, int) or isinstance(member, bool):
            continue
        value: float | str
        if axis == "surface_friction":
            value = float(rec.surface_friction)
        elif axis == "object_mass_kg":
            value = float(rec.object_mass_kg)
        else:
            raw = params.get(axis)
            if not isinstance(raw, str):
                continue
            value = raw
        shape = params.get("target_object")
        rows.append(
            FamilyRow(
                episode_id=rec.episode_id,
                family_id=fid,
                axis=axis,
                member=member,
                task_success=rec.task_success,
                task_type=rec.task_type,
                target_shape=shape if isinstance(shape, str) else "object",
                axis_value=value,
            )
        )
    families: tuple[Family, ...] = families_from_rows(rows)
    return choose_counterfactual_pairs(
        families,
        axes=cf.axes,
        max_pairs_per_axis=cf.max_pairs_per_axis,
        prior=cf.prior,
        rng=_rng(config.seeds.base, config.seeds.counterfactual),
    )


DECODE_COMMAND: Final[str] = (
    "ffmpeg -ss <seek> -i <video> -an -sn -frames:v <n> -fps_mode passthrough -f rawvideo "
    "-pix_fmt rgb24 - (robosearch.storage.video_io.read_video_window)"
)


def decoder_info() -> dict[str, str]:
    """The ffmpeg version line and the decode command (ADR D-1: written to the run manifest).

    Decoders may differ in the last bit; a different decoder is a response-cache miss, never a
    silent mix, and reports never re-decode. ``ffmpeg: unavailable`` when ffmpeg cannot be run.
    """
    try:
        proc = subprocess.run(
            [find_ffmpeg(), "-version"], capture_output=True, timeout=30, check=False
        )
        first = proc.stdout.decode("utf-8", errors="replace").splitlines()
        version = first[0].strip() if proc.returncode == 0 and first else "unavailable"
    except (OSError, subprocess.SubprocessError, VideoError):
        version = "unavailable"
    return {"ffmpeg": version, "decode_command": DECODE_COMMAND}


# =================================================================================== run directory
def run_dir_for(runs_root: Path, run_id: str) -> Path:
    """``<runs_root>/er-bench-<run id>`` (ADR D-7)."""
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", run_id):
        raise ValueError(f"run id {run_id!r} is not a plain token")
    return runs_root / f"er-bench-{run_id}"


class RunDir:
    """The local run directory: JSON files and an append-only event log.

    Local operational files (invariant 14 exemption): no timestamps, no absolute paths and no
    secrets are ever written. Files are published atomically; the log is flushed and ``fsync``-ed
    per event so a killed run keeps every event that happened before the kill.
    """

    EVENTS: Final[str] = "manifest.jsonl"

    def __init__(self, path: Path) -> None:
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def write_json(self, name: str, value: object) -> None:
        data = canonical_json_bytes(value) + b"\n"
        fd, tmp = tempfile.mkstemp(dir=self.path, prefix=f".{name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path / name)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    def read_json(self, name: str) -> object | None:
        target = self.path / name
        return json.loads(target.read_text(encoding="utf-8")) if target.is_file() else None

    def append_event(self, event: Mapping[str, JsonValue]) -> None:
        line = canonical_json_bytes(dict(event)) + b"\n"
        with (self.path / self.EVENTS).open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def events(self) -> list[dict[str, Any]]:
        target = self.path / self.EVENTS
        if not target.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for line in target.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(cast("dict[str, Any]", json.loads(line)))
            except ValueError:  # a torn last line of a killed writer is ignored
                continue
        return rows

    def done_episodes(self, partition_id: str, wanted_digest: str) -> frozenset[str]:
        """Episodes finished for this partition AND this spec (``RunSpec.wanted_digest``).

        An event without a matching digest (an older run directory, another spec on the same
        partition) does not count, so the episode is planned again; recorded items are still
        skipped item by item.
        """
        return frozenset(
            str(e["episode_id"])
            for e in self.events()
            if e.get("event") == "episode_done"
            and e.get("partition_id") == partition_id
            and e.get("wanted_digest") == wanted_digest
        )

    def done_pairs(self, partition_id: str) -> frozenset[str]:
        return frozenset(
            str(e["family_id"])
            for e in self.events()
            if e.get("event") == "cf_done" and e.get("partition_id") == partition_id
        )


def load_cf_truth(run_dir: Path) -> dict[tuple[str, str], Any]:
    """The counterfactual truth persisted by a run, keyed ``(episode_id, item id)`` for the scorer.

    Returns ``CounterfactualTruth`` values (``pipeline._er.scoring``). Raises ``BenchError`` for a
    missing or foreign file.
    """
    from robosearch.pipeline._er.scoring import CounterfactualTruth

    raw = RunDir(run_dir).read_json("cf_truth.json")
    if not isinstance(raw, dict) or cast("dict[str, Any]", raw).get("schema") != _SCHEMA_CF:
        raise BenchError("cf_truth.json is missing or not an er-bench cf truth file")
    out: dict[tuple[str, str], Any] = {}
    for row in cast("list[dict[str, Any]]", cast("dict[str, Any]", raw)["pairs"]):
        out[(str(row["host_episode_id"]), str(row["item_id"]))] = CounterfactualTruth(
            failing_choice=row["failing_choice"],
            axis=str(row["axis"]),
            prior_choice=row["prior_choice"],
        )
    return out


def _cf_truth_document(pairs: Sequence[CounterfactualPair]) -> dict[str, JsonValue]:
    rows: list[JsonValue] = [
        {
            "host_episode_id": p.host_episode_id,
            "item_id": f"erb-cf-v1/{p.tag}",
            "family_id": p.family_id,
            "axis": p.axis,
            "a_episode_id": p.a.episode_id,
            "b_episode_id": p.b.episode_id,
            "failing_choice": p.failing_choice,
            "prior_choice": p.prior_choice,
        }
        for p in sorted(pairs, key=lambda p: p.family_id)
    ]
    return {"schema": _SCHEMA_CF, "pairs": rows}


# ===================================================================================== planning
def _builder(
    episode: BenchEpisode,
    spec: RunSpec,
    prompts: PromptSet,
    config: BenchConfig,
    gt: GtConfig,
    repeats: Sequence[int] | None = None,
) -> EpisodeRequestBuilder:
    return EpisodeRequestBuilder(
        episode,
        prompts,
        config.keyframes,
        spec.options,
        atol_sec=gt.temporal.time_atol_sec,
        only=spec.wants,
        repeats=spec.repeats if repeats is None else repeats,
    )


def _cf_request(
    pair: CounterfactualPair,
    t0: T0FrameSource,
    prompts: PromptSet,
    config: BenchConfig,
    spec: RunSpec,
    *,
    placeholder: bool = False,
) -> BenchRequest:
    try:
        fa, fb = t0.t0_frame(pair.a.episode_id), t0.t0_frame(pair.b.episode_id)
    except T0Unavailable:
        if not placeholder:
            raise
        width, height = spec.options.resolution
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        fa = fb = T0Frame(image=blank, t_sec=0.0, frame_index=0)
    return build_counterfactual_request(
        pair, fa, fb, prompts, spec.options, config.keyframes, repeat=1
    )


# ===================================================================================== dry run
@dataclass(frozen=True, slots=True)
class PriceQuote:
    """One model's price entry (``configs/api_prices.yaml``; the repository never holds a price)."""

    model: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    batch_factor: float = 1.0
    digest8: str = ""


PriceLookup = Callable[[str, str], PriceQuote | None]
"""``(provider, model) -> PriceQuote | None``; injected (the CLI wires the guard's price table)."""


@dataclass(frozen=True, slots=True)
class DryRunSummary:
    """What a spec WOULD ask and cost; nothing was sent, reserved or written.

    ``output_tokens_expected`` uses ``bench.yaml dry_run.expected_output_tokens`` per request (an
    estimate); ``output_tokens_ceiling`` the output caps (what a reservation holds). Costs are
    ``None`` when the model needs a price and has none (``price`` is ``None``).
    """

    spec_name: str
    partition_id: str
    provider: str
    model: str
    tier: str
    n_episodes: int
    n_requests: int
    n_recorded: int
    n_to_call: int
    by_prompt: Mapping[str, int]
    n_cf_pairs: int
    n_cf_t0_unavailable: int
    skipped: Mapping[str, int]
    input_tokens: int
    output_tokens_expected: int
    output_tokens_ceiling: int
    price: PriceQuote | None
    price_needed: bool
    cost_expected_usd: float | None
    cost_ceiling_usd: float | None
    cost_expected_batch_usd: float | None

    @property
    def exit_code(self) -> int:
        """:data:`EXIT_NO_PRICE` for a paid model without a price entry, else :data:`EXIT_OK`."""
        return EXIT_NO_PRICE if self.price_needed and self.price is None else EXIT_OK

    @property
    def requires_user_confirmation(self) -> bool:
        """True above $1 or 1,000 calls (CLAUDE.md 2.2 rail 4); unknown cost counts as above."""
        if self.n_to_call > _CONFIRM_CALLS:
            return True
        if self.price_needed:
            return self.cost_ceiling_usd is None or self.cost_ceiling_usd > _CONFIRM_USD
        return False

    def render(self) -> str:
        lines = [
            f"ER-Sim-Bench dry run [{self.spec_name}] partition {self.partition_id}",
            f"  provider {self.provider}/{self.model} (tier {self.tier})",
            f"  {self.n_episodes} episode(s): {self.n_requests} request(s), "
            f"{self.n_recorded} already in the lake, {self.n_to_call} to call"
            + (f", {self.n_cf_pairs} counterfactual pair(s)" if self.n_cf_pairs else ""),
        ]
        if self.n_cf_t0_unavailable:
            lines.append(
                f"  {self.n_cf_t0_unavailable} pair(s) have no t=0 frame yet (estimated with a "
                "blank frame; render them first)"
            )
        lines.append(
            "  by prompt: " + ", ".join(f"{k} {v}" for k, v in sorted(self.by_prompt.items()))
        )
        if self.skipped:
            lines.append(
                "  skipped episodes: "
                + ", ".join(f"{k} {v}" for k, v in sorted(self.skipped.items()))
            )
        lines.append(
            f"  tokens (estimate, tokens.yaml): input {self.input_tokens}, output expected "
            f"{self.output_tokens_expected}, output ceiling {self.output_tokens_ceiling}"
        )
        if not self.price_needed:
            lines.append("  no price needed (mock or local tier): $0")
        elif self.price is None:
            lines.append(
                f"  NO PRICE ENTRY for {self.provider}/{self.model}: add it to "
                "configs/api_prices.yaml (the user fills it). No cost can be estimated and no call "
                f"is made. Exit code {EXIT_NO_PRICE}."
            )
        else:
            lines.append(
                f"  prices: input ${self.price.input_usd_per_mtok}/Mtok, output "
                f"${self.price.output_usd_per_mtok}/Mtok, batch factor {self.price.batch_factor}, "
                f"prices sha256 {self.price.digest8 or 'n/a'}"
            )
            lines.append(
                f"  estimated cost: ${self.cost_expected_usd:.4f} expected, "
                f"${self.cost_ceiling_usd:.4f} ceiling, ${self.cost_expected_batch_usd:.4f} as a "
                "batch (expected)"
                if self.cost_expected_usd is not None
                and self.cost_ceiling_usd is not None
                and self.cost_expected_batch_usd is not None
                else "  estimated cost: n/a"
            )
        if self.requires_user_confirmation:
            lines.append("  above $1 or 1,000 calls: the user must approve before a paid run")
        return "\n".join(lines)


def dry_run(
    spec: RunSpec,
    *,
    lake: LakePaths,
    reasoner_info: ProviderInfo,
    source: BenchEpisodeSource,
    prompts: PromptSet,
    config: BenchConfig,
    pairs: Sequence[CounterfactualPair] = (),
    t0_source: T0FrameSource | None = None,
    price_lookup: PriceLookup | None = None,
    gt_config: GtConfig | None = None,
    retry_failed: bool = False,
) -> DryRunSummary:
    """Plan ``spec`` and estimate tokens and cost. Never calls a reasoner and writes nothing.

    Requests already stored in the lake record of this partition are not counted as calls
    (``n_recorded``; with ``retry_failed`` a failed item counts again). Episodes that cannot be
    planned are counted under ``skipped`` with a reason code. Tokens: the input estimate of
    ``configs/pipeline/er/tokens.yaml`` through the provider's own request builder; output: the
    expected figure of ``bench.yaml`` and the caps. The price comes from ``price_lookup`` (for an
    ``api``-tier identity only); no entry gives ``exit_code == EXIT_NO_PRICE``.
    """
    gt = load_gt_config() if gt_config is None else gt_config
    partition = bench_partition(reasoner_info, prompts, config, spec.options)
    tokens = load_token_config()
    n_requests = n_recorded = n_to_call = 0
    input_tokens = out_expected = out_ceiling = 0
    by_prompt: dict[str, int] = {}
    skipped: dict[str, int] = {}

    def count(br: BenchRequest, recorded: bool) -> None:
        nonlocal n_requests, n_recorded, n_to_call, input_tokens, out_expected, out_ceiling
        n_requests += 1
        if recorded:
            n_recorded += 1
            return
        n_to_call += 1
        by_prompt[br.prompt_id] = by_prompt.get(br.prompt_id, 0) + 1
        gem = build_request(br.request, br.schema, model=reasoner_info.model)
        input_tokens += tokens.estimate_input_tokens(gem)
        out_expected += min(config.dry_run.expected_output_tokens, br.request.max_output_tokens)
        out_ceiling += br.request.max_output_tokens

    for eid in spec.episode_ids:
        existing = _existing_items(lake, eid, partition.partition_id)
        try:
            episode = source.open(eid)
        except (FileNotFoundError, GroundTruthError, BenchError, RequestError) as exc:
            skipped[_reason(exc)] = skipped.get(_reason(exc), 0) + 1
            continue
        try:
            requests = _builder(episode, spec, prompts, config, gt).build()
        except (RequestError, FramesNotRendered) as exc:
            skipped[_reason(exc)] = skipped.get(_reason(exc), 0) + 1
            continue
        finally:
            episode.close()
        for br in requests:
            count(br, _is_recorded(existing, br.item_id, retry_failed))
    n_pairs = n_missing = 0
    if spec.with_counterfactual and pairs and t0_source is not None:
        for pair in pairs:
            n_pairs += 1
            host = _existing_items(lake, pair.host_episode_id, partition.partition_id)
            item_id = f"erb-cf-v1/{pair.tag}"
            try:
                br = _cf_request(pair, t0_source, prompts, config, spec)
            except T0Unavailable:
                n_missing += 1
                br = _cf_request(pair, t0_source, prompts, config, spec, placeholder=True)
            count(br, _is_recorded(host, item_id, retry_failed))
    paid = reasoner_info.tier.value == "api"
    price = (
        price_lookup(reasoner_info.provider, reasoner_info.model) if paid and price_lookup else None
    )
    cost = ceiling = batch = None
    if price is not None:
        in_usd = input_tokens * price.input_usd_per_mtok / 1e6
        cost = in_usd + out_expected * price.output_usd_per_mtok / 1e6
        ceiling = in_usd + out_ceiling * price.output_usd_per_mtok / 1e6
        batch = cost * price.batch_factor
    return DryRunSummary(
        spec_name=spec.name,
        partition_id=partition.partition_id,
        provider=reasoner_info.provider,
        model=reasoner_info.model,
        tier=reasoner_info.tier.value,
        n_episodes=len(spec.episode_ids),
        n_requests=n_requests,
        n_recorded=n_recorded,
        n_to_call=n_to_call,
        by_prompt=dict(sorted(by_prompt.items())),
        n_cf_pairs=n_pairs,
        n_cf_t0_unavailable=n_missing,
        skipped=dict(sorted(skipped.items())),
        input_tokens=input_tokens,
        output_tokens_expected=out_expected,
        output_tokens_ceiling=out_ceiling,
        price=price,
        price_needed=paid,
        cost_expected_usd=cost,
        cost_ceiling_usd=ceiling,
        cost_expected_batch_usd=batch,
    )


def _reason(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    return f"{type(exc).__name__}:{reason}" if isinstance(reason, str) else type(exc).__name__


def _existing_items(lake: LakePaths, episode_id: str, partition_id: str) -> dict[str, ERRecordItem]:
    record = read_er_record(lake, episode_id, partition_id)
    return {} if record is None else {i.item_id: i for i in record.items}


def _is_recorded(existing: Mapping[str, ERRecordItem], item_id: str, retry_failed: bool) -> bool:
    item = existing.get(item_id)
    if item is None:
        return False
    return item.status == "ok" or not retry_failed


# ===================================================================================== runner
@dataclass(frozen=True, slots=True)
class RunReport:
    """What :meth:`BenchRunner.run` did (counts and codes only; no timestamps, no paths)."""

    spec_name: str
    partition_id: str
    n_episodes: int
    n_episodes_done_before: int
    n_episodes_finished: int
    n_called: int
    n_ok: int
    n_failed: int
    n_already_recorded: int
    skipped: Mapping[str, int]
    n_cf_pairs: int
    n_cf_done: int
    n_cf_skipped: Mapping[str, int] = field(default_factory=lambda: {})
    stopped: str | None = None


def _logical_sha256(request: ERRequest, schema: type[BaseModel]) -> str:
    """Request identity for a reasoner without a cache key (mock): text, frame hashes, settings."""
    payload: dict[str, JsonValue] = {
        "schema": schema.__name__,
        "system": request.system_instruction,
        "prompt": request.prompt,
        "frames": [[f.text, f.camera, f.image_sha256] for f in request.frames],
        "video": None if request.video is None else hashlib.sha256(request.video).hexdigest(),
        "max_output_tokens": request.max_output_tokens,
        "thinking_level": request.thinking_level,
        "tools": list(request.tools),
        "repeat": request.repeat,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _request_key(reasoner: EmbodiedReasoner, request: ERRequest, schema: type[BaseModel]) -> str:
    key_fn = getattr(reasoner, "cache_key", None)
    if callable(key_fn):
        return str(key_fn(request, schema))
    return _logical_sha256(request, schema)


@dataclass(frozen=True, slots=True)
class _Answered:
    value: BaseModel
    request_sha256: str
    response_text: str
    usage: ERUsage | None
    served_model_version: str | None


def _ask(
    reasoner: EmbodiedReasoner,
    br: BenchRequest,
    *,
    max_retries: int,
    timeout_sec: float | None,
) -> _Answered:
    detailed = getattr(reasoner, "reason_json_detailed", None)
    if callable(detailed):
        result = detailed(br.request, br.schema, max_retries=max_retries, timeout_sec=timeout_sec)
        if not isinstance(result, ERCallResult):
            raise BenchError("reason_json_detailed returned an unexpected result type")
        call = cast("ERCallResult[BaseModel]", result)
        return _Answered(
            value=call.value,
            request_sha256=call.request_sha256,
            response_text=call.response_text,
            usage=ERUsage(
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                thought_tokens=call.thought_tokens,
            ),
            served_model_version=call.served_model_version,
        )
    plain = reasoner.reason_json(
        br.request, br.schema, max_retries=max_retries, timeout_sec=timeout_sec
    )
    usage = (
        None
        if plain.usage is None
        else ERUsage(input_tokens=plain.usage.input_tokens, output_tokens=plain.usage.output_tokens)
    )
    text = canonical_json_bytes(plain.value.model_dump(mode="json")).decode("utf-8")
    return _Answered(plain.value, _request_key(reasoner, br.request, br.schema), text, usage, None)


def _labels_ok(value: BaseModel, br: BenchRequest) -> bool:
    """A temporal answer may name only labels that were sent (D-1: unknown label = invalid)."""
    if not br.check_labels:
        return True
    sent = set(br.answer_labels)
    named = (getattr(value, "completion_frame", None), getattr(value, "failure_frame", None))
    return all(label is None or label in sent for label in named)


def _item_of(reasoner: EmbodiedReasoner, br: BenchRequest, config: BenchConfig) -> ERRecordItem:
    try:
        answered = _ask(
            reasoner,
            br,
            max_retries=config.run.max_retries,
            timeout_sec=config.run.timeout_sec,
        )
    except Exception as exc:
        error_class = error_class_of(exc)
        if error_class is None or run_must_stop(exc):
            raise
        return ERRecordItem.failed(
            item_id=br.item_id,
            error_class=error_class,
            request_sha256=_request_key(reasoner, br.request, br.schema),
            frames=br.frames,
        )
    if not _labels_ok(answered.value, br):
        return ERRecordItem.failed(
            item_id=br.item_id,
            error_class=ERErrorClass.invalid_output,
            request_sha256=answered.request_sha256,
            frames=br.frames,
            response_text=answered.response_text,
            usage=answered.usage,
            served_model_version=answered.served_model_version,
        )
    return ERRecordItem.ok(
        item_id=br.item_id,
        request_sha256=answered.request_sha256,
        response_text=answered.response_text,
        parsed=answered.value,
        frames=br.frames,
        usage=answered.usage,
        served_model_version=answered.served_model_version,
    )


class BenchRunner:
    """Runs a :class:`RunSpec` against one injected reasoner and one lake (module docs).

    ``spend_probe`` returns the ledger total in USD (the CLI wires the guard's ledger); with
    ``max_usd`` the runner stops BEFORE a request once the spend since the start of the run reached
    the limit (``RunReport.stopped == "max_usd"``). ``decoder_info`` (ffmpeg version and decode
    command, D-1) is copied into the plan file of the run directory.
    """

    def __init__(
        self,
        lake: LakePaths,
        reasoner: EmbodiedReasoner,
        source: BenchEpisodeSource,
        prompts: PromptSet,
        config: BenchConfig,
        *,
        t0_source: T0FrameSource | None = None,
        gt_config: GtConfig | None = None,
        spend_probe: Callable[[], float] | None = None,
        decoder_info: Mapping[str, str] | None = None,
    ) -> None:
        if reasoner.info.task not in BENCH_TASKS:
            raise ValueError(
                f"the bench needs a reasoner of task {sorted(BENCH_TASKS)}, got "
                f"{reasoner.info.task!r}"
            )
        self._lake = lake
        self._reasoner = reasoner
        self._source = source
        self._prompts = prompts
        self._config = config
        self._t0 = t0_source
        self._gt = load_gt_config() if gt_config is None else gt_config
        self._probe = spend_probe
        self._decoder = dict(decoder_info or {})

    @property
    def reasoner(self) -> EmbodiedReasoner:
        return self._reasoner

    @property
    def config(self) -> BenchConfig:
        return self._config

    def partition(self, spec: RunSpec) -> ERPartition:
        return bench_partition(self._reasoner.info, self._prompts, self._config, spec.options)

    # ------------------------------------------------------------------------- planning
    def pending_requests(
        self,
        spec: RunSpec,
        *,
        pairs: Sequence[CounterfactualPair] = (),
        retry_failed: bool = False,
    ) -> Iterator[BenchRequest]:
        """The requests of ``spec`` that have no record yet (episodes that cannot be planned are
        left out; nothing is sent or written). Used by the batch path."""
        pid = self.partition(spec).partition_id
        for eid in spec.episode_ids:
            existing = _existing_items(self._lake, eid, pid)
            try:
                episode = self._source.open(eid)
            except (FileNotFoundError, GroundTruthError, BenchError, RequestError):
                continue
            try:
                requests = _builder(episode, spec, self._prompts, self._config, self._gt).build()
            except (RequestError, FramesNotRendered):
                continue
            finally:
                episode.close()
            for br in requests:
                if not _is_recorded(existing, br.item_id, retry_failed):
                    yield br
        if not (spec.with_counterfactual and pairs and self._t0 is not None):
            return
        for pair in sorted(pairs, key=lambda p: p.family_id):
            host = _existing_items(self._lake, pair.host_episode_id, pid)
            if _is_recorded(host, f"erb-cf-v1/{pair.tag}", retry_failed):
                continue
            try:
                yield _cf_request(pair, self._t0, self._prompts, self._config, spec)
            except T0Unavailable:
                continue

    # ---------------------------------------------------------------------------- run
    def run(
        self,
        spec: RunSpec,
        *,
        run_dir: RunDir | None = None,
        sample: BenchSample | None = None,
        pairs: Sequence[CounterfactualPair] = (),
        retry_failed: bool = False,
        max_usd: float | None = None,
    ) -> RunReport:
        """Ask every pending request of ``spec`` and store each answer as it arrives.

        Resume: an episode with a ``done`` event AND a record is skipped without being opened;
        other episodes are planned again and every item that already has an ``ok`` record (or a
        failed one, unless ``retry_failed``) is skipped, so a killed run repeats nothing. A
        run-stopping error propagates after a ``run_stopped`` event; nothing is rewritten.
        """
        partition = self.partition(spec)
        pid = partition.partition_id
        if run_dir is not None:
            self._start(run_dir, spec, partition, sample, pairs)
        done: frozenset[str] = (
            frozenset()
            if run_dir is None or retry_failed
            else run_dir.done_episodes(pid, spec.wanted_digest())
        )
        baseline = self._probe() if self._probe is not None else None
        counters = _Counters()
        stopped: str | None = None
        n_done_before = n_finished = 0
        try:
            for eid in spec.episode_ids:
                if eid in done and read_er_record(self._lake, eid, pid) is not None:
                    n_done_before += 1
                    continue
                outcome = self._run_episode(
                    eid, spec, partition, counters, retry_failed, baseline, max_usd, run_dir
                )
                if outcome == "finished":
                    n_finished += 1
                elif outcome != "skipped":
                    stopped = outcome
                    break
            cf_done = 0
            cf_skipped: dict[str, int] = {}
            if stopped is None and spec.with_counterfactual and pairs:
                cf_done, stopped = self._run_pairs(
                    pairs,
                    spec,
                    partition,
                    counters,
                    cf_skipped,
                    retry_failed,
                    baseline,
                    max_usd,
                    run_dir,
                )
        except BaseException as exc:
            if run_dir is not None:
                run_dir.append_event(
                    {
                        "event": "run_stopped",
                        "spec": spec.name,
                        "partition_id": pid,
                        "error": type(exc).__name__,
                    }
                )
            raise
        if run_dir is not None:
            run_dir.append_event(
                {
                    "event": "run_end",
                    "spec": spec.name,
                    "partition_id": pid,
                    "stopped": stopped,
                    "n_called": counters.called,
                }
            )
        return RunReport(
            spec_name=spec.name,
            partition_id=pid,
            n_episodes=len(spec.episode_ids),
            n_episodes_done_before=n_done_before,
            n_episodes_finished=n_finished,
            n_called=counters.called,
            n_ok=counters.ok,
            n_failed=counters.failed,
            n_already_recorded=counters.recorded,
            skipped=dict(sorted(counters.skipped.items())),
            n_cf_pairs=len(pairs) if spec.with_counterfactual else 0,
            n_cf_done=cf_done,
            n_cf_skipped=dict(sorted(cf_skipped.items())),
            stopped=stopped,
        )

    def _start(
        self,
        run_dir: RunDir,
        spec: RunSpec,
        partition: ERPartition,
        sample: BenchSample | None,
        pairs: Sequence[CounterfactualPair],
    ) -> None:
        info = self._reasoner.info
        if sample is not None:
            run_dir.write_json("sample.json", sample.to_json())
        if spec.with_counterfactual and pairs:
            run_dir.write_json("cf_truth.json", _cf_truth_document(pairs))
        plan: dict[str, JsonValue] = {
            "schema": _SCHEMA_PLAN,
            "spec": spec.name,
            "partition_id": partition.partition_id,
            "provider": info.provider,
            "model": info.model,
            "revision": info.revision,
            "tier": info.tier.value,
            "task": info.task,
            "prompt_version": self._prompts.prompt_version,
            "bench_config_sha256": self._config.digest(),
            "prompts_sha256": self._prompts.digest(),
            "sample_sha256": None if sample is None else sample.digest(),
            "n_episodes": len(spec.episode_ids),
            "repeats": list(spec.repeats),
            "decoder": dict(sorted(self._decoder.items())),
        }
        run_dir.write_json(f"plan-{spec.name}.json", plan)
        run_dir.append_event(
            {"event": "run_start", "spec": spec.name, "partition_id": partition.partition_id}
        )

    def _over_budget(self, baseline: float | None, max_usd: float | None) -> bool:
        if max_usd is None or self._probe is None or baseline is None:
            return False
        return self._probe() - baseline >= max_usd

    def _run_episode(
        self,
        eid: str,
        spec: RunSpec,
        partition: ERPartition,
        counters: _Counters,
        retry_failed: bool,
        baseline: float | None,
        max_usd: float | None,
        run_dir: RunDir | None,
    ) -> str:
        """``finished``, ``skipped`` or the stop reason ``max_usd`` (errors propagate)."""
        pid = partition.partition_id
        try:
            episode = self._source.open(eid)
        except (FileNotFoundError, GroundTruthError, BenchError, RequestError) as exc:
            return self._skip(counters, run_dir, eid, _reason(exc))
        try:
            requests = _builder(episode, spec, self._prompts, self._config, self._gt).build()
        except (RequestError, FramesNotRendered) as exc:
            return self._skip(counters, run_dir, eid, _reason(exc))
        finally:
            episode.close()
        record = read_er_record(self._lake, eid, pid)
        existing = {} if record is None else {i.item_id: i for i in record.items}
        for br in requests:
            if _is_recorded(existing, br.item_id, retry_failed):
                counters.recorded += 1
                continue
            if self._over_budget(baseline, max_usd):
                return "max_usd"
            item = _item_of(self._reasoner, br, self._config)
            counters.note(item)
            existing[item.item_id] = item
            record = self._store(eid, partition, record, item)
        if run_dir is not None:
            run_dir.append_event(
                {
                    "event": "episode_done",
                    "episode_id": eid,
                    "partition_id": pid,
                    "spec": spec.name,
                    "wanted_digest": spec.wanted_digest(),
                }
            )
        return "finished"

    def _skip(self, counters: _Counters, run_dir: RunDir | None, eid: str, reason: str) -> str:
        counters.skipped[reason] = counters.skipped.get(reason, 0) + 1
        if run_dir is not None:
            run_dir.append_event({"event": "episode_skipped", "episode_id": eid, "reason": reason})
        return "skipped"

    def _store(
        self, eid: str, partition: ERPartition, old: ERRecord | None, item: ERRecordItem
    ) -> ERRecord:
        fresh = ERRecord(episode_id=eid, partition=partition, items=(item,))
        merged = fresh if old is None else _replace_item(old, item)
        write_er_record(self._lake, merged, partition_id=partition.partition_id, episode_id=eid)
        return merged

    def _run_pairs(
        self,
        pairs: Sequence[CounterfactualPair],
        spec: RunSpec,
        partition: ERPartition,
        counters: _Counters,
        skipped: dict[str, int],
        retry_failed: bool,
        baseline: float | None,
        max_usd: float | None,
        run_dir: RunDir | None,
    ) -> tuple[int, str | None]:
        if self._t0 is None:
            raise BenchError("counterfactual pairs need a t0_source")
        pid = partition.partition_id
        done = 0
        logged: frozenset[str] = frozenset() if run_dir is None else run_dir.done_pairs(pid)
        for pair in sorted(pairs, key=lambda p: p.family_id):
            item_id = f"erb-cf-v1/{pair.tag}"
            host = pair.host_episode_id
            record = read_er_record(self._lake, host, pid)
            existing = {} if record is None else {i.item_id: i for i in record.items}
            if _is_recorded(existing, item_id, retry_failed):
                counters.recorded += 1
                done += 1
                if run_dir is not None and pair.family_id not in logged:
                    run_dir.append_event(
                        {"event": "cf_done", "family_id": pair.family_id, "partition_id": pid}
                    )
                continue
            try:
                br = _cf_request(pair, self._t0, self._prompts, self._config, spec)
            except T0Unavailable as exc:
                skipped[exc.reason] = skipped.get(exc.reason, 0) + 1
                continue
            if self._over_budget(baseline, max_usd):
                return done, "max_usd"
            item = _item_of(self._reasoner, br, self._config)
            counters.note(item)
            self._store(host, partition, record, item)
            done += 1
            if run_dir is not None:
                run_dir.append_event(
                    {"event": "cf_done", "family_id": pair.family_id, "partition_id": pid}
                )
        return done, None


@dataclass
class _Counters:
    called: int = 0
    ok: int = 0
    failed: int = 0
    recorded: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: {})

    def note(self, item: ERRecordItem) -> None:
        self.called += 1
        self.ok += item.status == "ok"
        self.failed += item.status == "failed"


def _replace_item(old: ERRecord, item: ERRecordItem) -> ERRecord:
    """``old`` with ``item`` added, or replacing a failed item of the same id (a retry)."""
    fresh = ERRecord(episode_id=old.episode_id, partition=old.partition, items=(item,))
    return merge_items(old, fresh)


# ====================================================================================== batch
class BatchLike(Protocol):
    """The two methods of ``providers.gemini_batch.BatchRunner`` that the bench uses."""

    def estimate(self, items: Sequence[BatchItem]) -> BatchDryRun: ...

    def run(
        self, items: Sequence[BatchItem], *, max_polls: int | None = None
    ) -> BatchRunReport: ...


@dataclass(frozen=True, slots=True)
class BatchOutcome:
    """What :func:`submit_batch` did: the item count and the dry run or the run report."""

    n_items: int
    dry_run: BatchDryRun | None
    report: BatchRunReport | None


def collect_batch_items(
    runner: BenchRunner,
    spec: RunSpec,
    *,
    pairs: Sequence[CounterfactualPair] = (),
    retry_failed: bool = False,
) -> list[BatchItem]:
    """The pending requests of ``spec`` as ``gemini_batch.BatchItem`` objects (nothing is sent).

    Requests that already have a record are left out. Needs a reasoner with a ``build_request``
    method (``GeminiRobotics``); anything else raises :class:`BenchError`. The module
    ``providers.gemini_batch`` is imported here, not at module level.
    """
    from robosearch.providers.gemini_batch import BatchItem as _BatchItem

    raw_builder = getattr(runner.reasoner, "build_request", None)
    if not callable(raw_builder):
        raise BenchError("the reasoner has no build_request: it cannot run as a batch")
    builder = cast("Callable[[ERRequest, type[BaseModel]], GeminiRequest]", raw_builder)
    return [
        _BatchItem(request=builder(br.request, br.schema), schema=br.schema)
        for br in runner.pending_requests(spec, pairs=pairs, retry_failed=retry_failed)
    ]


def submit_batch(
    runner: BenchRunner,
    spec: RunSpec,
    batch: BatchLike,
    *,
    pairs: Sequence[CounterfactualPair] = (),
    dry_run_only: bool = True,
    max_polls: int | None = None,
    retry_failed: bool = False,
) -> BatchOutcome:
    """Hand the pending items of ``spec`` to ``batch`` (estimate only, by default).

    With ``dry_run_only`` (the default) only ``batch.estimate(items)`` is called. Otherwise
    ``batch.run(items)`` submits, waits and imports into the response cache; the lake records are
    written by running ``spec`` interactively afterwards (every request is then a cache hit and
    costs nothing, invariant 15). The batch layer owns reservations and the user's approval rule;
    this function does not bypass either.
    """
    if not runner.config.batch.enabled:
        raise BenchError("batch mode is disabled in bench.yaml")
    items = collect_batch_items(runner, spec, pairs=pairs, retry_failed=retry_failed)
    if dry_run_only:
        return BatchOutcome(len(items), batch.estimate(items), None)
    return BatchOutcome(len(items), None, batch.run(items, max_polls=max_polls))
