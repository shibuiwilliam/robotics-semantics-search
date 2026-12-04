"""Anomaly training-query augmentation (ADR-0019 D-6; task P4-14c).

L5 (``ltr``). Builds a NEW create-only Tier 1 version ``<base>-aug<hash8>`` that holds the base
queries and qrels unchanged plus new ``description`` queries of ``sensor_anomaly_debug``: English or
Japanese prose built from ground-truth facts of a seed segment (the outcome, one to three tokens of
its event signature narrated in words, optionally phase, robot, object shape). The label rule is
NOT touched: ``labels.yaml`` and ``tier1_rules`` are only read, and ``intent`` is built exactly as
for the other anomaly kinds (failure mode plus the full signature), so grading is identical.

Per query (``configs/ltr/augment.yaml``)::

    seed       stratified like the other anomaly kinds (robot x failure mode,
               ``queries._draw_seeds``), restricted to ONE split: 300 train-fold and 100 val-fold
               seeds, never a test-fold seed
    language   exactly ``p_ja`` of each split Japanese (the rest English), shuffled
    text       paraphrase pools of the YAML (they differ from the caption templates); no event
               query, no waveform, no parameter target and no filter this module adds
    accepted   iff the PRODUCTION router, with the profile forced to ``sensor_anomaly_debug``,
               returns a plan without an event query and with a ``text_to_text_emb`` vector;
               otherwise the text is drawn again (same seed segment and language) up to
               ``max_attempts`` times, then the query is skipped and counted. A filter the router
               derives from the text stays (production behaviour); it is counted, never added.

Determinism: one explicit ``np.random.Generator`` per split, ``default_rng([generator_seed,
split_index])`` (train 0, val 1); no global RNG, no clock.

Output (:func:`write_augmentation`, create-only): ``queries.jsonl`` = the base lines byte for byte
plus the new queries, merged in ``query_id`` order; ``qrels.parquet`` = the base rows plus the new
queries' positives under the unchanged label rule (a merged, re-sorted file, so its BYTES differ
from the base's while every base row is unchanged); ``manifest.json`` = the base manifest with the
new version, counts and files and an ``augmentation`` block that records the augment config hash,
the labels config hash, the router config hash (and the glossary hash), the base version and its
manifest hash and the acceptance statistics. The version name is a function of those hashes. An
existing directory of that name is refused (nothing is overwritten). The base's leakage report is
not copied (it describes the base queries only).

CLI (read only with ``--dry-run``; no model is loaded, no network)::

    uv run --no-sync python -m robosearch.ltr._labels.augment --base-version <base> [--dry-run]

Layering: imports L1 and L5 siblings plus the query router (L4, allowed from L5); never ``api``.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import importlib
import json
import os
import re
import shutil
import string
import sys
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Protocol, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    field_validator,
    model_validator,
)

from robosearch.ltr._export.fsio import fsync_dir, write_durable
from robosearch.ltr._labels.queries import (
    LabeledQuery,
    QueryIntent,
    _combine,  # pyright: ignore[reportPrivateUsage]
    _draw_seeds,  # pyright: ignore[reportPrivateUsage]
    _family,  # pyright: ignore[reportPrivateUsage]
    _has_token,  # pyright: ignore[reportPrivateUsage]
    _split_of,  # pyright: ignore[reportPrivateUsage]
    _strata,  # pyright: ignore[reportPrivateUsage]
    _subsequence_indices,  # pyright: ignore[reportPrivateUsage]
)
from robosearch.ltr._labels.tier1_config import (
    Tier1Config,
    load_tier1_config,
)
from robosearch.ltr._labels.tier1_config import (
    config_sha256 as labels_config_sha256,
)
from robosearch.ltr._labels.tier1_qrels import (
    MANIFEST_FILE,
    QRELS_FILE,
    QUERIES_FILE,
    build_tier1_qrels,
)
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.schemas import (
    FailureMode,
    ParsedSearchPlan,
    PhaseLabel,
    PhysicsEventType,
    QueryVectorKey,
    RankingProfile,
)
from robosearch.search.query_router import QueryRouter, RouterDiagnostics, default_router
from robosearch.settings import Settings, get_settings

__all__ = [
    "AUGMENT_GENERATOR_VERSION",
    "AugmentConfig",
    "AugmentConfigError",
    "AugmentError",
    "AugmentExistsError",
    "AugmentPlan",
    "DescriptionResult",
    "DescriptionStats",
    "LanguagePools",
    "VersionNameError",
    "augment_config_sha256",
    "augmentation_hash",
    "augmented_version",
    "default_augment_config_path",
    "generate_description_queries",
    "glossary_sha256",
    "load_augment_config",
    "main",
    "plan_augmentation",
    "router_config_sha256",
    "validate_version_name",
    "write_augmentation",
]

AUGMENT_GENERATOR_VERSION: Final[int] = 1
"""Bump when the sampling or composition code of this module changes in a way the YAML cannot
express; it enters the version hash."""

AUGMENT_FILE: Final[str] = "augment.yaml"
MANIFEST_SCHEMA: Final[str] = "robosearch-tier1-augmentation-v1"
Lang = Literal["en", "ja"]
_SPLITS: Final[tuple[Literal["train", "val"], ...]] = ("train", "val")
_NAME: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_FLOATING: Final[frozenset[str]] = frozenset(
    {"latest", "newest", "current", "default", "head", "last", "newest-version"}
)
_FRAME_REQUIRED: Final[frozenset[str]] = frozenset({"outcome", "signature_part"})
_FRAME_ALLOWED: Final[frozenset[str]] = _FRAME_REQUIRED | {
    "robot_part",
    "object_part",
    "phase_part",
}
_WS: Final = re.compile(r"\s+")


class AugmentConfigError(ValueError):
    """``augment.yaml`` is missing, unparsable or inconsistent."""


class AugmentError(ValueError):
    """The augmentation cannot be planned or written (messages carry no filesystem paths)."""


class VersionNameError(AugmentError):
    """A version name is empty, floating, wildcard or path-like."""


class AugmentExistsError(AugmentError, FileExistsError):
    """The target version directory already exists (versions are create-only)."""


def validate_version_name(name: str, *, what: str = "version") -> str:
    """``name`` when it can name ONE version directory; floating names are refused."""
    if not name or not name.strip():
        raise VersionNameError(f"{what} is empty: pin an explicit version name")
    if name.strip().lower() in _FLOATING:
        raise VersionNameError(f"{what} {name!r} is a floating name: pin an explicit version name")
    if _NAME.fullmatch(name) is None:
        raise VersionNameError(
            f"{what} {name!r} is not a plain version name (letters, digits, '.', '_', '-' only)"
        )
    return name


# ----------------------------------------------------------------------------------- config
class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _fields(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def _pool_dict(
    value: dict[str, tuple[str, ...]], required: set[str], what: str
) -> dict[str, tuple[str, ...]]:
    missing = required - set(value)
    if missing:
        raise ValueError(f"{what}: missing {sorted(missing)}")
    for key, options in value.items():
        if not options or any(not o.strip() for o in options):
            raise ValueError(f"{what}.{key}: needs at least one non-blank option")
    return value


class LanguagePools(_Frozen):
    """Frames, slot templates and value pools of one language (see ``augment.yaml``)."""

    frames: tuple[str, ...] = Field(min_length=1)
    robot_parts: tuple[str, ...] = Field(min_length=1)
    object_parts: tuple[str, ...] = Field(min_length=1)
    signature_parts: tuple[str, ...] = Field(min_length=1)
    signature_joins: tuple[str, ...] = Field(min_length=1)
    phase_parts: tuple[str, ...] = Field(min_length=1)
    robots: dict[str, tuple[str, ...]]
    objects: dict[str, tuple[str, ...]]
    outcomes: dict[str, tuple[str, ...]]
    phases: dict[str, tuple[str, ...]]
    narration: dict[str, tuple[str, ...]]

    @model_validator(mode="after")
    def _check(self) -> LanguagePools:
        for frame in self.frames:
            got = _fields(frame)
            if not got >= _FRAME_REQUIRED or not got <= _FRAME_ALLOWED:
                raise ValueError(
                    f"frame {frame!r}: needs {sorted(_FRAME_REQUIRED)}, allows "
                    f"{sorted(_FRAME_ALLOWED)}"
                )
        for name, slot, templates in (
            ("robot_parts", "robot", self.robot_parts),
            ("object_parts", "object", self.object_parts),
            ("signature_parts", "signature", self.signature_parts),
            ("phase_parts", "phase", self.phase_parts),
        ):
            for tpl in templates:
                if _fields(tpl) != {slot}:
                    raise ValueError(f"{name}: {tpl!r} must contain exactly the slot {{{slot}}}")
        _pool_dict(self.robots, {"franka", "ur5e"}, "robots")
        _pool_dict(self.objects, {"cylinder", "box"}, "objects")
        _pool_dict(self.outcomes, {m.value for m in FailureMode}, "outcomes")
        _pool_dict(self.phases, {p.value for p in PhaseLabel}, "phases")
        _pool_dict(self.narration, {t.value for t in PhysicsEventType}, "narration")
        return self


class VolumeConfig(_Frozen):
    train: int = Field(ge=0)
    val: int = Field(ge=0)


class AugmentConfig(_Frozen):
    """Every knob of the augmentation (``configs/ltr/augment.yaml``)."""

    version: Literal[1]
    corpus: str = Field(min_length=1)
    labels_root: str = Field(min_length=1)
    profile: RankingProfile
    kind: Literal["description"]
    generator_seed: int = Field(ge=0)
    volume: VolumeConfig
    p_ja: FiniteFloat = Field(ge=0.0, le=1.0)
    max_attempts: int = Field(ge=1, le=1000)
    signature_tokens: tuple[int, int]
    p_phase: FiniteFloat = Field(ge=0.0, le=1.0)
    p_robot: FiniteFloat = Field(ge=0.0, le=1.0)
    p_object: FiniteFloat = Field(ge=0.0, le=1.0)
    languages: dict[Lang, LanguagePools]

    @field_validator("profile")
    @classmethod
    def _anomaly_only(cls, v: RankingProfile) -> RankingProfile:
        if v is not RankingProfile.sensor_anomaly_debug:
            raise ValueError("only sensor_anomaly_debug is augmented (ADR-0019 D-6)")
        return v

    @field_validator("signature_tokens")
    @classmethod
    def _range(cls, v: tuple[int, int]) -> tuple[int, int]:
        if not 1 <= v[0] <= v[1]:
            raise ValueError("signature_tokens must be (low, high) with 1 <= low <= high")
        return v

    @model_validator(mode="after")
    def _both_languages(self) -> AugmentConfig:
        if set(self.languages) != {"en", "ja"}:
            raise ValueError("languages needs exactly en and ja")
        return self


def default_augment_config_path() -> Path:
    """``configs/ltr/augment.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / AUGMENT_FILE
        if candidate.is_file():
            return candidate
    raise AugmentConfigError(f"configs/ltr/{AUGMENT_FILE} not found above this module")


def load_augment_config(path: Path | str | None = None) -> AugmentConfig:
    """Parse and validate the augmentation configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_augment_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise AugmentConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return AugmentConfig.model_validate(raw)
    except ValidationError as exc:
        raise AugmentConfigError(f"{target.name} is invalid: {exc}") from exc


def _canonical_json(payload: object) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def augment_config_sha256(cfg: AugmentConfig) -> str:
    """sha256 of the canonical JSON of the parsed configuration (pools included)."""
    return _sha(_canonical_json(cfg.model_dump(mode="json")))


def router_config_sha256(router: QueryRouter) -> str:
    """sha256 of the canonical JSON of the router's parsed ``router.yaml``."""
    return _sha(_canonical_json(router.config.model_dump(mode="json")))


def glossary_sha256(router: QueryRouter) -> str:
    """sha256 of the canonical JSON of the router's parsed JA->EN glossary."""
    return _sha(_canonical_json(router.glossary.model_dump(mode="json")))


def augmentation_hash(
    *,
    base_version: str,
    base_manifest_sha256: str,
    augment_config_sha256: str,
    labels_config_sha256: str,
    router_config_sha256: str,
    glossary_sha256: str,
    corpus_fingerprint: str,
) -> str:
    """The identity of an augmentation: everything its content is a function of."""
    return _sha(
        _canonical_json(
            {
                "generator": AUGMENT_GENERATOR_VERSION,
                "base_version": base_version,
                "base_manifest_sha256": base_manifest_sha256,
                "augment_config_sha256": augment_config_sha256,
                "labels_config_sha256": labels_config_sha256,
                "router_config_sha256": router_config_sha256,
                "glossary_sha256": glossary_sha256,
                "corpus_fingerprint": corpus_fingerprint,
            }
        )
    )


def augmented_version(base_version: str, digest: str) -> str:
    """``<base>-aug<hash8>``."""
    return f"{base_version}-aug{digest[:8]}"


# -------------------------------------------------------------------------------- generator
class RouterLike(Protocol):
    """The part of ``QueryRouter`` the acceptance test uses."""

    def route_with_diagnostics(
        self, text: str, *, waveform: Any | None = None
    ) -> tuple[ParsedSearchPlan, RouterDiagnostics]: ...


@dataclass(frozen=True, slots=True)
class DescriptionStats:
    """Counts of one generation run (all keys present, also when zero)."""

    requested: dict[str, int]
    accepted: dict[str, int]
    skipped: dict[str, int]
    unseeded: dict[str, int]
    languages: dict[str, dict[str, int]]
    attempts_histogram: dict[int, int]
    rejections: dict[str, int]
    router_filters_kept: int

    def to_json(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "accepted_by_split": self.accepted,
            "skipped": self.skipped,
            "unseeded": self.unseeded,
            "languages": self.languages,
            "attempts_histogram": {str(k): v for k, v in sorted(self.attempts_histogram.items())},
            "rejections": dict(sorted(self.rejections.items())),
            "router_filters_kept": self.router_filters_kept,
        }


@dataclass(frozen=True, slots=True)
class DescriptionResult:
    """The accepted queries (train first, then val) and the run's counts."""

    queries: tuple[LabeledQuery, ...]
    stats: DescriptionStats


def _pick[T](rng: np.random.Generator, options: Sequence[T]) -> T:
    return options[int(rng.integers(len(options)))]


def _robot_key(model: str | None) -> str | None:
    low = (model or "").lower()
    if "franka" in low or "panda" in low:
        return "franka"
    if "ur5e" in low:
        return "ur5e"
    return None


def _render(
    rng: np.random.Generator,
    pools: LanguagePools,
    cfg: AugmentConfig,
    *,
    failure_mode: str,
    signature: Sequence[str],
    phase: str | None,
    robot_model: str | None,
    object_shape: str | None,
) -> str:
    """One description (fixed draw order; see the module docstring)."""
    lo, hi = cfg.signature_tokens
    k = (
        int(rng.integers(lo, min(hi, len(signature)) + 1))
        if len(signature) >= lo
        else len(signature)
    )
    tokens = [signature[i] for i in _subsequence_indices(rng, len(signature), k)]
    use_robot = bool(rng.random() < cfg.p_robot)
    use_object = bool(rng.random() < cfg.p_object)
    use_phase = bool(rng.random() < cfg.p_phase)
    frame = _pick(rng, pools.frames)
    words = [_pick(rng, pools.narration[t]) for t in tokens]
    narrated = words[0]
    for nxt in words[1:]:
        narrated += _pick(rng, pools.signature_joins) + nxt
    robot_key = _robot_key(robot_model)
    robot_part = (
        _pick(rng, pools.robot_parts).format(robot=_pick(rng, pools.robots[robot_key]))
        if use_robot and robot_key is not None
        else ""
    )
    object_part = (
        _pick(rng, pools.object_parts).format(object=_pick(rng, pools.objects[object_shape]))
        if use_object and object_shape in pools.objects
        else ""
    )
    phase_part = (
        _pick(rng, pools.phase_parts).format(phase=_pick(rng, pools.phases[phase]))
        if use_phase and phase in pools.phases
        else ""
    )
    outcome_pool = pools.outcomes.get(failure_mode)
    if outcome_pool is None:
        raise AugmentError(f"no outcome wording for failure mode {failure_mode!r}")
    text = frame.format(
        robot_part=robot_part,
        object_part=object_part,
        outcome=_pick(rng, outcome_pool),
        signature_part=_pick(rng, pools.signature_parts).format(signature=narrated),
        phase_part=phase_part,
    )
    return _WS.sub(" ", text).strip()


def _rejection(plan: ParsedSearchPlan) -> str | None:
    """Why the production router's plan is not acceptable (None = accepted)."""
    if plan.event_query is not None:
        return "event_query"
    if not any(v.key is QueryVectorKey.text_to_text_emb for v in plan.vector_queries):
        return "no_text_vector"
    return None


def _language_plan(rng: np.random.Generator, n: int, p_ja: float) -> list[Lang]:
    n_ja = int(n * p_ja)
    order = rng.permutation(n)
    return ["ja" if int(order[i]) < n_ja else "en" for i in range(n)]


def generate_description_queries(
    table: SegmentTable,
    tier1_cfg: Tier1Config,
    cfg: AugmentConfig,
    router: RouterLike,
    *,
    first_ordinal: int = 0,
) -> DescriptionResult:
    """The ``description`` queries of ``cfg`` on ``table`` (deterministic in the arguments).

    Seeds are drawn as for the other anomaly kinds (eligible: the segment has an anomaly token and
    a known failure mode; strata: robot x failure mode; unused rows first), once per split from the
    segments of that split only. ``first_ordinal`` numbers the queries from there (callers pass the
    base's next ordinal so a pilot ``--limit-per-profile`` still takes the base queries first).
    """
    qc = tier1_cfg.queries.sensor_anomaly_debug
    eligible = _has_token(table, tier1_cfg.anomaly_tokens) & (table.failure_mode.codes >= 0)
    keys = _combine(table.robot_model.codes, table.failure_mode.codes)
    seg_split = table.split_of_segments(tier1_cfg.splits.n_folds, tier1_cfg.splits.seed)
    out: list[LabeledQuery] = []
    requested: dict[str, int] = {}
    accepted: dict[str, int] = {}
    skipped: dict[str, int] = {}
    unseeded: dict[str, int] = {}
    languages: dict[str, dict[str, int]] = {}
    histogram: Counter[int] = Counter()
    rejections: Counter[str] = Counter()
    filters_kept = 0
    ordinal = first_ordinal
    for split_index, split in enumerate(_SPLITS):
        n = cfg.volume.train if split == "train" else cfg.volume.val
        rng = np.random.default_rng([cfg.generator_seed, split_index])
        mask: NDArray[np.bool_] = eligible & (seg_split == split)
        seeds = _draw_seeds(rng, _strata(keys, mask), np.ones(table.n_segments), n)
        langs = _language_plan(rng, len(seeds), cfg.p_ja)
        requested[split] = n
        accepted[split] = skipped[split] = 0
        unseeded[split] = n - len(seeds)
        languages[split] = {"en": 0, "ja": 0}
        for row, lang in zip(seeds, langs, strict=True):
            facts = table.facts(row)
            signature = facts.event_tokens[: qc.max_signature_len]
            found: tuple[str, ParsedSearchPlan, int] | None = None
            for attempt in range(1, cfg.max_attempts + 1):
                text = _render(
                    rng,
                    cfg.languages[lang],
                    cfg,
                    failure_mode=facts.failure_mode or "",
                    signature=signature,
                    phase=facts.phase,
                    robot_model=facts.robot_model,
                    object_shape=facts.object_shape,
                )
                plan, _ = router.route_with_diagnostics(text)
                plan = plan.model_copy(update={"ranking_profile": cfg.profile})
                reason = _rejection(plan)
                if reason is None:
                    found = (text, plan, attempt)
                    break
                rejections[reason] += 1
            if found is None:
                skipped[split] += 1
                continue
            text, plan, attempt = found
            histogram[attempt] += 1
            filters_kept += 1 if plan.hard_filters else 0
            accepted[split] += 1
            languages[split][lang] += 1
            q_split, fold = _split_of(table, tier1_cfg, row)
            out.append(
                LabeledQuery.build(
                    profile=cfg.profile,
                    kind=cfg.kind,
                    intent=QueryIntent(failure_mode=facts.failure_mode, event_tokens=signature),
                    seed_episode_id=facts.episode_id,
                    seed_segment_id=str(table.segment_ids[row]),
                    split=q_split,
                    fold=fold,
                    ordinal=ordinal,
                    lang=lang,
                    text=text,
                    family_key=_family(facts),
                )
            )
            ordinal += 1
    stats = DescriptionStats(
        requested=requested,
        accepted=accepted,
        skipped=skipped,
        unseeded=unseeded,
        languages=languages,
        attempts_histogram=dict(histogram),
        rejections=dict(rejections),
        router_filters_kept=filters_kept,
    )
    return DescriptionResult(queries=tuple(out), stats=stats)


# -------------------------------------------------------------------------- version and files
@dataclass(frozen=True, eq=False)
class AugmentPlan:
    """A planned augmented version; ``files`` is empty for a plan made without materialising."""

    version: str
    corpus: str
    base_version: str
    queries: tuple[LabeledQuery, ...]
    stats: DescriptionStats
    manifest: dict[str, Any]
    files: Mapping[str, bytes] = field(default_factory=lambda: {})

    @property
    def materialized(self) -> bool:
        return bool(self.files)


def _line(query: LabeledQuery) -> bytes:
    return _canonical_json(query.model_dump(mode="json")).encode("utf-8") + b"\n"


def _query_id_of(line: bytes) -> str:
    return str(cast("dict[str, Any]", json.loads(line))["query_id"])


def _merge_parquet(
    base: bytes,
    query_ids: NDArray[np.str_],
    segment_ids: NDArray[np.str_],
    grades: NDArray[np.int8],
) -> bytes:
    """Base rows plus the new rows, sorted by (query_id, segment_id); done in pyarrow."""
    pa: Any = importlib.import_module("pyarrow")
    pq: Any = importlib.import_module("pyarrow.parquet")
    old: Any = pq.read_table(pa.BufferReader(base))
    new: Any = pa.table(
        {
            "query_id": pa.array(query_ids.tolist(), type=pa.string()),
            "segment_id": pa.array(segment_ids.tolist(), type=pa.string()),
            "grade": pa.array(grades, type=pa.int8()),
        }
    )
    merged: Any = pa.concat_tables([old, new]).sort_by(
        [("query_id", "ascending"), ("segment_id", "ascending")]
    )
    sink: Any = pa.BufferOutputStream()
    pq.write_table(merged, sink, compression="zstd", version="2.6")
    return bytes(sink.getvalue().to_pybytes())


def plan_augmentation(
    base_dir: Path,
    table: SegmentTable,
    tier1_cfg: Tier1Config,
    cfg: AugmentConfig,
    router: QueryRouter,
    *,
    materialize: bool = True,
) -> AugmentPlan:
    """Plan the augmented version of the Tier 1 directory ``base_dir`` (writes nothing).

    ``materialize=False`` (dry run) skips ``qrels.parquet`` of the base (neither read nor merged):
    queries, acceptance, counts, hashes and the version name are the same as in a real run.
    Refuses a base made under another label configuration or another corpus state, a base that
    is itself augmented, and a corpus other than ``cfg.corpus``.
    """
    manifest_file = base_dir / MANIFEST_FILE
    if not manifest_file.is_file():
        raise AugmentError("the base Tier 1 version does not exist under the labels root")
    manifest_blob = manifest_file.read_bytes()
    base_manifest = cast("dict[str, Any]", json.loads(manifest_blob))
    base_version = str(base_manifest["version"])
    if base_version != base_dir.name:
        raise AugmentError(f"the base manifest names version {base_version!r}, not its directory")
    if "augmentation" in base_manifest:
        raise AugmentError("the base version is itself an augmentation; use its base")
    if str(base_manifest["corpus"]) != cfg.corpus or table.corpus != cfg.corpus:
        raise AugmentError(f"the base version and the table must belong to corpus {cfg.corpus!r}")
    if str(base_manifest["config_sha256"]) != labels_config_sha256(tier1_cfg):
        raise AugmentError(
            "the label configuration (labels.yaml) differs from the one the base version was "
            "made with; the label rule must stay unchanged"
        )
    if str(base_manifest["corpus_fingerprint"]) != table.fingerprint:
        raise AugmentError("the corpus fingerprint of the table differs from the base version's")

    queries_blob = (base_dir / QUERIES_FILE).read_bytes()
    base_meta = cast("dict[str, dict[str, Any]]", base_manifest["files"])
    if hashlib.sha256(queries_blob).hexdigest() != base_meta[QUERIES_FILE]["sha256"]:
        raise AugmentError(f"sha256 mismatch for {QUERIES_FILE} of the base version")
    base_lines = [ln for ln in queries_blob.splitlines() if ln]
    sa = RankingProfile.sensor_anomaly_debug.value
    first_ordinal = (
        max(
            (
                int(cast("dict[str, Any]", json.loads(ln))["ordinal"])
                for ln in base_lines
                if cast("dict[str, Any]", json.loads(ln))["profile"] == sa
            ),
            default=-1,
        )
        + 1
    )

    result = generate_description_queries(
        table, tier1_cfg, cfg, router, first_ordinal=first_ordinal
    )
    if not result.queries:
        raise AugmentError("no description query was accepted; nothing to augment")
    new_qrels = build_tier1_qrels(table, result.queries, tier1_cfg, seed=int(base_manifest["seed"]))
    base_ids = {_query_id_of(ln) for ln in base_lines}
    if any(q.query_id in base_ids for q in result.queries):
        raise AugmentError("a generated query id collides with a base query")

    digest = augmentation_hash(
        base_version=base_version,
        base_manifest_sha256=hashlib.sha256(manifest_blob).hexdigest(),
        augment_config_sha256=augment_config_sha256(cfg),
        labels_config_sha256=labels_config_sha256(tier1_cfg),
        router_config_sha256=router_config_sha256(router),
        glossary_sha256=glossary_sha256(router),
        corpus_fingerprint=table.fingerprint,
    )
    version = augmented_version(base_version, digest)

    merged_lines = sorted(
        [*base_lines, *(_line(q).rstrip(b"\n") for q in result.queries)], key=_query_id_of
    )
    new_queries_blob = b"".join(ln + b"\n" for ln in merged_lines)
    manifest = _patched_manifest(
        base_manifest,
        version=version,
        digest=digest,
        base_manifest_sha256=hashlib.sha256(manifest_blob).hexdigest(),
        cfg=cfg,
        tier1_cfg=tier1_cfg,
        router=router,
        result=result,
        new_pairs={p: new_qrels.stats[p] for p in new_qrels.stats},
        new_positive_rows=int(new_qrels.grades.shape[0]),
        queries_blob=new_queries_blob,
        first_ordinal=first_ordinal,
    )
    files: dict[str, bytes] = {}
    if materialize:
        base_parquet = (base_dir / QRELS_FILE).read_bytes()
        if hashlib.sha256(base_parquet).hexdigest() != base_meta[QRELS_FILE]["sha256"]:
            raise AugmentError(f"sha256 mismatch for {QRELS_FILE} of the base version")
        parquet = _merge_parquet(
            base_parquet, new_qrels.query_ids, new_qrels.segment_ids, new_qrels.grades
        )
        manifest["files"][QRELS_FILE] = {
            "sha256": hashlib.sha256(parquet).hexdigest(),
            "bytes": len(parquet),
        }
        files = {
            QRELS_FILE: parquet,
            QUERIES_FILE: new_queries_blob,
            MANIFEST_FILE: _canonical_json(manifest).encode("utf-8") + b"\n",
        }
    return AugmentPlan(
        version=version,
        corpus=cfg.corpus,
        base_version=base_version,
        queries=result.queries,
        stats=result.stats,
        manifest=manifest,
        files=files,
    )


def _patched_manifest(
    base: dict[str, Any],
    *,
    version: str,
    digest: str,
    base_manifest_sha256: str,
    cfg: AugmentConfig,
    tier1_cfg: Tier1Config,
    router: QueryRouter,
    result: DescriptionResult,
    new_pairs: Mapping[str, Any],
    new_positive_rows: int,
    queries_blob: bytes,
    first_ordinal: int,
) -> dict[str, Any]:
    """The base manifest with the new version, counts, queries file and the augmentation block."""
    manifest = cast("dict[str, Any]", json.loads(json.dumps(base)))
    manifest["version"] = version
    counts = cast("dict[str, Any]", manifest["counts"])
    counts["n_queries"] = int(counts["n_queries"]) + len(result.queries)
    counts["n_positives"] = int(counts["n_positives"]) + new_positive_rows
    sa = cast("dict[str, Any]", counts["per_profile"])[RankingProfile.sensor_anomaly_debug.value]
    added = new_pairs[RankingProfile.sensor_anomaly_debug.value]
    sa["queries"] = int(sa["queries"]) + int(added.n_queries)
    sa["pairs"] = int(sa["pairs"]) + int(added.pairs)
    sa["positives"] = int(sa["positives"]) + int(added.positives)
    grades = cast("dict[str, int]", sa["grade_counts"])
    for g, c in added.grade_counts.items():
        grades[str(g)] = int(grades[str(g)]) + int(c)
    manifest["files"][QUERIES_FILE] = {
        "sha256": hashlib.sha256(queries_blob).hexdigest(),
        "bytes": len(queries_blob),
    }
    manifest["augmentation"] = {
        "schema": MANIFEST_SCHEMA,
        "generator_version": AUGMENT_GENERATOR_VERSION,
        "version_hash": digest,
        "base_version": base["version"],
        "base_manifest_sha256": base_manifest_sha256,
        "kind": cfg.kind,
        "profile": cfg.profile.value,
        "generator_seed": cfg.generator_seed,
        "first_ordinal": first_ordinal,
        "labels_config_sha256": labels_config_sha256(tier1_cfg),
        "augment_config_sha256": augment_config_sha256(cfg),
        "router_config_sha256": router_config_sha256(router),
        "glossary_sha256": glossary_sha256(router),
        "volume": {"train": cfg.volume.train, "val": cfg.volume.val},
        "counts": {
            "accepted": len(result.queries),
            **result.stats.to_json(),
        },
        "new_query_ids": [q.query_id for q in result.queries],
        "notes": "base queries and qrels rows unchanged; the base leakage report is not copied",
    }
    return manifest


def _write_file(path: Path, data: bytes) -> None:
    """Create ``path`` (must not exist), write ``data`` and fsync it."""
    write_durable(path, data)


def write_augmentation(plan: AugmentPlan, root: Path) -> Path:
    """Write ``root/<corpus>/<version>/`` (create-only, atomically) and return the directory.

    An existing directory (complete or not) is refused with :class:`AugmentExistsError`; nothing is
    overwritten or deleted. As the exporter and the null ensemble do, the three files are written
    and fsynced into a hidden temporary sibling (``.<version>.tmp-<id>``) that is renamed once to
    the final name, so a reader never sees a partial version; on any failure the temporary
    directory is removed. A non-empty directory created at the final name in the meantime is never
    replaced (the rename fails and :class:`AugmentExistsError` is raised). The version name and the
    file bytes are exactly the plan's (unchanged by how they are written).
    """
    if not plan.materialized:
        raise AugmentError("the plan was made without materialising (dry run); nothing to write")
    target = Path(root) / plan.corpus / plan.version

    def exists_error() -> AugmentExistsError:
        return AugmentExistsError(
            f"Tier 1 version {plan.corpus}/{plan.version} already exists; versions are create-only"
        )

    if os.path.lexists(target):
        raise exists_error()
    parent = target.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".{target.name}.tmp-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()
    try:
        for name in (QRELS_FILE, QUERIES_FILE, MANIFEST_FILE):
            _write_file(tmp / name, plan.files[name])
        fsync_dir(tmp)
        try:
            os.rename(tmp, target)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY) or os.path.lexists(target):
                raise exists_error() from exc
            raise
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    with contextlib.suppress(OSError):
        fsync_dir(parent)
    return target


# ------------------------------------------------------------------------------------ CLI
def _print_plan(plan: AugmentPlan, *, dry_run: bool) -> None:
    a = cast("dict[str, Any]", plan.manifest["augmentation"])
    c = cast("dict[str, Any]", a["counts"])
    print(("dry run: nothing written. " if dry_run else "") + f"version: {plan.version}")
    print(f"base: {plan.base_version}")
    print(f"accepted: {c['accepted']} (requested {c['requested']}, skipped {c['skipped']})")
    print(f"unseeded: {c['unseeded']} languages: {json.dumps(c['languages'], sort_keys=True)}")
    print(f"attempts: {json.dumps(c['attempts_histogram'], sort_keys=True)}")
    print(f"rejections: {json.dumps(c['rejections'], sort_keys=True)}")
    print(f"router filters kept: {c['router_filters_kept']}")
    for key in ("labels_config_sha256", "augment_config_sha256", "router_config_sha256"):
        print(f"{key}: {a[key]}")
    for q in plan.queries[:3]:
        print(f"  e.g. [{q.split}/{q.lang}] {q.text}")


def main(
    argv: Sequence[str] | None = None,
    *,
    settings: Settings | None = None,
    table: SegmentTable | None = None,
    router: QueryRouter | None = None,
) -> int:
    """``python -m robosearch.ltr._labels.augment --base-version V [--dry-run]``.

    ``--base-version`` is required and must name an existing version (floating names are refused,
    exit 2). ``--dry-run`` reads the base and the corpus and writes nowhere. ``settings`` /
    ``table`` / ``router`` are injection points for tests.
    """
    parser = argparse.ArgumentParser(prog="robosearch.ltr._labels.augment")
    parser.add_argument("--config", type=Path, default=None, help="augment.yaml override")
    parser.add_argument(
        "--base-version", required=True, help="the EXISTING base Tier 1 version (explicit)"
    )
    parser.add_argument("--dry-run", action="store_true", help="plan and print; write nothing")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        cfg = load_augment_config(args.config)
        validate_version_name(args.base_version, what="base version")
        settings = settings or get_settings()
        tier1_cfg = load_tier1_config()
        if table is None:
            from robosearch.ltr._labels.tier1_table import load_corpus_table
            from robosearch.storage.lake_paths import LakePaths

            base_probe = settings.data_dir / cfg.labels_root / cfg.corpus / args.base_version
            if not (base_probe / MANIFEST_FILE).is_file():
                raise AugmentError("the base Tier 1 version does not exist under the labels root")
            table = load_corpus_table(
                LakePaths.from_settings(settings),
                cfg.corpus,
                phase_min_overlap_frac=tier1_cfg.phase_min_overlap_frac,
            )
        labels_root = settings.data_dir / cfg.labels_root
        plan = plan_augmentation(
            labels_root / cfg.corpus / args.base_version,
            table,
            tier1_cfg,
            cfg,
            router or default_router(),
            materialize=not args.dry_run,
        )
        _print_plan(plan, dry_run=args.dry_run)
        if not args.dry_run:
            write_augmentation(plan, labels_root)
            print(f"written: {plan.corpus}/{plan.version}")
    except (AugmentError, AugmentConfigError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
