"""Evaluation harness of the media-query path, collection side (ADR-0023 D-11 "Evaluation
(P7-D3)", task P7-D3a).

The paid evaluation of ``POST /v1/search/media`` asks ER to read ONE rendered keyframe per sampled
episode and compares the reading with the physics ground truth of the source episode. This module
is the L6 side that the CLI (``robosearch er media-eval run|e2e|report``, ``cli_er.py``) drives; the
numbers are computed by :mod:`robosearch.api.media_eval_report`. Pieces:

* **Sample** (:func:`draw_media_sample`): a seeded, balanced draw of rendered episodes over four
  stratum dimensions (scenario, shape, robot, outcome) with ``SeedSequence(7001, spawn_key=(13,))``
  (tag 13 is the next free tag after the D-4 list, the agent tags 10 and 11 and the caption pilot
  12; the tag is recorded in the sample file). Equal allocation per value of each dimension, so the
  strata are readable; the overall figures of the report are therefore UNWEIGHTED over this design.
* **Request** (:func:`build_media_request`): exactly the request ``MediaQueryService`` builds for an
  uploaded image (same prompt texts, one frame labelled ``F00``, ``t_sec`` 0, camera label
  ``upload``). The request holds NO episode id, no parameter and no stored time: the held-out
  knowledge of the source episode never reaches ER (a test records every request and asserts it).
* **Keyframe** (:class:`LakeKeyframeSource`): the stored ``third_person_cam`` frame nearest to a
  fraction of the episode (default the middle), found through the persisted
  ``frame_timestamps_sec`` (invariant 2) and PNG-encoded; the same image goes through the real
  decoder of the route (:class:`~robosearch.search.media_query.FfmpegMediaDecoder`).
* **Parse run** (:func:`run_media_parse`): one request per pending episode, stored as an
  :class:`~robosearch.schemas.er.ERRecord` item ``media-parse-v1/mid`` of the partition
  :func:`media_partition` under ``episodes/<id>/er/`` (invariant 15: provider, model id, prompt
  version, options hash, request hash; no timestamps), atomic per episode, so a killed run resumes
  at the first episode without a record. Latencies go to the run directory (local operational
  file), never into the lake record.
* **End to end** (:func:`run_end_to_end`): the stored parse is replayed through the REAL
  :class:`~robosearch.search.media_query.MediaQueryService` (decode, embed, plan, search) under the
  current trust policy and under hypothetical ones; nothing is paid (a replay parser stands for ER).
* **Oracle** (:func:`media_oracle`): the ground-truth answer of the ER mock (a perfect reader), for
  the free ``--mock`` runs and the tests.

Nothing here reads a key, calls the API or loads a model by itself; the paid reasoner, the guard and
the index services are injected by ``cli_er.py``.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol, cast

import numpy as np
from numpy.random import SeedSequence, default_rng
from numpy.typing import NDArray
from pydantic import BaseModel, JsonValue

from robosearch.api.media_embed import CachedImageEmbedder
from robosearch.api.media_frames import (
    KeyframePng,
    KeyframeSource,
    LakeKeyframeSource,
    MediaEvalConfig,
    MediaEvalError,
    default_decoder,
    pick_frame_index,
)
from robosearch.pipeline.er_audit import AuditCandidate
from robosearch.pipeline.er_bench import DryRunSummary, PriceQuote, RunDir
from robosearch.providers.base import (
    EmbodiedReasoner,
    ERFrame,
    ERRequest,
    ImageTextEmbedder,
    ProviderInfo,
    StructuredResult,
)
from robosearch.providers.gemini_robotics import (
    ERCallResult,
    build_request,
    error_class_of,
    load_token_config,
    run_must_stop,
)
from robosearch.schemas import (
    MEDIA_VISIBLE_EVENTS,
    IndexManifest,
    MediaQueryParse,
    RangeFilter,
    TrustPolicy,
)
from robosearch.schemas.er import (
    ER_MODEL_ID,
    ERErrorClass,
    ERFrameRef,
    ERPartition,
    ERRecord,
    ERRecordItem,
    ERUsage,
    canonical_json_bytes,
    er_options,
    er_schemas_sha256,
)
from robosearch.search.media_query import (
    MediaConfig,
    MediaDecoder,
    MediaInput,
    MediaQueryService,
    default_media_config,
    plan_from_media_parse,
    safe_media_plan,
)
from robosearch.settings import Tier
from robosearch.storage.er_store import merge_items, read_er_record, write_er_record
from robosearch.storage.lake_paths import LakePaths

if TYPE_CHECKING:
    from robosearch.schemas.candidates import CandidatePayload
    from robosearch.search.orchestrator import SearchOrchestrator

__all__ = [
    "CURRENT_POLICY",
    "E2E_EVENT",
    "ITEM_EVENT",
    "MEDIA_ITEM_ID",
    "MEDIA_TASK",
    "POLICY_NAMES",
    "SAMPLE_DIMENSIONS",
    "VARIANTS",
    "E2EEnvironment",
    "E2EReport",
    "EpisodeTruth",
    "KeyframePng",
    "KeyframeSource",
    "LakeKeyframeSource",
    "LakeTruthSource",
    "MediaEvalConfig",
    "MediaEvalError",
    "MediaRunReport",
    "MediaSample",
    "ReplayParser",
    "TruthSource",
    "all_tier_policy",
    "build_media_request",
    "draw_media_sample",
    "embedding_identity",
    "filter_matches",
    "media_dry_run",
    "media_oracle",
    "media_partition",
    "pending_media_episodes",
    "pick_frame_index",
    "policies_of",
    "run_end_to_end",
    "run_media_parse",
    "stored_parse",
    "stratum_of",
]

MEDIA_TASK: Final[str] = "media_query"
"""The provider task of the evaluation (``configs/providers.yaml`` row ``media_query``)."""

MEDIA_ITEM_ID: Final[str] = "media-parse-v1/mid"
"""``<prompt id>/<frame tag>`` of the record item: the mid-episode keyframe."""

ITEM_EVENT: Final[str] = "media_item"
E2E_EVENT: Final[str] = "media_e2e"
SAMPLE_DIMENSIONS: Final[tuple[str, ...]] = ("scenario", "shape", "robot", "outcome")
CURRENT_POLICY: Final[str] = "current"
POLICY_NAMES: Final[tuple[str, ...]] = (CURRENT_POLICY, "all_soft", "all_hard")
_REVISION: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{7,64}")
_OBJECT_PREFIX: Final[str] = "object_"
_ORACLE_CONFIDENCE: Final[float] = 0.95
_MS: Final[float] = 1000.0
_SAFE_REASON_NO_PARSE: Final[str] = "no_parse"


_REPLAY_INFO: Final[ProviderInfo] = ProviderInfo(
    provider="replay", model="replay", revision=None, tier=Tier.MOCK, task=MEDIA_TASK
)
"""The identity of the replay parser (a stored parse stands for ER; nothing is paid)."""


# ============================================================================== configuration
# ==================================================================================== the sample
def stratum_of(candidate: AuditCandidate) -> dict[str, str]:
    """The four stratum values of a candidate (outcome is ``success`` or ``failure``)."""
    return {
        "scenario": candidate.scenario,
        "shape": candidate.target_shape,
        "robot": candidate.robot_model,
        "outcome": "success" if candidate.task_success else "failure",
    }


@dataclass(frozen=True, slots=True)
class MediaSample:
    """A drawn sample: sorted episode ids, their stratum values and how it was drawn."""

    corpus: str
    n: int
    seed: int
    tag: int
    pool_size: int
    episode_ids: tuple[str, ...]
    strata: Mapping[str, Mapping[str, str]]

    def counts(self) -> dict[str, dict[str, int]]:
        """Episodes per value of each dimension (sorted keys)."""
        out: dict[str, dict[str, int]] = {}
        for dim in SAMPLE_DIMENSIONS:
            tally = Counter(self.strata[e][dim] for e in self.episode_ids)
            out[dim] = {k: tally[k] for k in sorted(tally)}
        return out

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "schema": "er-media-eval-sample-v1",
            "corpus": self.corpus,
            "n": self.n,
            "seed": self.seed,
            "tag": self.tag,
            "pool_size": self.pool_size,
            "dimensions": list(SAMPLE_DIMENSIONS),
            "counts": cast("JsonValue", self.counts()),
            "episodes": [
                {"episode_id": e, **{d: self.strata[e][d] for d in SAMPLE_DIMENSIONS}}
                for e in self.episode_ids
            ],
        }

    def digest(self) -> str:
        """sha256 of the canonical JSON of the sample file."""
        return hashlib.sha256(canonical_json_bytes(self.to_json())).hexdigest()


def draw_media_sample(
    candidates: Sequence[AuditCandidate],
    *,
    corpus: str,
    n: int,
    seed: int = 7001,
    tag: int = 13,
) -> MediaSample:
    """``n`` episodes balanced over scenario, shape, robot and outcome, reproducibly.

    Greedy balancing: every step takes the candidate whose stratum values are the most below their
    equal-allocation targets (``n / number of values`` of each dimension), summed over the four
    dimensions; ties are broken by one seeded random key per candidate (drawn once, in episode-id
    order). Values that run out of candidates simply stop being chosen. ``MediaEvalError`` when the
    pool is smaller than ``n``.
    """
    if n < 1:
        raise MediaEvalError("n must be >= 1")
    pool = sorted(candidates, key=lambda c: c.episode_id)
    if n > len(pool):
        raise MediaEvalError(f"n={n} is more than the {len(pool)} rendered episode(s) available")
    rng = default_rng(SeedSequence(seed, spawn_key=(tag,)))
    keys = [float(x) for x in rng.random(len(pool))]
    values = [stratum_of(c) for c in pool]
    levels = {d: sorted({v[d] for v in values}) for d in SAMPLE_DIMENSIONS}
    target = {d: n / len(levels[d]) for d in SAMPLE_DIMENSIONS}
    taken: dict[str, Counter[str]] = {d: Counter() for d in SAMPLE_DIMENSIONS}
    left = list(range(len(pool)))
    chosen: list[int] = []
    for _ in range(n):

        def score(i: int) -> tuple[float, float]:
            deficit = sum(
                (target[d] - taken[d][values[i][d]]) / target[d] for d in SAMPLE_DIMENSIONS
            )
            return (round(deficit, 12), keys[i])

        best = max(left, key=score)
        left.remove(best)
        chosen.append(best)
        for d in SAMPLE_DIMENSIONS:
            taken[d][values[best][d]] += 1
    ids = tuple(sorted(pool[i].episode_id for i in chosen))
    by_id = {pool[i].episode_id: values[i] for i in chosen}
    return MediaSample(
        corpus=corpus,
        n=n,
        seed=seed,
        tag=tag,
        pool_size=len(pool),
        episode_ids=ids,
        strata={e: by_id[e] for e in ids},
    )


# ================================================================================ the partition
def media_partition(
    provider: str,
    model: str,
    revision: str | None,
    media: MediaConfig | None = None,
    config: MediaEvalConfig | None = None,
) -> ERPartition:
    """The partition of the evaluation records (ADR-0023 D-5).

    Prompt version ``media-parse-v1`` (from ``media_query.yaml``); options: the parse thinking
    level and output cap, the keyframe rule of :meth:`MediaEvalConfig.keyframe_rule`, the stored
    frame size, the single view and the schema hash of ``MediaQueryParse``. The ``revision``
    enters the slug only when it is a hex commit sha (the mock's ``"mock"`` is not one).
    """
    cfg = media if media is not None else default_media_config()
    ev = config if config is not None else MediaEvalConfig()
    options = er_options(
        thinking_level=cfg.parse.thinking_level,
        caps={cfg.parse.prompt_version: cfg.parse.max_output_tokens},
        keyframe_rule=ev.keyframe_rule(cfg),
        resolution=ev.resolution,
        views=(ev.camera,),
        tools=(),
        schema_sha256=er_schemas_sha256([MediaQueryParse]),
    )
    return ERPartition.build(
        provider=provider,
        model=model,
        prompt_version=cfg.parse.prompt_version,
        options=options,
        revision=revision if revision and _REVISION.fullmatch(revision) else None,
    )


# =================================================================================== the request
def build_media_request(media: MediaConfig, pixels: NDArray[np.uint8]) -> ERRequest:
    """The request ``MediaQueryService`` sends for an uploaded image (one frame ``F00``).

    Identical to the service's own builder (a test compares the two); it has no episode id, no
    stored time and no parameter of the source episode.
    """
    parse = media.parse
    frame = ERFrame(image=pixels, t_sec=0.0, camera=parse.camera_label, label="F00")
    return ERRequest(
        prompt=parse.prompt_image,
        system_instruction=parse.system_instruction,
        max_output_tokens=parse.max_output_tokens,
        thinking_level=parse.thinking_level,
        frames=(frame,),
    )


# ===================================================================================== the truth
@dataclass(frozen=True, slots=True)
class EpisodeTruth:
    """The physics ground truth of one source episode (never shown to ER)."""

    episode_id: str
    scenario: str
    robot_model: str
    target_shape: str
    task_success: bool
    failure_mode: str
    event_tokens: frozenset[str]
    entities: frozenset[str]

    @property
    def outcome(self) -> str:
        return "success" if self.task_success else "failure"

    @property
    def object_shapes(self) -> frozenset[str]:
        """Shapes of the ``object_<shape>`` entities of the scene (the target's included)."""
        return frozenset(
            e[len(_OBJECT_PREFIX) :] for e in self.entities if e.startswith(_OBJECT_PREFIX)
        ) | frozenset({self.target_shape})

    def environment_parts(self, media: MediaConfig) -> frozenset[str]:
        """Environment parts present: a part is present when any of its entity names (the table of
        ``media_query.yaml``, the very names the hard filter matches) is in the scene."""
        table = media.mapping.environment_entities
        return frozenset(p for p, names in table.items() if self.entities.intersection(names))


class TruthSource(Protocol):
    def truth(self, episode_id: str) -> EpisodeTruth:
        """Raises :class:`MediaEvalError` when the labels cannot be read."""
        ...


class LakeTruthSource:
    """:class:`TruthSource` over audit candidates (catalog labels, target shape from
    ``ground_truth.json``, event tokens of the annotation) plus the ``mjcf_entities`` of the
    annotation record; read-only."""

    def __init__(self, lake: LakePaths, candidates: Sequence[AuditCandidate]) -> None:
        self._lake = lake
        self._by_id = {c.episode_id: c for c in candidates}
        self._cache: dict[str, EpisodeTruth] = {}

    def truth(self, episode_id: str) -> EpisodeTruth:
        hit = self._cache.get(episode_id)
        if hit is not None:
            return hit
        from robosearch.storage.annotation_store import AnnotationStore

        cand = self._by_id.get(episode_id)
        if cand is None:
            raise MediaEvalError(f"episode {episode_id} is not a rendered candidate of the corpus")
        record = AnnotationStore(self._lake).read(episode_id)
        if record is None:
            raise MediaEvalError(f"episode {episode_id} has no annotation record")
        entities = frozenset(e for seg in record.segments for e in seg.mjcf_entities)
        truth = EpisodeTruth(
            episode_id=episode_id,
            scenario=cand.scenario,
            robot_model=cand.robot_model,
            target_shape=cand.target_shape,
            task_success=cand.task_success,
            failure_mode=cand.failure_mode,
            event_tokens=cand.event_tokens,
            entities=entities,
        )
        self._cache[episode_id] = truth
        return truth


def media_oracle(
    truth_of: Callable[[], EpisodeTruth], media: MediaConfig | None = None
) -> Callable[[ERRequest, type[BaseModel]], BaseModel]:
    """The ER mock's oracle: a perfect reader that answers ``MediaQueryParse`` from the truth of the
    episode ``truth_of()`` names (a tracker set by the runner before every request).

    This is the only place where truth meets the mock; the REQUEST never carries it. Shapes are
    the scene's object shapes, events the visually decidable tokens of the episode, confidence 0.95.
    """
    cfg = media if media is not None else default_media_config()
    shapes_allowed = set(cfg.mapping.words.shape)

    def answer(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del request
        if schema is not MediaQueryParse:
            raise MediaEvalError(f"the media oracle answers MediaQueryParse, not {schema.__name__}")
        t = truth_of()
        shapes = sorted(s for s in t.object_shapes if s in shapes_allowed)[:5]
        parts = t.environment_parts(cfg)
        events = [e for e in MEDIA_VISIBLE_EVENTS if e in t.event_tokens]
        kind = t.failure_mode if t.failure_mode in cfg.mapping.failure_modes else "none"
        return MediaQueryParse.model_validate(
            {
                "robot_model": t.robot_model,
                "task_type": t.scenario,
                "objects": [{"shape": s} for s in shapes],
                "environment_parts": [p for p in cfg.mapping.environment_entities if p in parts],
                "outcome": t.outcome,
                "failure_kind": kind if not t.task_success else "none",
                "visible_events": events,
                "failure_frame": None,
                "confidence": _ORACLE_CONFIDENCE,
            }
        )

    return answer


# ===================================================================================== estimate
def pending_media_episodes(
    lake: LakePaths, sample: MediaSample, partition_id: str, *, retry_failed: bool = False
) -> tuple[str, ...]:
    """Sampled episodes that still need a request (record without the item, or a failed item with
    ``retry_failed``), in episode-id order; a record of another partition is an error."""
    pending: list[str] = []
    for eid in sample.episode_ids:
        record = read_er_record(lake, eid, partition_id)
        item = (
            None
            if record is None
            else next((i for i in record.items if i.item_id == MEDIA_ITEM_ID), None)
        )
        if item is None or (retry_failed and item.status == "failed"):
            pending.append(eid)
    return tuple(pending)


def media_dry_run(
    sample: MediaSample,
    partition_id: str,
    info: ProviderInfo,
    pending: Sequence[str],
    lookup: Callable[[str, str], PriceQuote | None] | None,
    *,
    media: MediaConfig | None = None,
    config: MediaEvalConfig | None = None,
    expected_output_tokens: int = 300,
) -> DryRunSummary:
    """Calls, tokens and USD of the pending episodes; nothing is sent or written.

    Every request is the real builder over a BLANK frame of the stored size (no pixel is read):
    the prompt, the labels and so the token estimate are the real ones. The output estimate is
    ``expected_output_tokens`` per call capped by the request's cap (the bench's dry-run value),
    the ceiling is the cap.
    """
    cfg = media if media is not None else default_media_config()
    ev = config if config is not None else MediaEvalConfig()
    width, height = ev.resolution
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    request = build_media_request(cfg, blank)
    gem = build_request(request, MediaQueryParse, model=info.model)
    per_call_in = load_token_config().estimate_input_tokens(gem)
    n_to_call = len(pending)
    input_tokens = per_call_in * n_to_call
    out_each = min(expected_output_tokens, request.max_output_tokens)
    out_expected = out_each * n_to_call
    out_ceiling = request.max_output_tokens * n_to_call
    paid = info.tier.value == "api"
    price = lookup(info.provider, info.model) if paid and lookup is not None else None
    cost = ceiling = batch = None
    if price is not None:
        in_usd = input_tokens * price.input_usd_per_mtok / 1e6
        cost = in_usd + out_expected * price.output_usd_per_mtok / 1e6
        ceiling = in_usd + out_ceiling * price.output_usd_per_mtok / 1e6
        batch = cost * price.batch_factor
    return DryRunSummary(
        spec_name="media-eval",
        partition_id=partition_id,
        provider=info.provider,
        model=info.model,
        tier=info.tier.value,
        n_episodes=len(sample.episode_ids),
        n_requests=len(sample.episode_ids),
        n_recorded=len(sample.episode_ids) - n_to_call,
        n_to_call=n_to_call,
        by_prompt={cfg.parse.prompt_version: n_to_call} if n_to_call else {},
        n_cf_pairs=0,
        n_cf_t0_unavailable=0,
        skipped={},
        input_tokens=input_tokens,
        output_tokens_expected=out_expected,
        output_tokens_ceiling=out_ceiling,
        price=price,
        price_needed=paid,
        cost_expected_usd=cost,
        cost_ceiling_usd=ceiling,
        cost_expected_batch_usd=batch,
    )


# ==================================================================================== parse run
@dataclass(frozen=True, slots=True)
class MediaRunReport:
    """What :func:`run_media_parse` did (counts and skip reasons only; no timestamps, no paths)."""

    partition_id: str
    n_selected: int
    n_already_done: int
    n_called: int
    n_ok: int
    n_failed: int
    skipped: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _Answered:
    value: MediaQueryParse
    request_sha256: str
    response_text: str
    usage: ERUsage | None
    served_model_version: str | None


def _logical_request_sha256(request: ERRequest) -> str:
    payload: dict[str, JsonValue] = {
        "schema": MediaQueryParse.__name__,
        "system": request.system_instruction,
        "prompt": request.prompt,
        "frames": [[f.text, f.camera, f.image_sha256] for f in request.frames],
        "max_output_tokens": request.max_output_tokens,
        "thinking_level": request.thinking_level,
        "tools": list(request.tools),
        "repeat": request.repeat,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _request_key(reasoner: EmbodiedReasoner, request: ERRequest) -> str:
    key_fn = getattr(reasoner, "cache_key", None)
    if callable(key_fn):
        return str(key_fn(request, MediaQueryParse))
    return _logical_request_sha256(request)


def _ask(
    reasoner: EmbodiedReasoner, request: ERRequest, *, max_retries: int, timeout_sec: float | None
) -> _Answered:
    detailed = getattr(reasoner, "reason_json_detailed", None)
    if callable(detailed):
        result = detailed(
            request, MediaQueryParse, max_retries=max_retries, timeout_sec=timeout_sec
        )
        if not isinstance(result, ERCallResult):
            raise MediaEvalError("reason_json_detailed returned an unexpected result type")
        call = cast("ERCallResult[MediaQueryParse]", result)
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
        request, MediaQueryParse, max_retries=max_retries, timeout_sec=timeout_sec
    )
    usage = (
        None
        if plain.usage is None
        else ERUsage(input_tokens=plain.usage.input_tokens, output_tokens=plain.usage.output_tokens)
    )
    text = canonical_json_bytes(plain.value.model_dump(mode="json")).decode("utf-8")
    return _Answered(plain.value, _request_key(reasoner, request), text, usage, None)


def _ask_item(
    reasoner: EmbodiedReasoner,
    request: ERRequest,
    frames: tuple[ERFrameRef, ...],
    *,
    max_retries: int,
    timeout_sec: float | None,
) -> ERRecordItem:
    """One record item; a run-stopping error propagates (the episode gets no record)."""
    try:
        answered = _ask(reasoner, request, max_retries=max_retries, timeout_sec=timeout_sec)
    except Exception as exc:
        error_class = error_class_of(exc)
        if error_class is None or run_must_stop(exc):
            raise
        return ERRecordItem.failed(
            item_id=MEDIA_ITEM_ID,
            error_class=error_class,
            request_sha256=_request_key(reasoner, request),
            frames=frames,
        )
    if answered.value.failure_frame is not None:
        # an image has no time: the route refuses this parse (`invalid_parse`), the record says so
        return ERRecordItem.failed(
            item_id=MEDIA_ITEM_ID,
            error_class=ERErrorClass.invalid_output,
            request_sha256=answered.request_sha256,
            frames=frames,
            response_text=answered.response_text,
            usage=answered.usage,
            served_model_version=answered.served_model_version,
        )
    return ERRecordItem.ok(
        item_id=MEDIA_ITEM_ID,
        request_sha256=answered.request_sha256,
        response_text=answered.response_text,
        parsed=answered.value,
        frames=frames,
        usage=answered.usage,
        served_model_version=answered.served_model_version,
    )


def run_media_parse(
    lake: LakePaths,
    reasoner: EmbodiedReasoner,
    sample: MediaSample,
    source: KeyframeSource,
    *,
    media: MediaConfig | None = None,
    config: MediaEvalConfig | None = None,
    decoder: MediaDecoder | None = None,
    run_dir: RunDir | None = None,
    retry_failed: bool = False,
    max_retries: int | None = None,
    timeout_sec: float | None = None,
    on_episode: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> MediaRunReport:
    """Ask ER to read the keyframe of every pending sampled episode.

    One request per episode, stored as the item :data:`MEDIA_ITEM_ID` of the lake record of
    :func:`media_partition` (atomic; the file is the commit marker, so a killed run resumes at the
    first episode without a record and a finished episode is never asked twice). ``reasoner`` must
    be of the ``media_query`` task (another task would spend another budget). The keyframe is
    PNG-encoded and decoded by the route's decoder before it becomes the request, so the ER sees
    what an upload of the same image would show. A failed item (invalid output, a non-null
    ``failure_frame`` for an image, rate limit after the last attempt, ...) is recorded and the run
    continues; a run-stopping error propagates. An episode with no rendered camera or a frame of
    another size is skipped (reason in the report, nothing written). Per-call seconds go to
    ``run_dir`` as ``media_item`` events (local file, no lake bytes).
    """
    cfg = media if media is not None else default_media_config()
    ev = config if config is not None else MediaEvalConfig()
    info = reasoner.info
    if info.task != MEDIA_TASK:
        raise ValueError(f"the media evaluation needs a reasoner of task {MEDIA_TASK!r}")
    partition = media_partition(info.provider, info.model, info.revision, cfg, ev)
    pending = pending_media_episodes(
        lake, sample, partition.partition_id, retry_failed=retry_failed
    )
    dec = decoder if decoder is not None else default_decoder(cfg)
    retries = cfg.parse.max_retries if max_retries is None else max_retries
    timeout = cfg.parse.timeout_sec if timeout_sec is None else timeout_sec
    skipped: list[tuple[str, str]] = []
    n_called = n_ok = n_failed = 0
    for eid in pending:
        key = source.keyframe(eid)
        if key is None:
            skipped.append((eid, "no_rendered_frames"))
            continue
        if (key.width, key.height) != ev.resolution:
            skipped.append((eid, "frame_size_mismatch"))
            continue
        t_decode = clock()
        pixels = np.asarray(
            dec.decode_image(key.png, long_side_px=cfg.limits.long_side_px), dtype=np.uint8
        )
        decode_sec = clock() - t_decode
        request = build_media_request(cfg, pixels)
        refs = (ERFrameRef(label="F00", frame_index=key.frame_index, t_sec=key.t_sec),)
        if on_episode is not None:
            on_episode(eid)
        t_parse = clock()
        item = _ask_item(reasoner, request, refs, max_retries=retries, timeout_sec=timeout)
        parse_sec = clock() - t_parse
        n_called += 1
        n_ok += item.status == "ok"
        n_failed += item.status == "failed"
        record = ERRecord(episode_id=eid, partition=partition, items=(item,))
        old = read_er_record(lake, eid, partition.partition_id)
        if old is not None:
            record = merge_items(old, record)
        write_er_record(lake, record, partition_id=partition.partition_id, episode_id=eid)
        if run_dir is not None:
            run_dir.append_event(
                {
                    "event": ITEM_EVENT,
                    "partition_id": partition.partition_id,
                    "episode_id": eid,
                    "status": item.status,
                    "decode_sec": round(decode_sec, 4),
                    "parse_sec": round(parse_sec, 4),
                }
            )
    return MediaRunReport(
        partition_id=partition.partition_id,
        n_selected=len(sample.episode_ids),
        n_already_done=len(sample.episode_ids) - len(pending),
        n_called=n_called,
        n_ok=n_ok,
        n_failed=n_failed,
        skipped=tuple(skipped),
    )


# ================================================================================== the policies
def all_tier_policy(tier: str) -> TrustPolicy:
    """A HYPOTHETICAL policy that grants ``tier`` (``soft_boost`` or ``hard_filter``) to every
    ``media_parse.*`` capability by default (a measurement device, never a configuration).

    The cells carry counts whose Wilson lower bound lands in the wanted tier, so the contract's
    own validator accepts the policy (it re-derives every ``allowed_uses`` from ``n`` and
    ``successes``).
    """
    from robosearch.schemas.er import (
        TRUST_CAPABILITIES,
        TrustCapability,
        TrustCell,
        TrustThresholds,
        TrustUse,
        wilson_lower,
    )

    counts = {"hard_filter": (1000, 1000), "soft_boost": (100, 90)}
    if tier not in counts:
        raise ValueError(f"tier must be one of {sorted(counts)}, got {tier!r}")
    n, k = counts[tier]
    cell = TrustCell(
        n=n,
        successes=k,
        wilson_lower=round(wilson_lower(k, n), 4),
        allowed_uses=TrustUse(tier).allowed_uses(),
    )
    caps = {
        name: TrustCapability(metric="hypothetical", default=cell)
        for name in TRUST_CAPABILITIES
        if name.startswith("media_parse.")
    }
    return TrustPolicy(
        version=1,
        model=ER_MODEL_ID,
        partitions=(),
        thresholds=TrustThresholds(),
        capabilities=caps,
    )


def policies_of(current: TrustPolicy | None) -> dict[str, TrustPolicy | None]:
    """The three policies of the evaluation: the repository's (``None``: fail closed), every value
    ``soft_boost`` and every value ``hard_filter`` (the last two hypothetical)."""
    return {
        CURRENT_POLICY: current,
        "all_soft": all_tier_policy("soft_boost"),
        "all_hard": all_tier_policy("hard_filter"),
    }


# ====================================================================================== end to end
class ReplayParser:
    """An :class:`EmbodiedReasoner` stand-in that returns the STORED parse (no paid call): the
    end-to-end pass replays the lake record through the real service under another policy."""

    def __init__(self, parse: MediaQueryParse, info: ProviderInfo) -> None:
        self._parse = parse
        self._info = info

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        del request, max_retries, timeout_sec
        return StructuredResult(value=cast("T", self._parse), usage=None)

    def close(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class E2EEnvironment:
    """The query side of a corpus: its orchestrator, the index manifest and the image embedder
    (``None``: ``--no-image-embedding``)."""

    orchestrator: SearchOrchestrator
    manifest: IndexManifest | None
    image_embedder: ImageTextEmbedder | None


def _top_rows(candidates: Sequence[CandidatePayload]) -> list[JsonValue]:
    rows: list[JsonValue] = []
    for cand in candidates:
        seg = cand.segment
        params = seg.params
        shapes = sorted(
            e[len(_OBJECT_PREFIX) :] for e in seg.mjcf_entities if e.startswith(_OBJECT_PREFIX)
        )
        rows.append(
            {
                "episode_id": str(seg.episode_id),
                "scenario": str(params.task_type),
                "robot_model": str(params.robot_model),
                "task_success": bool(params.task_success),
                "shapes": cast("JsonValue", shapes),
            }
        )
    return rows


def embedding_identity(embedder: ImageTextEmbedder | None) -> tuple[str, str, str]:
    """``(label, provider/model@revision, cache sha256)`` of the image embedder of an end-to-end
    pass: ``none`` (no visual leg), ``cached`` (vectors of an ``embed`` run, see
    :mod:`robosearch.api.media_embed`) or ``live`` (a model in this process)."""
    if embedder is None:
        return "none", "", ""
    info = embedder.info
    model = f"{info.provider}/{info.model}@{info.revision}"
    if isinstance(embedder, CachedImageEmbedder):
        return "cached", model, embedder.cache_sha256
    return "live", model, ""


VARIANTS: Final[tuple[str, ...]] = ("plain", "loo", "loo_family")
"""The three searches of an episode and policy. ``plain``: nothing excluded, so the source episode
is retrievable (a SANITY check: the query image is a frame of an indexed video). ``loo``
(leave-one-out): the source episode is excluded from the candidates. ``loo_family``: the source
and every other member of its variation family are excluded. The HEADLINE of the evaluation is
the class precision at k of ``loo`` (and ``loo_family``)."""


class _ExcludingOrchestrator:
    """The orchestrator with a ``candidate_filter`` that drops the segments of some episodes, so
    the top-k is a real top-k of the REST (the filter acts right after fusion, before hydration,
    reranking and top-k; the response is never trimmed afterwards)."""

    def __init__(self, inner: SearchOrchestrator, excluded: frozenset[str]) -> None:
        self._inner = inner
        self._excluded = excluded

    def keep(self, segment_id: str) -> bool:
        return segment_id.split(":", 1)[0] not in self._excluded

    def search(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("candidate_filter") is not None:
            raise ValueError("the exclusion owns the candidate filter")
        return self._inner.search(*args, candidate_filter=self.keep, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _done_pairs(
    run_dir: RunDir, partition_id: str, embedding: str, embedding_id: str
) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    for event in run_dir.events():
        if (
            event.get("event") == E2E_EVENT
            and event.get("partition_id") == partition_id
            and event.get("embedding") == embedding
            and event.get("embedding_cache_sha256", "") == embedding_id
        ):
            done.add(
                (str(event["episode_id"]), str(event["policy"]), str(event.get("variant", "plain")))
            )
    return done


def stored_parse(
    lake: LakePaths, episode_id: str, partition_id: str
) -> tuple[MediaQueryParse | None, str]:
    """The parse of an episode's record and its status (``ok``, ``failed`` or ``missing``)."""
    record = read_er_record(lake, episode_id, partition_id)
    item = (
        None
        if record is None
        else next((i for i in record.items if i.item_id == MEDIA_ITEM_ID), None)
    )
    if item is None:
        return None, "missing"
    if item.status != "ok":
        return None, "failed"
    return MediaQueryParse.model_validate(item.answer), "ok"


@dataclass(frozen=True, slots=True)
class E2EReport:
    partition_id: str
    embedding: str
    n_episodes: int
    n_done_before: int
    n_run: int
    n_errors: int


def run_end_to_end(
    lake: LakePaths,
    sample: MediaSample,
    partition_id: str,
    source: KeyframeSource,
    env: E2EEnvironment,
    policies: Mapping[str, TrustPolicy | None],
    run_dir: RunDir,
    *,
    media: MediaConfig | None = None,
    config: MediaEvalConfig | None = None,
    decoder: MediaDecoder | None = None,
    families: Mapping[str, frozenset[str]] | None = None,
) -> E2EReport:
    """Replay every stored parse through the real search path and store the top-k per policy and
    variant (:data:`VARIANTS`: ``plain``, ``loo``, ``loo_family``).

    The HEADLINE metric is leave-one-out: ``loo`` excludes the source episode and ``loo_family``
    also the rest of its variation family (``families[eid]``, the episode ids of the family
    including ``eid``; an episode without an entry or alone in its family has ``loo_family`` equal
    to ``loo``), through the orchestrator's ``candidate_filter`` (a real top-k of the rest, never a
    trimmed response). ``plain`` excludes nothing and is only a sanity check: the query image is a
    frame of an indexed video, so the source must come back for a policy that filters on its truth.

    With an image embedder (the default; in practice the :class:`CachedImageEmbedder` of an
    ``embed`` run, so that this process loads no model) the REAL :class:`MediaQueryService` runs
    per episode and policy: decode, embedding, plan, search. The parse is the stored one; an
    episode without a parse takes the safe plan once, for every policy. Without an embedder
    (``env.image_embedder is None``) the plan comes from :func:`plan_from_media_parse` with no
    image vector, so the visual leg is absent and, under an all-audit-only policy, the plan has
    no leg at all (nothing is retrieved). Per episode and policy one ``media_e2e`` event goes to
    ``run_dir`` (resumable: finished pairs are skipped); the stored fields are the top-k
    candidates' episode, scenario, robot, outcome and object shapes and the service timings
    (decode, embedding, search; milliseconds).
    """
    cfg = media if media is not None else default_media_config()
    ev = config if config is not None else MediaEvalConfig()
    embedding, embedding_model, embedding_id = embedding_identity(env.image_embedder)
    service = MediaQueryService(
        cfg, decoder=decoder if decoder is not None else default_decoder(cfg)
    )
    done = _done_pairs(run_dir, partition_id, embedding, embedding_id)
    n_done_before = len({e for e, _, _ in done})
    n_run = n_errors = 0
    names = list(policies)
    for eid in sample.episode_ids:
        excluded = {
            "plain": frozenset[str](),
            "loo": frozenset({eid}),
            "loo_family": frozenset({eid}) | (families or {}).get(eid, frozenset[str]()),
        }
        todo = [(p, v) for p in names for v in VARIANTS if (eid, p, v) not in done]
        if not todo:
            continue
        parse, _ = stored_parse(lake, eid, partition_id)
        key = source.keyframe(eid)
        if key is None:
            continue
        cache: dict[tuple[str, frozenset[str]], dict[str, JsonValue]] = {}
        for name, variant in todo:
            # an episode without a parse is the safe plan whatever the policy: run it once
            reuse = name if parse is not None else _SAFE_REASON_NO_PARSE
            ex = excluded[variant]
            payload = cache.get((reuse, ex))
            if payload is None:
                payload = _one_search(service, cfg, ev, env, key, parse, policies[name], ex)
                cache[(reuse, ex)] = payload
            n_errors += payload["error"] is not None
            run_dir.append_event(
                {
                    "event": E2E_EVENT,
                    "partition_id": partition_id,
                    "episode_id": eid,
                    "policy": name,
                    "variant": variant,
                    "n_excluded": len(ex),
                    "embedding": embedding,
                    "embedding_model": embedding_model,
                    "embedding_cache_sha256": embedding_id,
                    **payload,
                }
            )
        n_run += 1
    return E2EReport(
        partition_id=partition_id,
        embedding=embedding,
        n_episodes=len(sample.episode_ids),
        n_done_before=n_done_before,
        n_run=n_run,
        n_errors=n_errors,
    )


def _one_search(
    service: MediaQueryService,
    cfg: MediaConfig,
    ev: MediaEvalConfig,
    env: E2EEnvironment,
    key: KeyframePng,
    parse: MediaQueryParse | None,
    policy: TrustPolicy | None,
    excluded: frozenset[str] = frozenset(),
) -> dict[str, JsonValue]:
    """One search of one episode under one policy, as the payload of an event; the episodes in
    ``excluded`` are not candidates (``candidate_filter`` of the orchestrator)."""
    from robosearch.search._orchestrator.errors import AllLegsFailedError

    orchestrator: Any = (
        env.orchestrator if not excluded else _ExcludingOrchestrator(env.orchestrator, excluded)
    )

    error: str | None = None
    rows: list[JsonValue] = []
    timings: dict[str, JsonValue] = {}
    try:
        if env.image_embedder is not None:
            result = service.search_media(
                MediaInput(image=key.png),
                top_k=ev.top_k,
                parser=None if parse is None else ReplayParser(parse, _REPLAY_INFO),
                image_embedder=env.image_embedder,
                policy=policy,
                orchestrator=orchestrator,
                manifest=env.manifest,
            )
            rows = _top_rows(result.response.candidates)
            t = result.timings
            timings = {
                "decode_ms": round(t.decode_ms, 2),
                "embed_ms": round(t.embed_ms, 2),
                "search_ms": round(t.search_ms, 2),
            }
        else:
            started = time.perf_counter()
            plan = (
                safe_media_plan(reason=_SAFE_REASON_NO_PARSE, config=cfg)
                if parse is None
                else plan_from_media_parse(parse, policy, config=cfg)
            )
            response = orchestrator.search(None, plan=plan.plan, top_k=ev.top_k)
            rows = _top_rows(response.candidates)
            timings = {
                "decode_ms": 0.0,
                "embed_ms": 0.0,
                "search_ms": round((time.perf_counter() - started) * _MS, 2),
            }
    except AllLegsFailedError:
        error = "AllLegsFailedError"
    except ValueError as exc:
        error = type(exc).__name__
    return {"error": error, "top": rows, **timings}


# ======================================================================== filters against truth
def filter_matches(flt: RangeFilter, truth: EpisodeTruth) -> bool:
    """Whether the episode of ``truth`` passes the hard filter ``flt`` (the index's own semantics:
    ``eq`` on a list field means contains, ``in`` means contains at least one).

    Only the fields the media mapper emits are supported; another field raises ``ValueError``.
    """
    scalar: dict[str, object] = {
        "params.robot_model": truth.robot_model,
        "params.task_type": truth.scenario,
        "params.task_success": truth.task_success,
        "params.failure_mode": truth.failure_mode,
    }
    if flt.field == "mjcf_entities":
        wanted = [flt.eq] if flt.eq is not None else list(flt.in_ or ())
        return any(w in truth.entities for w in wanted)
    if flt.field not in scalar:
        raise ValueError(f"filter field {flt.field!r} is not one the media mapper emits")
    value = scalar[flt.field]
    if flt.eq is not None:
        return value == flt.eq
    return value in (flt.in_ or ())
