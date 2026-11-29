"""Tier 3 (feedback) labels and the Tier 3 training set of one profile (ADR-0008 D-2 to D-6).

The builder reads NOTHING: it takes typed records that the caller has loaded from the logs
(:class:`Tier3Inputs`): impressions and feedback events (``schemas.feedback``), query records and
:class:`~robosearch.ltr._logging.reader.TrainingFrame` objects of the search log, and the seed
episode of simulated queries (the simulator's session manifest). Features are used exactly as
logged (invariant 6).

Rules, in this order (every exclusion is counted in :class:`Tier3Exclusions`):

1. Impressions and events after the ``cutoff`` are ignored. Impressions: last per ``query_id`` by
   timestamp. Events: first per ``event_id`` by ``received_at``. Equal times: input order, so pass
   the records in the total order of the log (ADR-0013 D-2).
2. Impression level: not from a gate corpus, from the training corpus, with a query record and a
   feature row for EVERY displayed item, one profile everywhere; the logged
   ``rank_displayed``, where present, equals the impression rank (a row that claims to have been
   displayed but is no impression item is a mismatch too); episode ids parse and agree.
3. The seed episode (simulator) and the example segment's episode of a query must be in the train
   fold and outside every gate set: a query derived from a held-out episode is never trained on.
4. Candidate level: displayed items only (never-shown candidates are not negatives), without the
   seed and example episodes, gate episodes and episodes outside the train fold.
5. Grade of an item = maximum over its events (play >= ``min_play_sec`` 1, bookmark 2, export 4,
   shorter play or nothing 0). A query whose item grades are all equal is not used.
6. Weights and S3 groups: ``tier3_weights.apply_weighting`` on the DISPLAYED rank. The
   ``rank_pre`` column is ``TrainingFrame.rrf_position`` (the RRF baseline order); the logged
   ``rank_pre_postprocess`` is never read (it is the serving model's rank in model mode).

All rows have split ``train``; the weights are self-normalised but NOT yet scaled against Tier 1
(``tier3_mixing.mix_tier1_tier3`` applies ``alpha * N1 / N3``). Queries are ordered by
(impression time, query id), rows inside a query by (RRF position, segment id), so the result does
not depend on the order of the inputs (equal-time duplicates excepted, see 1).
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from robosearch.ltr._labels.tier1_qrels import episode_of_segment_id
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.ltr._labels.tier3_config import (
    GradeMapConfig,
    Scheme,
    Tier3Config,
    config_sha256,
)
from robosearch.ltr._labels.tier3_rows import training_rows_sha256
from robosearch.ltr._labels.tier3_weights import WeightSummary, apply_weighting
from robosearch.ltr._training.dataset import TrainingSet, assert_no_episode_leak
from robosearch.schemas.feature_log import QueryLogRecord
from robosearch.schemas.feedback import FeedbackAction, FeedbackEvent, ImpressionRecord
from robosearch.schemas.ltr import RankingProfile, feature_names

if TYPE_CHECKING:
    from robosearch.ltr._logging.reader import TrainingFrame

__all__ = [
    "TIER3_BUILD_SCHEMA",
    "EtaSource",
    "Propensity",
    "Tier3Build",
    "Tier3Exclusions",
    "Tier3Inputs",
    "Tier3Status",
    "build_tier3_set",
    "deduplicate_events",
    "deduplicate_impressions",
    "feedback_grades",
]

TIER3_BUILD_SCHEMA: Final[str] = "robosearch-tier3-build-v1"
EtaSource = Literal["assumed", "fitted"]
Tier3Status = Literal["ok", "insufficient_feedback"]


@dataclass(frozen=True, slots=True)
class Tier3Inputs:
    """The loaded log records of a build (any profile mix; the builder filters).

    ``frames``: one per query (``iter_training_frames``). ``seed_episode_ids``: ``{query_id: seed
    episode id}`` of simulated queries (empty for real traffic).
    """

    impressions: Sequence[ImpressionRecord]
    events: Sequence[FeedbackEvent]
    queries: Sequence[QueryLogRecord]
    frames: Sequence[TrainingFrame]
    seed_episode_ids: Mapping[str, str] = field(default_factory=lambda: {})


@dataclass(frozen=True, slots=True)
class Propensity:
    """The examination exponent of a build and where it came from (ADR-0008 D-9)."""

    eta: float
    source: EtaSource


@dataclass(slots=True)
class Tier3Exclusions:
    """Counts of everything a build left out.

    ``impressions_*`` and ``queries_*`` count impressions of the built profile; ``items_*`` count
    displayed items of impressions that passed the query-level checks; ``events_*`` count raw
    events (``events_without_impression`` cannot be attributed to a profile).

    ``impressions_after_cutoff``, ``impressions_duplicate``, ``events_after_cutoff`` and
    ``events_duplicate`` count what THIS builder removed from its inputs. A caller whose readers
    filtered first adds their counts (``ltr.retrain``: over the whole feedback log).
    """

    impressions_after_cutoff: int = 0
    impressions_duplicate: int = 0
    impressions_gate_corpus: int = 0
    impressions_other_corpus: int = 0
    queries_without_query_record: int = 0
    queries_profile_mismatch: int = 0
    queries_missing_features: int = 0
    queries_rank_mismatch: int = 0
    queries_bad_episode_id: int = 0
    queries_gate_seed: int = 0
    queries_heldout_seed: int = 0
    queries_without_pair: int = 0
    items_seed_episode: int = 0
    items_example_episode: int = 0
    items_gate_episode: int = 0
    items_heldout_fold: int = 0
    events_after_cutoff: int = 0
    events_duplicate: int = 0
    events_without_impression: int = 0
    events_not_displayed: int = 0

    def to_json(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True, eq=False)
class Tier3Build:
    """A Tier 3 build of one profile.

    ``training_set`` is ``None`` iff ``status`` is ``insufficient_feedback``. ``n_queries`` is
    ``N3``: usable queries BEFORE any S3 splitting; ``n_rows`` and ``grade_counts`` also describe
    the displayed rows before S3 copies the negatives. ``query_ids`` / ``query_hashes`` /
    ``episode_ids`` (candidates, seeds and examples of the usable queries) feed the lineage, as do
    ``row_segment_ids`` (``{query_id: sorted segment ids}`` of those rows) and ``rows_sha256``
    (the digest of their logged features), which are not part of the build report.
    """

    profile: RankingProfile
    training_corpus: str
    cutoff: datetime
    status: Tier3Status
    training_set: TrainingSet | None
    n_queries: int
    n_rows: int
    grade_counts: Mapping[int, int]
    scheme: Scheme
    propensity: Propensity
    floor: float
    label_gain: tuple[int, ...]
    weights: WeightSummary | None
    exclusions: Tier3Exclusions
    query_ids: tuple[str, ...]
    query_hashes: tuple[str, ...]
    episode_ids: tuple[str, ...]
    min_queries: int
    config_sha256: str
    row_segment_ids: Mapping[str, tuple[str, ...]]
    rows_sha256: str

    def to_json(self) -> dict[str, Any]:
        """The report of the build (counts and settings; no paths, no rows)."""
        return {
            "schema": TIER3_BUILD_SCHEMA,
            "profile": self.profile.value,
            "training_corpus": self.training_corpus,
            "cutoff": self.cutoff.isoformat(),
            "status": self.status,
            "n_queries": self.n_queries,
            "min_queries": self.min_queries,
            "n_rows": self.n_rows,
            "grade_counts": {str(g): c for g, c in sorted(self.grade_counts.items())},
            "scheme": self.scheme,
            "eta": self.propensity.eta,
            "eta_source": self.propensity.source,
            "floor": self.floor,
            "label_gain": list(self.label_gain),
            "weights": None if self.weights is None else self.weights.to_json(),
            "exclusions": self.exclusions.to_json(),
            "config_sha256": self.config_sha256,
            "dataset_fingerprint": None
            if self.training_set is None
            else self.training_set.fingerprint(),
        }


def deduplicate_events(events: Sequence[FeedbackEvent]) -> list[FeedbackEvent]:
    """First event per ``event_id`` by ``received_at`` (equal times: input order)."""
    seen: set[str] = set()
    out: list[FeedbackEvent] = []
    for event in sorted(events, key=lambda e: e.received_at):
        if event.event_id not in seen:
            seen.add(event.event_id)
            out.append(event)
    return out


def deduplicate_impressions(impressions: Sequence[ImpressionRecord]) -> list[ImpressionRecord]:
    """Last impression per ``query_id`` by ``timestamp`` (equal times: the later input wins)."""
    last: dict[str, ImpressionRecord] = {}
    for record in sorted(impressions, key=lambda r: r.timestamp):
        last[record.query_id] = record
    return list(last.values())


def feedback_grades(
    events: Sequence[FeedbackEvent], grades: GradeMapConfig, min_play_sec: float
) -> dict[tuple[str, str], int]:
    """``{(query_id, segment_id): grade}``: the MAXIMUM grade of the pair's events (never a sum).

    Pairs without an event are absent (their grade is ``grades.no_action`` if displayed). Events
    are de-duplicated first, so a replayed submission cannot change a label.
    """
    out: dict[tuple[str, str], int] = {}
    for event in deduplicate_events(events):
        if event.action is FeedbackAction.play:
            assert event.watched_sec is not None  # the schema requires it for a play
            grade = grades.play if event.watched_sec >= min_play_sec else grades.no_action
        elif event.action is FeedbackAction.bookmark:
            grade = grades.bookmark
        else:
            grade = grades.export
        key = (event.query_id, event.segment_id)
        out[key] = max(grade, out.get(key, grades.no_action))
    return out


@dataclass(frozen=True, slots=True)
class _Query:
    """One usable query: frame rows in training order and their labels."""

    query_id: str
    frame: TrainingFrame
    rows: tuple[int, ...]  # frame row indices, ordered by (RRF position, segment id)
    rrf: tuple[int, ...]
    ranks: tuple[int, ...]  # displayed ranks (impression)
    grades: tuple[int, ...]
    episodes: tuple[str, ...]
    seed_episode: str  # "" = unknown
    context_episodes: tuple[str, ...]  # seed and example episodes
    query_hash: str | None


@dataclass(frozen=True, slots=True)
class _Gate:
    """The split and gate-set guard shared by every candidate and query seed."""

    episodes: frozenset[str]
    n_folds: int
    seed: int

    def in_train_fold(self, episode_id: str) -> bool:
        return episode_split(episode_id, self.n_folds, self.seed) == "train"


def build_tier3_set(
    inputs: Tier3Inputs,
    profile: RankingProfile,
    cfg: Tier3Config,
    *,
    training_corpus: str,
    cutoff: datetime,
    label_gain: Sequence[int],
    gate_corpora: Collection[str],
    gate_episode_ids: Collection[str],
    propensity: Propensity | None = None,
) -> Tier3Build:
    """Build the Tier 3 training set of ``profile`` (rules: module docstring).

    ``label_gain`` is the trainer's table (``TrainerConfig.label_gain``). ``propensity`` defaults
    to ``cfg.propensity.eta_default`` with source ``assumed``. ``gate_corpora`` /
    ``gate_episode_ids`` describe every registered gate set (ADR-0013 D-9); nothing of them is
    trained on. Both are required so that an omission cannot pass silently (ADR-0008 A1.8): take
    them from ``ltr.promotion.registered_gate_data`` (empty only when no set is registered).
    Fewer than ``cfg.min_queries`` usable queries give status ``insufficient_feedback`` and no
    training set.
    """
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ValueError("cutoff must be a timezone-aware datetime")
    if not training_corpus:
        raise ValueError("training_corpus must be named")
    if training_corpus in set(gate_corpora):
        raise ValueError(f"training corpus {training_corpus!r} is a registered gate corpus")
    prop = propensity or Propensity(cfg.propensity.eta_default, "assumed")
    if not (
        math.isfinite(prop.eta) and cfg.propensity.eta_min <= prop.eta <= cfg.propensity.eta_max
    ):
        raise ValueError(
            f"eta {prop.eta!r} is outside [{cfg.propensity.eta_min}, {cfg.propensity.eta_max}]"
        )
    counts = Tier3Exclusions()
    gate = _Gate(frozenset(gate_episode_ids), cfg.splits.n_folds, cfg.splits.seed)

    # -- 1. cutoff + duplicates
    impressions = _impressions_until(inputs.impressions, profile, cutoff, counts)
    events = [e for e in inputs.events if e.received_at <= cutoff]
    counts.events_after_cutoff = sum(
        1
        for e in inputs.events
        if e.received_at > cutoff and _of_profile(impressions, e.query_id, profile)
    )
    unique_events = deduplicate_events(events)
    counts.events_duplicate = sum(
        1 for e in events if _of_profile(impressions, e.query_id, profile)
    ) - sum(1 for e in unique_events if _of_profile(impressions, e.query_id, profile))
    shown = {
        qid: {item.segment_id for item in record.items}
        for qid, record in impressions.items()
        if record.ranking_profile is profile
    }
    for event in unique_events:
        if event.query_id not in impressions:
            counts.events_without_impression += 1
        elif event.query_id in shown and event.segment_id not in shown[event.query_id]:
            counts.events_not_displayed += 1
    grades = feedback_grades(unique_events, cfg.grades, cfg.min_play_sec)

    records = _last_records(inputs.queries)
    frames: dict[str, TrainingFrame] = {}
    for frame in inputs.frames:
        if frame.query_id in frames:
            raise ValueError(f"query {frame.query_id!r} appears twice among the frames")
        frames[frame.query_id] = frame

    # -- 2 to 5. per impression
    usable: list[_Query] = []
    mine = sorted(
        (r for r in impressions.values() if r.ranking_profile is profile),
        key=lambda r: (r.timestamp, r.query_id),
    )
    for impression in mine:
        if impression.corpus_name in set(gate_corpora):
            counts.impressions_gate_corpus += 1
            continue
        if impression.corpus_name != training_corpus:
            counts.impressions_other_corpus += 1
            continue
        query = _join_query(
            impression,
            records.get(impression.query_id),
            frames.get(impression.query_id),
            grades,
            inputs.seed_episode_ids.get(impression.query_id),
            cfg.grades.no_action,
            gate,
            counts,
        )
        if query is not None:
            usable.append(query)

    grade_counts: dict[int, int] = {}
    for query in usable:
        for g in query.grades:
            grade_counts[g] = grade_counts.get(g, 0) + 1
    status: Tier3Status = "ok" if len(usable) >= cfg.min_queries else "insufficient_feedback"
    training_set: TrainingSet | None = None
    summary: WeightSummary | None = None
    if status == "ok":
        training_set, summary = _training_set(usable, cfg, prop, label_gain)
    episodes = {e for q in usable for e in (*q.episodes, *q.context_episodes)}
    row_segment_ids = {
        q.query_id: tuple(sorted(q.frame.candidate_ids[i] for i in q.rows)) for q in usable
    }
    rows_sha256 = training_rows_sha256(
        usable[0].frame.feature_names if usable else feature_names(),
        (
            (q.query_id, q.frame.candidate_ids[i], q.frame.features[i])
            for q in usable
            for i in q.rows
        ),
    )
    return Tier3Build(
        profile=profile,
        training_corpus=training_corpus,
        cutoff=cutoff,
        status=status,
        training_set=training_set,
        n_queries=len(usable),
        n_rows=sum(len(q.rows) for q in usable),
        grade_counts=grade_counts,
        scheme=cfg.weighting.scheme,
        propensity=prop,
        floor=cfg.propensity.floor,
        label_gain=tuple(int(g) for g in label_gain),
        weights=summary,
        exclusions=counts,
        query_ids=tuple(q.query_id for q in usable),
        query_hashes=tuple(sorted({q.query_hash for q in usable if q.query_hash is not None})),
        episode_ids=tuple(sorted(episodes)),
        min_queries=cfg.min_queries,
        config_sha256=config_sha256(cfg),
        row_segment_ids=row_segment_ids,
        rows_sha256=rows_sha256,
    )


def _impressions_until(
    impressions: Sequence[ImpressionRecord],
    profile: RankingProfile,
    cutoff: datetime,
    counts: Tier3Exclusions,
) -> dict[str, ImpressionRecord]:
    """``{query_id: impression}`` of all profiles up to the cutoff, duplicates resolved."""
    within = [r for r in impressions if r.timestamp <= cutoff]
    counts.impressions_after_cutoff = sum(
        1 for r in impressions if r.timestamp > cutoff and r.ranking_profile is profile
    )
    kept = {r.query_id: r for r in deduplicate_impressions(within)}
    counts.impressions_duplicate = sum(
        1 for r in within if kept[r.query_id].ranking_profile is profile
    ) - sum(1 for r in kept.values() if r.ranking_profile is profile)
    return kept


def _of_profile(
    impressions: Mapping[str, ImpressionRecord], query_id: str, profile: RankingProfile
) -> bool:
    record = impressions.get(query_id)
    return record is not None and record.ranking_profile is profile


def _last_records(records: Sequence[QueryLogRecord]) -> dict[str, QueryLogRecord]:
    return {r.query_id: r for r in sorted(records, key=lambda r: r.timestamp)}


def _join_query(
    impression: ImpressionRecord,
    record: QueryLogRecord | None,
    frame: TrainingFrame | None,
    grades: Mapping[tuple[str, str], int],
    seed_episode: str | None,
    no_action: int,
    gate: _Gate,
    counts: Tier3Exclusions,
) -> _Query | None:
    """Rules 2 to 5 for one impression; ``None`` (and a counted reason) if it is not usable."""
    from robosearch.ltr._logging.reader import NOT_DISPLAYED  # keeps the labeler import light

    if record is None:
        counts.queries_without_query_record += 1
        return None
    if record.ranking_profile is not impression.ranking_profile or (
        frame is not None and frame.ranking_profile != impression.ranking_profile.value
    ):
        counts.queries_profile_mismatch += 1
        return None
    if frame is None:
        counts.queries_missing_features += 1
        return None
    row_of = {candidate: i for i, candidate in enumerate(frame.candidate_ids)}
    if len(row_of) != len(frame.candidate_ids):
        raise ValueError(f"frame of query {frame.query_id!r} has duplicate candidate ids")
    if any(item.segment_id not in row_of for item in impression.items):
        counts.queries_missing_features += 1
        return None
    rank_of = {item.segment_id: item.rank for item in impression.items}
    for candidate, logged in zip(frame.candidate_ids, frame.rank_displayed.tolist(), strict=True):
        if logged != NOT_DISPLAYED and rank_of.get(candidate) != logged:
            counts.queries_rank_mismatch += 1
            return None
    try:
        parsed = [episode_of_segment_id(item.segment_id) for item in impression.items]
        example = (
            None
            if record.example_segment_id is None
            else episode_of_segment_id(record.example_segment_id)
        )
    except ValueError:
        counts.queries_bad_episode_id += 1
        return None
    if parsed != [item.episode_id for item in impression.items]:
        counts.queries_bad_episode_id += 1
        return None
    context = tuple(e for e in (seed_episode, example) if e)
    if any(e in gate.episodes for e in context):
        counts.queries_gate_seed += 1
        return None
    if not all(gate.in_train_fold(e) for e in context):
        counts.queries_heldout_seed += 1
        return None

    rrf = frame.rrf_position
    kept: list[tuple[int, str, int, int, int, str]] = []
    for item in impression.items:
        episode = item.episode_id
        if episode == seed_episode:
            counts.items_seed_episode += 1
        elif episode == example:
            counts.items_example_episode += 1
        elif episode in gate.episodes:
            counts.items_gate_episode += 1
        elif not gate.in_train_fold(episode):
            counts.items_heldout_fold += 1
        else:
            row = row_of[item.segment_id]
            grade = grades.get((impression.query_id, item.segment_id), no_action)
            kept.append((int(rrf[row]), item.segment_id, row, item.rank, grade, episode))
    if len({k[4] for k in kept}) < 2:
        counts.queries_without_pair += 1
        return None
    kept.sort()
    return _Query(
        query_id=impression.query_id,
        frame=frame,
        rows=tuple(k[2] for k in kept),
        rrf=tuple(k[0] for k in kept),
        ranks=tuple(k[3] for k in kept),
        grades=tuple(k[4] for k in kept),
        episodes=tuple(k[5] for k in kept),
        seed_episode=context[0] if context else "",
        context_episodes=context,
        query_hash=record.query_hash,
    )


def _training_set(
    usable: Sequence[_Query], cfg: Tier3Config, prop: Propensity, label_gain: Sequence[int]
) -> tuple[TrainingSet, WeightSummary]:
    sizes = np.asarray([len(q.rows) for q in usable], dtype=np.int64)
    y = np.asarray([g for q in usable for g in q.grades], dtype=np.int64)
    ranks = np.asarray([r for q in usable for r in q.ranks], dtype=np.int64)
    weighted = apply_weighting(
        sizes,
        y,
        ranks,
        scheme=cfg.weighting.scheme,
        eta=prop.eta,
        floor=cfg.propensity.floor,
        label_gain=label_gain,
    )
    x = np.concatenate(
        [q.frame.features[np.asarray(q.rows, dtype=np.int64)] for q in usable], axis=0
    )
    names = usable[0].frame.feature_names
    if any(q.frame.feature_names != names for q in usable):
        raise ValueError("frames disagree on the feature names")
    episodes = np.asarray([e for q in usable for e in q.episodes], dtype=np.str_)
    owners = [usable[int(i)] for i in weighted.query]  # the query of every output row
    seeds = np.asarray([q.seed_episode for q in owners], dtype=np.str_)
    query_ids = np.asarray(
        [
            q.query_id if s < 0 else f"{q.query_id}#{int(s)}"  # S3: one group per positive
            for q, s in zip(owners, weighted.subgroup, strict=True)
        ],
        dtype=np.str_,
    )
    rrf = np.asarray([p for q in usable for p in q.rrf], dtype=np.int64)
    take = weighted.rows
    training_set = TrainingSet(
        X=x[take],
        y=y[take],
        query_ids=query_ids,
        episode_ids=episodes[take],
        splits=np.asarray(["train"] * take.size, dtype=np.str_),
        weights=weighted.weight,
        seed_episode_ids=seeds,
        rank_pre=rrf[take],
        feature_names=names,
    )
    assert_no_episode_leak(training_set)
    return training_set, weighted.summary
