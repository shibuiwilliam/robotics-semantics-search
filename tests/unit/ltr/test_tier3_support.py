"""Shared helpers of the ``test_tier3_*`` modules (no tests live here).

Synthetic logs of the Tier 3 builder: deterministic episode ids in a chosen fold of the Tier 1
split, search-log frames, impressions, query records, feedback events and a small click world
(ground-truth grades -> ADR-0008 D-9 clicks -> feedback events).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.tier1_splits import Split, episode_split
from robosearch.ltr._labels.tier3_clicks import ClickModel, simulate_actions
from robosearch.ltr._labels.tier3_config import Tier3Config, load_tier3_config
from robosearch.ltr._labels.tier3_dataset import Tier3Inputs
from robosearch.ltr._logging.reader import NOT_DISPLAYED, TrainingFrame
from robosearch.schemas.feature_log import QueryLogRecord
from robosearch.schemas.feedback import (
    EntryPoint,
    FeedbackAction,
    FeedbackEvent,
    ImpressionItem,
    ImpressionRecord,
)
from robosearch.schemas.ltr import RankingProfile, feature_names, feature_spec_hash
from robosearch.schemas.search import ParsedSearchPlan

__all__ = [
    "CORPUS",
    "CUTOFF",
    "PROFILE",
    "T0",
    "LoggedQuery",
    "click_world",
    "concat",
    "episode_in",
    "event",
    "logged_query",
    "segment",
    "tier3_config",
]

PROFILE: Final[RankingProfile] = RankingProfile.sensor_anomaly_debug
CORPUS: Final[str] = "bench-train"
T0: Final[datetime] = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
CUTOFF: Final[datetime] = T0 + timedelta(days=2)
_NAMES: Final[tuple[str, ...]] = feature_names()
_ALPHABET: Final[str] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def tier3_config(**updates: object) -> Tier3Config:
    """The repository's tier3.yaml with a small ``min_queries`` (and optional overrides)."""
    raw = load_tier3_config().model_dump(mode="json")
    raw["min_queries"] = 1
    raw.update(updates)
    return Tier3Config.model_validate(raw)


def episode_in(split: Split, index: int) -> str:
    """The ``index``-th synthetic episode ULID whose fold (5 folds, seed 0) is ``split``."""
    found = -1
    n = 0
    while True:
        digits = "".join(_ALPHABET[(n >> shift) & 31] for shift in (15, 10, 5, 0))
        episode = f"01JDK3M9Q2R7T5V8X1ZB4C{digits}"
        if episode_split(episode, 5, 0) == split:
            found += 1
            if found == index:
                return episode
        n += 1


def segment(episode: str, n: int = 0) -> str:
    return f"{episode}:sliding_2s:{n:04d}"


@dataclass(frozen=True, slots=True, eq=False)
class LoggedQuery:
    """The three log records of one served query."""

    frame: TrainingFrame
    impression: ImpressionRecord
    record: QueryLogRecord


def logged_query(
    query_id: str,
    shown: Sequence[str],
    *,
    not_shown: Sequence[str] = (),
    profile: RankingProfile = PROFILE,
    corpus: str = CORPUS,
    example: str | None = None,
    at: datetime = T0,
    rrf: Sequence[float] | NDArray[np.float64] | None = None,
    model_rank: Sequence[int] | None = None,
    features: NDArray[np.float64] | None = None,
) -> LoggedQuery:
    """A query that displayed ``shown`` (in that order) out of ``shown + not_shown`` candidates.

    ``rrf`` / ``model_rank`` / ``features`` are per candidate in ``shown + not_shown`` order;
    ``model_rank`` is the logged ``rank_pre_postprocess`` (default: that order, a model-mode log).
    Like ``iter_training_frames``, the frame orders its candidates by ``rank_pre_postprocess``.
    """
    candidates = [*shown, *not_shown]
    n = len(candidates)
    digest = hashlib.sha256(query_id.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    x = rng.normal(size=(n, len(_NAMES))) if features is None else np.array(features, np.float64)
    scores = rng.uniform(size=n) if rrf is None else np.asarray(rrf, np.float64)
    x[:, _NAMES.index("rrf_rank_score")] = scores
    pre = np.asarray(
        range(1, n + 1) if model_rank is None else model_rank,
        dtype=np.int64,
    )
    displayed = np.asarray(
        [*range(1, len(shown) + 1), *[NOT_DISPLAYED] * len(not_shown)], dtype=np.int64
    )
    order = np.argsort(pre, kind="stable")
    frame = TrainingFrame(
        query_id=query_id,
        ranking_profile=profile.value,
        model_version=None,
        candidate_ids=tuple(candidates[i] for i in order.tolist()),
        feature_names=_NAMES,
        features=x[order],
        rank_pre_postprocess=pre[order],
        rank_displayed=displayed[order],
        weights=np.ones(n),
    )
    impression = ImpressionRecord(
        query_id=query_id,
        timestamp=at,
        entry_point=EntryPoint.search,
        ranking_profile=profile,
        model_version=None,
        corpus_name=corpus,
        items=tuple(
            ImpressionItem(segment_id=s, episode_id=s.split(":")[0], rank=r)
            for r, s in enumerate(shown, start=1)
        ),
    )
    record = QueryLogRecord(
        query_id=query_id,
        timestamp=at,
        ranking_profile=profile,
        plan=ParsedSearchPlan(ranking_profile=profile),
        example_segment_id=example,
        query_text=f"text of {query_id}",
        query_hash=hashlib.sha256(f"text of {query_id}".encode()).hexdigest(),
        manifest_feature_spec_hash=feature_spec_hash(),
    )
    return LoggedQuery(frame=frame, impression=impression, record=record)


def event(
    query_id: str,
    segment_id: str,
    action: FeedbackAction,
    watched: float | None = None,
    *,
    at: datetime = T0 + timedelta(minutes=5),
    event_id: str | None = None,
) -> FeedbackEvent:
    key = f"{query_id}|{segment_id}|{action.value}|{watched}|{at.isoformat()}"
    if action is FeedbackAction.play and watched is None:
        watched = 3.0
    return FeedbackEvent(
        event_id=event_id or hashlib.sha256(key.encode()).hexdigest()[:32],
        query_id=query_id,
        segment_id=segment_id,
        action=action,
        watched_sec=watched,
        received_at=at,
    )


def concat(
    queries: Sequence[LoggedQuery],
    events: Sequence[FeedbackEvent] = (),
    seeds: dict[str, str] | None = None,
) -> Tier3Inputs:
    return Tier3Inputs(
        impressions=[q.impression for q in queries],
        events=list(events),
        queries=[q.record for q in queries],
        frames=[q.frame for q in queries],
        seed_episode_ids=seeds or {},
    )


def click_world(
    n_queries: int, *, seed: int = 0, n_candidates: int = 12, n_shown: int = 8
) -> tuple[Tier3Inputs, dict[tuple[str, str], int]]:
    """Simulated users on ``n_queries`` queries; returns the logs and the ground-truth grades.

    The feature ``cos_text_caption`` follows the true grade (plus noise), the displayed order is
    the (uninformative) RRF order, and the clicks follow ADR-0008 D-9 with ``eta_true = 1``.
    """
    rng = np.random.default_rng(seed)
    model = ClickModel()
    planted = _NAMES.index("cos_text_caption")
    queries: list[LoggedQuery] = []
    events: list[FeedbackEvent] = []
    truth: dict[tuple[str, str], int] = {}
    for q in range(n_queries):
        qid = f"sim-{seed}-{q:05d}"
        segments = [segment(episode_in("train", c), q) for c in range(n_candidates)]
        grades = rng.choice(5, size=n_candidates, p=(0.4, 0.2, 0.15, 0.15, 0.1))
        x = rng.normal(size=(n_candidates, len(_NAMES)))
        x[:, planted] = grades / 4.0 + 0.2 * rng.normal(size=n_candidates)
        rrf = rng.uniform(size=n_candidates)
        order = np.argsort(-rrf, kind="stable")
        ranked = [int(i) for i in order]
        logged = logged_query(
            qid,
            [segments[i] for i in ranked[:n_shown]],
            not_shown=[segments[i] for i in ranked[n_shown:]],
            rrf=rrf[order],
            features=x[order],
            at=T0 + timedelta(seconds=q),
        )
        queries.append(logged)
        shown = order[:n_shown]
        actions = simulate_actions(grades[shown], np.arange(1, n_shown + 1), rng, model)
        for k, i in enumerate(ranked[:n_shown]):
            sid = segments[i]
            truth[(qid, sid)] = int(grades[i])
            at = T0 + timedelta(seconds=q + 60)
            if actions.clicked[k]:
                watched = 3.0 if actions.long_play[k] else 0.5
                events.append(event(qid, sid, FeedbackAction.play, watched, at=at))
            if actions.bookmarked[k]:
                events.append(event(qid, sid, FeedbackAction.bookmark, at=at))
            if actions.exported[k]:
                events.append(event(qid, sid, FeedbackAction.export, at=at))
    return concat(queries, events), truth
