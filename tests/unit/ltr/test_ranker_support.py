"""Shared builders for the ``test_ranker*`` modules (no tests live here).

``trained_model`` fits a tiny LambdaMART model through the real ``ltr.trainer.train_profile`` on
the synthetic ``TrainingSet`` of ``test_trainer_support`` (cached per profile: training is the
slow part). ``retarget`` rebuilds a ``make_world`` query for another profile / query id.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from robosearch.ltr.feature_logger import FeatureLogger, FeatureLoggerConfig
from robosearch.ltr.trainer import TrainedModel, train_profile
from robosearch.schemas import CandidatePayload, QueryVectorKey, RankingProfile
from robosearch.search.ranker import QueryContext

from .test_feature_logger_support import World, make_world
from .test_trainer_support import make_config, make_training_set

__all__ = [
    "ManualClock",
    "WallClock",
    "logger_for",
    "make_query",
    "tied_payloads",
    "trained_model",
    "with_ids",
]

PROFILE = RankingProfile.sensor_anomaly_debug


@lru_cache(maxsize=8)
def trained_model(profile: RankingProfile = PROFILE, seed: int = 0) -> TrainedModel:
    """A small real model for ``profile`` (planted signal on ``cos_text_caption``)."""
    ts = make_training_set(seed=seed, queries={"train": 40, "val": 12, "test": 12})
    return train_profile(ts, profile, make_config(seed=3 + seed, num_boost_round=25))


@dataclass
class ManualClock:
    """Monotonic seconds + aware wall clock that only move when told to."""

    t: float = 1000.0
    wall: datetime = field(default_factory=lambda: datetime(2026, 11, 28, 9, 0, tzinfo=UTC))

    def monotonic(self) -> float:
        return self.t

    def now(self) -> datetime:
        return self.wall

    def advance(self, seconds: float) -> None:
        self.t += seconds
        self.wall += timedelta(seconds=seconds)


class WallClock:
    """The real clocks, in the callable shape the reranker takes."""

    monotonic: Callable[[], float] = staticmethod(time.monotonic)

    @staticmethod
    def now() -> datetime:
        return datetime.now(UTC)


def make_query(
    n: int = 12,
    *,
    query_id: str = "Q-1",
    profile: RankingProfile = PROFILE,
    seed: int = 0,
    id_prefix: str = "SEG",
    with_vectors: bool = True,
) -> tuple[QueryContext, list[CandidatePayload], World]:
    """A ``make_world`` query retargeted to ``profile`` (ctx, payloads, the world)."""
    world = make_world(
        n, query_id=query_id, seed=seed, id_prefix=id_prefix, with_vectors=with_vectors
    )
    plan = world.ctx.plan.model_copy(update={"ranking_profile": profile})
    vectors: dict[QueryVectorKey, np.ndarray] = dict(world.vectors)
    ctx = QueryContext(
        query_id=query_id,
        plan=plan,
        query_vectors=vectors,
        param_targets=dict(world.ctx.param_targets),
    )
    return ctx, world.payloads, world


def with_ids(payloads: list[CandidatePayload], ids: list[str]) -> list[CandidatePayload]:
    """Copies of ``payloads`` renamed to ``ids`` (same features, different segment ids)."""
    out: list[CandidatePayload] = []
    for payload, new_id in zip(payloads, ids, strict=True):
        segment = payload.segment.model_copy(update={"segment_id": new_id})
        out.append(payload.model_copy(update={"segment": segment}))
    return out


def tied_payloads(
    payloads: list[CandidatePayload], seed: int, levels: int = 3
) -> list[CandidatePayload]:
    """Payloads whose ``rrf_score`` takes only ``levels`` distinct values (many exact ties)."""
    rng = np.random.default_rng(seed)
    out: list[CandidatePayload] = []
    for payload in payloads:
        out.append(payload.model_copy(update={"rrf_score": float(rng.integers(0, levels)) / 60.0}))
    return out


def logger_for(root: Path, **overrides: object) -> FeatureLogger:
    """A real logger with a short flush interval and a roomy queue."""
    base: dict[str, object] = {"queue_max_items": 4096, "flush_interval_sec": 0.2}
    base.update(overrides)
    return FeatureLogger(root, FeatureLoggerConfig.model_validate(base))
