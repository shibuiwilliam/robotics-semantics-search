"""Tier 1 + Tier 3 mixing and the choice of ``alpha`` (ADR-0008 D-8).

The mixed set holds:

* the ``train`` rows of the incumbent's Tier 1 frames, weight 1;
* the Tier 1 ``val`` rows, weight 1 (early stopping, config search and ``alpha`` use them only);
* every Tier 3 row (split ``train``) with its D-6/D-5 weight times ``alpha * N1 / N3``, where
  ``N1`` is the number of Tier 1 train queries and ``N3`` the number of usable Tier 3 queries
  before any S3 splitting.

The Tier 1 ``test`` rows are dropped here and no gate set is read. Train the candidate and its
masked twin from the SAME mixed set (``train_with_ablation``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from robosearch.ltr._labels.tier1_splits import Split, episode_split
from robosearch.ltr._labels.tier3_config import Tier3Config
from robosearch.ltr._labels.tier3_dataset import Tier3Build
from robosearch.ltr._training.dataset import (
    SplitLeakError,
    TrainingSet,
    TrainingSetError,
    assert_no_episode_leak,
)
from robosearch.schemas.ltr import RankingProfile

if TYPE_CHECKING:
    from robosearch.ltr._training.config import TrainerConfig
    from robosearch.ltr._training.model import TrainedModel

__all__ = [
    "AlphaSelection",
    "InsufficientFeedbackError",
    "MixedTrainingSet",
    "mix_tier1_tier3",
    "select_alpha",
]


class InsufficientFeedbackError(ValueError):
    """The Tier 3 build has too few usable queries: no candidate may be trained (D-8)."""


@dataclass(frozen=True, eq=False)
class MixedTrainingSet:
    training_set: TrainingSet
    alpha: float
    n1: int
    """Tier 1 train queries."""
    n3: int
    """Usable Tier 3 queries (before S3 splitting)."""
    tier3_scale: float
    """``alpha * n1 / n3``."""
    tier1_fingerprint: str
    tier3_fingerprint: str


@dataclass(frozen=True, eq=False)
class AlphaSelection:
    """The chosen mixed set, its full model and the VAL metric of every grid value."""

    alpha: float
    metric: str
    val_scores: Mapping[float, float]
    mixed: MixedTrainingSet
    model: TrainedModel


def mix_tier1_tier3(
    tier1: TrainingSet, build: Tier3Build, alpha: float, cfg: Tier3Config
) -> MixedTrainingSet:
    """Concatenate Tier 1 train + val with the Tier 3 rows scaled by ``alpha * N1 / N3``.

    ``tier1`` is the frames set of ``build.profile``; ``alpha`` must be a value of
    ``cfg.mixing.alphas``. Refuses (:class:`SplitLeakError`) Tier 1 rows whose episodes do not sit
    in the fold of their split under ``cfg.splits`` and any episode shared between train and val.
    """
    tier3 = build.training_set
    if build.status != "ok" or tier3 is None:
        raise InsufficientFeedbackError(
            f"{build.profile.value}: {build.n_queries} usable Tier 3 queries "
            f"(need {build.min_queries}); status {build.status}"
        )
    if alpha not in cfg.mixing.alphas:
        raise ValueError(f"alpha {alpha!r} is not in the grid {list(cfg.mixing.alphas)}")
    if tier1.rank_pre is None:
        raise TrainingSetError("the Tier 1 set has no rank_pre column (RRF baseline order)")
    keep = tier1.select(tier1.split_mask("train") | tier1.split_mask("val"))
    n1 = keep.n_queries("train")
    if n1 == 0 or keep.n_queries("val") == 0:
        raise TrainingSetError("the Tier 1 set needs train and val queries")
    _check_folds(keep, cfg)
    shared = sorted(set(keep.query_ids.tolist()) & set(tier3.query_ids.tolist()))
    if shared:
        raise TrainingSetError(f"query ids used by both Tier 1 and Tier 3: {shared[:5]}")
    assert keep.rank_pre is not None
    assert tier3.rank_pre is not None and tier3.weights is not None
    scale = alpha * n1 / build.n_queries
    mixed = TrainingSet(
        X=np.concatenate((keep.X, tier3.X)),
        y=np.concatenate((keep.y, tier3.y)),
        query_ids=np.concatenate((keep.query_ids, tier3.query_ids)),
        episode_ids=np.concatenate((keep.episode_ids, tier3.episode_ids)),
        splits=np.concatenate((keep.splits, tier3.splits)),
        weights=np.concatenate((np.ones(keep.n_rows), tier3.weights * scale)),
        seed_episode_ids=np.concatenate((_seeds(keep), _seeds(tier3))),
        rank_pre=np.concatenate((keep.rank_pre, tier3.rank_pre)),
    )
    assert_no_episode_leak(mixed)
    return MixedTrainingSet(
        training_set=mixed,
        alpha=float(alpha),
        n1=n1,
        n3=build.n_queries,
        tier3_scale=scale,
        tier1_fingerprint=tier1.fingerprint(),
        tier3_fingerprint=tier3.fingerprint(),
    )


def _seeds(ts: TrainingSet) -> np.ndarray[tuple[int], np.dtype[np.str_]]:
    if ts.seed_episode_ids is None:
        return np.asarray([""] * ts.n_rows, dtype=np.str_)
    return ts.seed_episode_ids


def _check_folds(ts: TrainingSet, cfg: Tier3Config) -> None:
    """Every Tier 1 episode (candidate or seed) sits in the fold its split claims."""
    seeds = _seeds(ts)
    pairs: set[tuple[str, Split]] = set()
    for split in ("train", "val"):
        mask = ts.split_mask(split)
        for episode in (*ts.episode_ids[mask].tolist(), *seeds[mask].tolist()):
            if episode:
                pairs.add((episode, split))
    wrong = sorted(
        f"{episode} ({split})"
        for episode, split in pairs
        if episode_split(episode, cfg.splits.n_folds, cfg.splits.seed) != split
    )
    if wrong:
        raise SplitLeakError(
            f"{len(wrong)} Tier 1 episode(s) are not in the fold of their split under "
            f"n_folds={cfg.splits.n_folds}, seed={cfg.splits.seed}, e.g. {wrong[:3]}"
        )


def select_alpha(
    tier1: TrainingSet,
    build: Tier3Build,
    profile: RankingProfile,
    trainer_cfg: TrainerConfig,
    cfg: Tier3Config,
) -> AlphaSelection:
    """Train the full model per grid ``alpha``; best Tier 1 VAL NDCG@k wins (ties: smallest).

    ``k`` is ``trainer_cfg.early_stopping_at``; the value is the trainer's reported val metric
    (the val rows are Tier 1 only). ``trainer_cfg.label_gain`` must be the table the build's
    weights were computed with.
    """
    from robosearch.ltr._training.model import train_profile  # lazy: imports LightGBM

    if build.profile is not profile:
        raise ValueError(f"build is for {build.profile.value!r}, not {profile.value!r}")
    if tuple(trainer_cfg.label_gain) != build.label_gain:
        raise ValueError(
            f"trainer label_gain {list(trainer_cfg.label_gain)} differs from the one of the "
            f"Tier 3 weights {list(build.label_gain)}"
        )
    metric = f"ndcg@{trainer_cfg.early_stopping_at}"
    scores: dict[float, float] = {}
    best: tuple[float, MixedTrainingSet, TrainedModel] | None = None
    for alpha in cfg.mixing.alphas:  # increasing, so a tie keeps the smallest
        mixed = mix_tier1_tier3(tier1, build, alpha, cfg)
        model = train_profile(mixed.training_set, profile, trainer_cfg)
        score = model.metrics["val"][metric]
        scores[alpha] = score
        if best is None or score > best[0]:
            best = (score, mixed, model)
    assert best is not None
    return AlphaSelection(
        alpha=best[1].alpha, metric=metric, val_scores=scores, mixed=best[1], model=best[2]
    )
