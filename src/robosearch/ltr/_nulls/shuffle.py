"""The within-query label shuffle (the negative control of ADR-0013 D-10.5 and the S family of
ADR-0019 D-3). It lives here, below ``retrain``, so the null ensemble can use it; ``ltr.retrain``
re-exports it under its old name."""

from __future__ import annotations

import numpy as np

from robosearch.ltr._training.dataset import TrainingSet

__all__ = ["shuffle_labels_within_query"]


def shuffle_labels_within_query(ts: TrainingSet, seed: int) -> TrainingSet:
    """The same set with the labels permuted inside every query (the negative control, D-10.5)."""
    rng = np.random.default_rng(seed)
    y = np.array(ts.y, copy=True)
    start = 0
    for size in ts.group_sizes().tolist():
        y[start : start + size] = rng.permutation(y[start : start + size])
        start += size
    return TrainingSet(
        X=ts.X,
        y=y,
        query_ids=ts.query_ids,
        episode_ids=ts.episode_ids,
        splits=ts.splits,
        weights=ts.weights,
        seed_episode_ids=ts.seed_episode_ids,
        rank_pre=ts.rank_pre,
        feature_names=ts.feature_names,
        spec_hash=ts.spec_hash,
    )
