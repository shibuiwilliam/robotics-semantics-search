"""Shared helpers of the ``test_trainer*`` modules (no tests live here).

``make_training_set`` builds a synthetic ranking problem with a PLANTED signal: the feature
``cos_text_caption`` predicts the grade (grade / 4 + noise), every other feature (including the
RRF score, so the RRF baseline is a random ranking) is noise. Episodes are unique per split, so
the set is leak-free by construction.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from robosearch.ltr.trainer import LGBMParams, SearchConfig, TrainerConfig, TrainingSet
from robosearch.schemas.ltr import feature_names

__all__ = ["PLANTED", "make_config", "make_training_set"]

PLANTED: Final[str] = "cos_text_caption"
GRADE_P: Final[tuple[float, ...]] = (0.35, 0.25, 0.18, 0.13, 0.09)


def make_training_set(
    *,
    seed: int = 0,
    queries: dict[str, int] | None = None,
    candidates: int = 24,
    noise: float = 0.25,
    with_seed_episodes: bool = True,
) -> TrainingSet:
    """Synthetic ``TrainingSet``; ``queries`` maps split -> number of queries."""
    counts = queries or {"train": 60, "val": 20, "test": 60}
    rng = np.random.default_rng(seed)
    names = feature_names()
    col = {n: i for i, n in enumerate(names)}
    rows_x: list[np.ndarray] = []
    y: list[int] = []
    qids: list[str] = []
    eids: list[str] = []
    splits: list[str] = []
    seeds: list[str] = []
    rank_pre: list[int] = []
    for split, nq in counts.items():
        for q in range(nq):
            qid = f"{split}-q{q}"
            grades = rng.choice(5, size=candidates, p=GRADE_P)
            if not (grades >= 2).any():
                grades[0] = 3
            x = rng.normal(size=(candidates, len(names)))
            x[:, col[PLANTED]] = grades / 4.0 + noise * rng.normal(size=candidates)
            x[:, col["rrf_rank_score"]] = rng.uniform(0.0, 1.0, size=candidates)
            order = np.argsort(-x[:, col["rrf_rank_score"]], kind="stable")
            rank = np.empty(candidates, np.int64)
            rank[order] = np.arange(1, candidates + 1)
            for c in range(candidates):
                rows_x.append(x[c])
                y.append(int(grades[c]))
                qids.append(qid)
                eids.append(f"{split}-ep{q}-{c}")
                splits.append(split)
                seeds.append(f"{split}-seed{q}" if with_seed_episodes else "")
                rank_pre.append(int(rank[c]))
    return TrainingSet(
        X=np.vstack(rows_x),
        y=np.asarray(y, np.int64),
        query_ids=np.asarray(qids, np.str_),
        episode_ids=np.asarray(eids, np.str_),
        splits=np.asarray(splits, np.str_),
        seed_episode_ids=np.asarray(seeds, np.str_) if with_seed_episodes else None,
        rank_pre=np.asarray(rank_pre, np.int64),
    )


def make_config(**overrides: object) -> TrainerConfig:
    """Small, fast, single-threaded config (sub-sampling ON so seeds matter)."""
    base: dict[str, object] = {
        "seed": 3,
        "num_threads": 1,
        "num_boost_round": 60,
        "early_stopping_rounds": 15,
        "params": LGBMParams(
            num_leaves=7,
            min_data_in_leaf=10,
            learning_rate=0.1,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
        ),
        "search": SearchConfig(max_configs=1),
    }
    base.update(overrides)
    return TrainerConfig.model_validate({k: v for k, v in base.items()})
