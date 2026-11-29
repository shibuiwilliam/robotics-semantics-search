"""P4-08 acceptance: logs written during simulated sessions retrain a model that recovers the
click model's ranking preference.

The server is the planted in-memory one: it ranks by a weak signal (the logged RRF order) while an
informative feature is also logged, through the production reranker, feature logger and feedback
sink. Only Tier 3 rows (clicks, IPW) are trained on; validation and test rows carry ground-truth
grades of held-out episodes. Synthetic: it shows the plumbing, not real relevance.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_rules import label_vector
from robosearch.ltr._labels.tier1_splits import Split
from robosearch.ltr._labels.tier3_dataset import Tier3Inputs, build_tier3_set
from robosearch.ltr._simulation.world import build_query_pool
from robosearch.ltr.feature_logger import iter_training_frames, read_query_log
from robosearch.ltr.features import compute_features
from robosearch.ltr.feedback_log import read_events, read_impressions
from robosearch.ltr.simulation import SimulationSetup, load_seed_episode_ids, run_simulation
from robosearch.ltr.trainer import TrainingSet, train_profile
from robosearch.schemas import feature_names

from .test_simulation_support import (
    MINING,
    ServerLogs,
    documents,
    fake_server,
    planted_payload,
    query_context,
    setup_for,
    sim_config,
)
from .test_tier3_support import tier3_config
from .test_trainer_support import make_config

F64 = NDArray[np.float64]
NAMES = feature_names()


def _heldout(
    setup: SimulationSetup, queries: list[LabeledQuery], split: Split, seed: int
) -> list[tuple[str, F64, NDArray[np.int64], list[str]]]:
    """Per query: 24 segments of ``split`` episodes with logged-like features and TRUE grades."""
    docs = documents()
    table = setup.table
    in_split = table.split_of_segments(5, 0) == split
    out: list[tuple[str, F64, NDArray[np.int64], list[str]]] = []
    for n, query in enumerate(queries):
        grades = label_vector(query, table, setup.tier1).astype(np.int64)
        rng = np.random.default_rng([seed, n])
        positive = np.flatnonzero(in_split & (grades >= 1))
        some = rng.choice(positive, size=min(8, positive.size), replace=False)
        rest = np.setdiff1d(np.flatnonzero(in_split), some)
        picked = np.concatenate([some, rng.choice(rest, 24 - some.size, replace=False)])
        ctx = query_context(f"{split}-{n}", query, docs)
        rows: list[list[float]] = []
        episodes: list[str] = []
        for index in picked:
            doc = docs[str(table.segment_ids[index])]
            features = compute_features(ctx, planted_payload(doc, int(grades[index]), rng))
            rows.append([features[name] for name in NAMES])
            episodes.append(doc.episode_id)
        out.append((f"{split}-{n}", np.array(rows), grades[picked], episodes))
    return out


def _ndcg(scores: F64, grades: NDArray[np.int64]) -> float | None:
    gains = np.exp2(grades) - 1.0
    if gains.max() == 0.0:
        return None
    discount = 1.0 / np.log2(np.arange(2, 12))
    top = np.argsort(-scores, kind="stable")[:10]
    ideal = np.sort(gains)[::-1][:10]
    return float(np.dot(gains[top], discount[: top.size]) / np.dot(ideal, discount[: ideal.size]))


def test_logs_of_simulated_sessions_retrain_a_model_with_the_click_preference(
    tmp_path: Path,
) -> None:
    config = sim_config(
        queries_per_profile=200,
        feedback={"profiles": ["training_data_mining"], "sessions_per_profile": 900},
    )
    setup = setup_for(tmp_path, config)
    settings_root = tmp_path / "data"
    from robosearch.settings import Settings

    settings = Settings(data_dir=settings_root)
    logs = ServerLogs.open(settings)
    try:
        server = fake_server(setup, logs=logs)
        result = run_simulation(server, setup, streams=("feedback",))
    finally:
        logs.close()
    assert result.manifest.status == "complete", result.problems

    build = build_tier3_set(
        Tier3Inputs(
            impressions=read_impressions(logs.feedback_root),
            events=read_events(logs.feedback_root),
            queries=read_query_log(logs.search_root),
            frames=list(iter_training_frames(logs.search_root)),
            seed_episode_ids=load_seed_episode_ids([setup.run_dir]),
        ),
        MINING,
        tier3_config(),
        training_corpus="synthetic",
        cutoff=datetime.now(UTC),
        label_gain=(0, 1, 3, 15, 63),
        gate_corpora=(),
        gate_episode_ids=(),
    )
    assert build.status == "ok" and build.training_set is not None
    assert build.n_queries >= 200, build.exclusions.to_json()
    tier3 = build.training_set

    pool = build_query_pool(
        setup.table, setup.tier1, profiles=(MINING,), per_profile=200, seed=77,
        n_folds=5, fold_seed=0,
    )  # fmt: skip
    queries = list(pool[MINING])
    val = _heldout(setup, queries[:40], "val", seed=1)
    test = _heldout(setup, queries[40:100], "test", seed=2)
    assert len(val) == 40 and len(test) >= 40

    rows = [(qid, x, y, eps) for qid, x, y, eps in val]
    assert tier3.weights is not None and tier3.rank_pre is not None
    assert tier3.seed_episode_ids is not None
    n_val = sum(len(y) for _, _, y, _ in rows)
    combined = TrainingSet(
        X=np.concatenate([tier3.X, *[x for _, x, _, _ in rows]]),
        y=np.concatenate([tier3.y, *[y for _, _, y, _ in rows]]),
        query_ids=np.concatenate(
            [tier3.query_ids, *[np.array([q] * len(y)) for q, _, y, _ in rows]]
        ),
        episode_ids=np.concatenate([tier3.episode_ids, *[np.array(e) for _, _, _, e in rows]]),
        splits=np.concatenate([tier3.splits, np.array(["val"] * n_val)]),
        weights=np.concatenate([tier3.weights, np.ones(n_val)]),
        seed_episode_ids=np.concatenate([tier3.seed_episode_ids, np.array([""] * n_val)]),
        rank_pre=np.concatenate([tier3.rank_pre, np.ones(n_val, dtype=np.int64)]),
    )
    model = train_profile(combined, MINING, make_config(num_boost_round=80))

    rrf = NAMES.index("rrf_rank_score")
    scored = [(_ndcg(model.predict(x), y), _ndcg(x[:, rrf], y)) for _, x, y, _ in test]
    pairs = np.array([(m, r) for m, r in scored if m is not None and r is not None])
    assert pairs.shape[0] >= 40
    model_ndcg, rrf_ndcg = pairs.mean(axis=0)
    assert model_ndcg - rrf_ndcg >= 0.15, (model_ndcg, rrf_ndcg)
    # the scores follow the grades the simulated user was clicking on
    all_scores = np.concatenate([model.predict(x) for _, x, _, _ in test])
    all_grades = np.concatenate([y for _, _, y, _ in test])
    means = [float(all_scores[all_grades == g].mean()) for g in np.unique(all_grades)]
    assert means == sorted(means), means
    gain = dict(zip(model.used_features, model.booster.feature_importance("gain"), strict=True))
    assert max(gain, key=lambda name: gain[name]) == "bm25_caption"  # the planted signal
