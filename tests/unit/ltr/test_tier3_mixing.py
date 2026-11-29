"""Tier 1 + Tier 3 mixing and the choice of alpha (ADR-0008 D-8)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from robosearch.ltr.labeler import (
    InsufficientFeedbackError,
    Tier3Build,
    build_tier3_set,
    mix_tier1_tier3,
    select_alpha,
)
from robosearch.ltr.trainer import (
    SplitLeakError,
    TrainingSet,
    TrainingSetError,
    assert_no_episode_leak,
    train_profile,
    train_with_ablation,
)
from robosearch.schemas.ltr import RankingProfile, feature_names
from tests.unit.ltr.test_tier3_support import (
    CORPUS,
    CUTOFF,
    PROFILE,
    click_world,
    episode_in,
    tier3_config,
)
from tests.unit.ltr.test_trainer_support import make_config

GAIN = (0, 1, 3, 15, 63)
CFG = tier3_config()
TRAINER = make_config(label_gain=GAIN, relevance_threshold=3)
_NAMES = feature_names()


def _build(n_queries: int = 120, **kwargs: object) -> Tier3Build:
    inputs, _ = click_world(n_queries, seed=1)
    return build_tier3_set(
        inputs,
        PROFILE,
        tier3_config(**kwargs),
        training_corpus=CORPUS,
        cutoff=CUTOFF,
        label_gain=GAIN,
        gate_corpora=(),
        gate_episode_ids=(),
    )


def _tier1(
    counts: Sequence[tuple[str, int]] = (("train", 30), ("val", 12), ("test", 8)),
    candidates: int = 10,
    weight: float = 1.0,
) -> TrainingSet:
    """Tier 1-like frames whose episodes sit in the fold of their split."""
    rng = np.random.default_rng(9)
    x_rows: list[np.ndarray] = []
    cols: dict[str, list[object]] = {k: [] for k in ("y", "q", "e", "s", "seed", "pre")}
    used = {"train": 100, "val": 0, "test": 0}
    for split, n_queries in counts:
        for q in range(n_queries):
            grades = rng.choice(5, size=candidates, p=(0.4, 0.2, 0.15, 0.15, 0.1))
            x = rng.normal(size=(candidates, len(_NAMES)))
            x[:, _NAMES.index("cos_text_caption")] = grades / 4 + 0.2 * rng.normal(size=candidates)
            x_rows.append(x)
            seed_episode = episode_in(split, used[split])  # type: ignore[arg-type]
            for c in range(candidates):
                cols["y"].append(int(grades[c]))
                cols["q"].append(f"t1-{split}-{q}")
                cols["e"].append(episode_in(split, used[split] + 1 + c))  # type: ignore[arg-type]
                cols["s"].append(split)
                cols["seed"].append(seed_episode)
                cols["pre"].append(c + 1)
            used[split] += candidates + 1
    n = len(cols["y"])
    return TrainingSet(
        X=np.vstack(x_rows),
        y=np.asarray(cols["y"], np.int64),
        query_ids=np.asarray(cols["q"], np.str_),
        episode_ids=np.asarray(cols["e"], np.str_),
        splits=np.asarray(cols["s"], np.str_),
        weights=np.full(n, weight),
        seed_episode_ids=np.asarray(cols["seed"], np.str_),
        rank_pre=np.asarray(cols["pre"], np.int64),
    )


TIER1 = _tier1()


@pytest.mark.parametrize("alpha", [0.1, 0.3, 1.0])
def test_tier3_mass_is_alpha_times_the_tier1_mass(alpha: float) -> None:
    build = _build()
    tier3 = build.training_set
    assert tier3 is not None and tier3.weights is not None
    mixed = mix_tier1_tier3(TIER1, build, alpha, CFG)
    ts = mixed.training_set
    assert ts.weights is not None
    assert (mixed.n1, mixed.n3) == (30, build.n_queries)
    assert mixed.tier3_scale == pytest.approx(alpha * 30 / build.n_queries)
    feedback = np.char.startswith(ts.query_ids, "sim-")
    np.testing.assert_allclose(ts.weights[feedback], tier3.weights * mixed.tier3_scale)
    np.testing.assert_array_equal(ts.weights[~feedback], 1.0)
    # S2: the summed query mass of Tier 3 is alpha times that of the Tier 1 train queries
    masses = [w[0] for q, w in ts.by_query(ts.weights, "train").items() if q.startswith("sim-")]
    assert sum(masses) == pytest.approx(alpha * 30)
    assert mixed.tier1_fingerprint == TIER1.fingerprint()
    assert mixed.tier3_fingerprint == tier3.fingerprint()


def test_tier1_test_rows_are_dropped_and_val_is_tier1_only() -> None:
    build = _build()
    ts = mix_tier1_tier3(TIER1, build, 0.3, CFG).training_set
    assert set(ts.splits) == {"train", "val"}
    assert ts.n_queries("val") == 12
    assert all(q.startswith("t1-val-") for q in ts.query_ids[ts.split_mask("val")])
    assert ts.n_queries("train") == 30 + build.n_queries
    assert_no_episode_leak(ts)


def test_s3_groups_scale_with_n3_counted_before_splitting() -> None:
    build = _build(weighting={"scheme": "S3"})
    tier3 = build.training_set
    assert tier3 is not None and tier3.n_queries() > build.n_queries
    mixed = mix_tier1_tier3(TIER1, build, 1.0, CFG)
    assert mixed.n3 == build.n_queries
    ts = mixed.training_set
    assert ts.weights is not None
    masses = [w[0] for q, w in ts.by_query(ts.weights, "train").items() if q.startswith("sim-")]
    assert sum(masses) == pytest.approx(30.0)  # the groups of one query add up to its mass


def test_tier1_weights_are_one_whatever_the_frames_hold() -> None:
    mixed = mix_tier1_tier3(_tier1(weight=7.0), _build(), 0.1, CFG).training_set
    assert mixed.weights is not None
    np.testing.assert_array_equal(mixed.weights[np.char.startswith(mixed.query_ids, "t1-")], 1.0)


def test_refusals() -> None:
    build = _build()
    with pytest.raises(ValueError, match="grid"):
        mix_tier1_tier3(TIER1, build, 0.5, CFG)
    short = _build(min_queries=10_000)
    with pytest.raises(InsufficientFeedbackError, match="usable"):
        mix_tier1_tier3(TIER1, short, 0.1, CFG)
    with pytest.raises(TrainingSetError, match="train and val"):
        mix_tier1_tier3(_tier1((("train", 5),)), build, 0.1, CFG)
    no_rank = TrainingSet(
        X=TIER1.X,
        y=TIER1.y,
        query_ids=TIER1.query_ids,
        episode_ids=TIER1.episode_ids,
        splits=TIER1.splits,
    )
    with pytest.raises(TrainingSetError, match="rank_pre"):
        mix_tier1_tier3(no_rank, build, 0.1, CFG)


def test_a_tier1_set_split_differently_is_refused() -> None:
    """Tier 3 must never train on a Tier 1 val episode: the folds are checked, not assumed."""
    moved = np.array(TIER1.splits, copy=True)
    moved[moved == "val"] = "train"
    moved[np.char.startswith(TIER1.query_ids, "t1-train-")] = "val"
    swapped = TrainingSet(
        X=TIER1.X,
        y=TIER1.y,
        query_ids=TIER1.query_ids,
        episode_ids=TIER1.episode_ids,
        splits=moved,
        seed_episode_ids=TIER1.seed_episode_ids,
        rank_pre=TIER1.rank_pre,
    )
    with pytest.raises(SplitLeakError, match="fold"):
        mix_tier1_tier3(swapped, _build(), 0.1, CFG)


def test_select_alpha_takes_the_best_val_ndcg_and_is_deterministic() -> None:
    build = _build()
    first = select_alpha(TIER1, build, PROFILE, TRAINER, CFG)
    again = select_alpha(TIER1, build, PROFILE, TRAINER, CFG)
    assert first.metric == "ndcg@10"
    assert list(first.val_scores) == [0.1, 0.3, 1.0]
    best = max(first.val_scores.values())
    assert first.alpha == min(a for a, v in first.val_scores.items() if v == best)
    assert first.alpha == first.mixed.alpha
    assert first.model.metrics["val"]["ndcg@10"] == best
    assert "test" not in first.model.metrics
    assert first.val_scores == again.val_scores
    assert first.model.model_text() == again.model.model_text()
    # the masked twin trains from the same mixed set
    pair = train_with_ablation(first.mixed.training_set, PROFILE, TRAINER)
    assert pair.masked.dataset_fingerprint == first.model.dataset_fingerprint
    assert (
        train_profile(first.mixed.training_set, PROFILE, TRAINER).model_text()
        == pair.full.model_text()
    )


def test_select_alpha_tie_keeps_the_smallest() -> None:
    constant = make_config(label_gain=GAIN, num_boost_round=1, early_stopping_rounds=1)
    tier1 = _tier1()
    x = np.zeros_like(tier1.X)  # no feature varies: every alpha ranks identically
    flat = TrainingSet(
        X=x,
        y=tier1.y,
        query_ids=tier1.query_ids,
        episode_ids=tier1.episode_ids,
        splits=tier1.splits,
        seed_episode_ids=tier1.seed_episode_ids,
        rank_pre=tier1.rank_pre,
    )
    result = select_alpha(flat, _build(), PROFILE, constant, CFG)
    assert len(set(result.val_scores.values())) == 1
    assert result.alpha == 0.1


def test_select_alpha_refuses_other_gains_or_profiles() -> None:
    build = _build()
    with pytest.raises(ValueError, match="label_gain"):
        select_alpha(TIER1, build, PROFILE, make_config(label_gain=(0, 1, 3, 7, 15)), CFG)
    with pytest.raises(ValueError, match="build is for"):
        select_alpha(TIER1, build, RankingProfile.scene_discovery, TRAINER, CFG)


def test_a_model_trained_on_feedback_recovers_the_planted_preference() -> None:
    build = _build(300)
    mixed = mix_tier1_tier3(TIER1, build, 1.0, CFG)
    model = train_profile(mixed.training_set, PROFILE, TRAINER)
    gain = model.feature_importance()
    assert max(gain, key=lambda f: gain[f]) == "cos_text_caption"
