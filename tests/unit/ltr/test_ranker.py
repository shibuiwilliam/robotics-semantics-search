"""Contract tests of ``LTRReranker`` (ADR-0001 / ADR-0010): scoring, order, modes, startup."""

from __future__ import annotations

import ast
import dataclasses
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr import ranker as ranker_module
from robosearch.ltr.features import compute_feature_matrix
from robosearch.ltr.ranker import LTRReranker, RankerConfigError, RerankerError, model_version_of
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    CandidatePayload,
    RankingProfile,
    feature_names,
    feature_spec_hash,
)
from robosearch.search.ranker import IdentityReranker, QueryContext, Reranker

from .test_ranker_support import (
    PROFILE,
    make_query,
    tied_payloads,
    trained_model,
    with_ids,
)

P = RankingProfile


def _ids(ranked: list[Any]) -> list[str]:
    return [r.candidate_id for r in ranked]


def test_is_a_reranker_without_logger_or_models() -> None:
    reranker = LTRReranker()
    assert isinstance(reranker, Reranker)
    ctx, payloads, _ = make_query()
    out = reranker.rerank(ctx, payloads)
    assert len(out) == len(payloads)
    reranker.finalize(ctx, [r.candidate_id for r in out][:3])  # no logger: a no-op
    reranker.close()


@pytest.mark.parametrize("seed", range(8))
def test_log_only_mode_equals_identity_reranker(seed: int) -> None:
    ctx, payloads, _ = make_query(30, seed=seed)
    payloads = tied_payloads(payloads, seed)
    rng = np.random.default_rng(seed)
    shuffled: list[CandidatePayload] = [payloads[int(i)] for i in rng.permutation(len(payloads))]
    expected = IdentityReranker().rerank(ctx, shuffled)
    for reranker in (
        LTRReranker(),  # no model for the profile: data-collection mode
        LTRReranker({PROFILE: trained_model()}, config={"log_only": True}),
    ):
        got = reranker.rerank(ctx, shuffled)
        assert [(r.candidate_id, r.score) for r in got] == [
            (r.candidate_id, r.score) for r in expected
        ]
        assert all(r.model_version is None for r in got)
        assert all(r.features is not None and tuple(r.features) == feature_names() for r in got)


def test_model_mode_scores_are_the_model_predictions_of_compute_features() -> None:
    model = trained_model()
    reranker = LTRReranker({PROFILE: model})
    ctx, payloads, _ = make_query(40, seed=3)
    got = reranker.rerank(ctx, payloads)
    names, matrix = compute_feature_matrix(ctx, payloads)
    assert names == feature_names()
    expected = dict(zip((p.segment_id for p in payloads), model.predict(matrix), strict=True))
    assert {r.candidate_id: r.score for r in got} == expected
    version = model_version_of(model)
    assert all(r.model_version == version for r in got)
    for r in got:
        assert r.features is not None
        source = next(p for p in payloads if p.segment_id == r.candidate_id)
        _, row = compute_feature_matrix(ctx, [source])
        assert list(r.features.values()) == row[0].tolist()


def test_every_candidate_exactly_once_sorted_desc_ties_by_rrf_then_id() -> None:
    model = trained_model()
    reranker = LTRReranker({PROFILE: model})
    ctx, payloads, _ = make_query(10, seed=1)
    # six copies of one payload under different ids => identical features => exact score ties
    base = payloads[0]
    ids = ["Z-9", "A-1", "M-5", "B-2", "Y-8", "C-3"]
    clones = with_ids([base] * len(ids), ids)
    pool = [*payloads[1:], *clones]
    got = reranker.rerank(ctx, pool)
    assert sorted(_ids(got)) == sorted(p.segment_id for p in pool)
    assert len(set(_ids(got))) == len(pool)
    rrf = {p.segment_id: p.rrf_score for p in pool}
    keys = [(-r.score, -rrf[r.candidate_id], r.candidate_id) for r in got]
    assert keys == sorted(keys)
    tied = [r.candidate_id for r in got if r.candidate_id in ids]
    assert tied == sorted(ids)  # identical clones (same score, same rrf_score) => ascending id
    assert len({r.score for r in got if r.candidate_id in ids}) == 1


@dataclasses.dataclass(frozen=True, eq=False)
class _ConstantModel(TrainedModel):
    """A real model whose every candidate scores exactly the same (a full tie)."""

    def predict(self, X: Any, *, num_threads: int | None = None) -> Any:
        return np.full(len(np.asarray(X)), 0.25, dtype=np.float64)


def _constant_model() -> TrainedModel:
    model = trained_model()
    fields = {f.name: getattr(model, f.name) for f in dataclasses.fields(TrainedModel)}
    return _ConstantModel(**fields)


@pytest.mark.parametrize("seed", range(4))
def test_fully_tied_model_scores_follow_the_identity_order(seed: int) -> None:
    """ADR-0009 D1.5: a score tie falls back to RRF position, then id == ``IdentityReranker``."""
    ctx, payloads, _ = make_query(30, seed=seed)
    payloads = tied_payloads(payloads, seed)
    rng = np.random.default_rng(seed)
    shuffled: list[CandidatePayload] = [payloads[int(i)] for i in rng.permutation(len(payloads))]
    got = LTRReranker({PROFILE: _constant_model()}).rerank(ctx, shuffled)
    assert {r.score for r in got} == {0.25}
    assert all(r.model_version is not None for r in got)
    assert _ids(got) == _ids(IdentityReranker().rerank(ctx, shuffled))
    assert len({p.rrf_score for p in shuffled}) > 1  # the tie-break really used the RRF score


def test_model_score_tie_is_broken_by_rrf_score_before_id() -> None:
    ctx, payloads, _ = make_query(4, seed=2)
    # ids sort opposite to the RRF order: the id-only rule would put "A" first
    ids = ["A", "B", "C", "D"]
    rrf = [0.01, 0.04, 0.02, 0.03]
    pool = [
        p.model_copy(update={"rrf_score": r})
        for p, r in zip(with_ids(payloads, ids), rrf, strict=True)
    ]
    got = LTRReranker({PROFILE: _constant_model()}).rerank(ctx, pool)
    assert _ids(got) == ["B", "D", "C", "A"]
    assert _ids(got) == _ids(IdentityReranker().rerank(ctx, pool))


@pytest.mark.parametrize("mode", ["model", "rrf"])
def test_duplicate_candidate_ids_raise_value_error(mode: str) -> None:
    models = {PROFILE: trained_model()} if mode == "model" else None
    reranker = LTRReranker(models)
    ctx, payloads, _ = make_query(6)
    with pytest.raises(ValueError, match="duplicate"):
        reranker.rerank(ctx, [*payloads, payloads[2]])


def test_empty_candidates_return_empty_list() -> None:
    ctx, _, _ = make_query(3)
    assert LTRReranker({PROFILE: trained_model()}).rerank(ctx, []) == []


def test_scores_are_finite_and_non_finite_predictions_are_refused() -> None:
    model = trained_model()

    @dataclasses.dataclass(frozen=True, eq=False)
    class Broken(TrainedModel):
        bad: float = float("nan")

        def predict(self, X: Any, *, num_threads: int | None = None) -> Any:
            out = super().predict(X, num_threads=num_threads)
            out[len(out) // 2] = self.bad
            return out

    ctx, payloads, _ = make_query(10)
    fields = {f.name: getattr(model, f.name) for f in dataclasses.fields(TrainedModel)}
    for bad in (float("nan"), float("inf"), float("-inf")):
        broken = Broken(**fields, bad=bad)
        with pytest.raises(RerankerError, match="non-finite"):
            LTRReranker({PROFILE: broken}).rerank(ctx, payloads)
    good = LTRReranker({PROFILE: model}).rerank(ctx, payloads)
    assert all(np.isfinite(r.score) for r in good)


def test_model_version_format_and_stability() -> None:
    model = trained_model()
    version = model_version_of(model)
    assert re.fullmatch(rf"robosearch-ltr-{PROFILE.value}:[0-9a-f]{{12}}", version)
    assert model_version_of(model) == version
    other = trained_model(PROFILE, seed=1)
    assert model_version_of(other) != version
    assert model_version_of(trained_model(P.scene_discovery)).startswith(
        "robosearch-ltr-scene_discovery:"
    )
    ctx, payloads, _ = make_query(5)
    reranker = LTRReranker({PROFILE: model})
    assert {r.model_version for r in reranker.rerank(ctx, payloads)} == {version}
    assert {r.model_version for r in reranker.rerank(ctx, payloads)} == {version}


def test_profile_routing_uses_the_profile_model() -> None:
    a = trained_model(P.sensor_anomaly_debug, seed=0)
    b = trained_model(P.scene_discovery, seed=1)
    reranker = LTRReranker({P.sensor_anomaly_debug: a, P.scene_discovery: b})
    for profile, model in ((P.sensor_anomaly_debug, a), (P.scene_discovery, b)):
        ctx, payloads, _ = make_query(25, profile=profile, seed=5)
        got = reranker.rerank(ctx, payloads)
        _, matrix = compute_feature_matrix(ctx, payloads)
        want = dict(zip((p.segment_id for p in payloads), model.predict(matrix), strict=True))
        assert {r.candidate_id: r.score for r in got} == want
        assert {r.model_version for r in got} == {model_version_of(model)}
    ctx, payloads, _ = make_query(8, profile=P.training_data_mining)
    got = reranker.rerank(ctx, payloads)  # no model for this profile: RRF order
    assert [(r.candidate_id, r.score) for r in got] == [
        (r.candidate_id, r.score) for r in IdentityReranker().rerank(ctx, payloads)
    ]
    assert all(r.model_version is None for r in got)


def test_missing_model_policy_raise() -> None:
    reranker = LTRReranker({PROFILE: trained_model()}, config={"on_missing_model": "raise"})
    ctx, payloads, _ = make_query(5, profile=P.sim_config_match)
    with pytest.raises(RerankerError, match="sim_config_match"):
        reranker.rerank(ctx, payloads)


def test_features_come_only_from_compute_features(monkeypatch: pytest.MonkeyPatch) -> None:
    """Invariant 6: one call per candidate, and the dict the reranker returns IS its result."""
    seen: list[dict[str, float]] = []
    real = ranker_module.compute_features

    def spy(ctx: QueryContext, candidate: CandidatePayload) -> dict[str, float]:
        out = real(ctx, candidate)
        seen.append(out)
        return out

    monkeypatch.setattr(ranker_module, "compute_features", spy)
    ctx, payloads, _ = make_query(15)
    got = LTRReranker({PROFILE: trained_model()}).rerank(ctx, payloads)
    assert len(seen) == len(payloads)
    by_id = {r.candidate_id: r.features for r in got}
    assert [by_id[p.segment_id] for p in payloads] == seen


def test_query_vectors_are_never_re_encoded_layering() -> None:
    """The reranker module (and helpers) import no provider / api / pipeline / index code."""
    root = Path(ranker_module.__file__).resolve().parent
    files = [root / "ranker.py", *sorted((root / "_ranker").glob("*.py"))]
    forbidden = ("robosearch.api", "robosearch.providers", "robosearch.pipeline", "robosearch.sim")
    for path in files:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            for name in names:
                assert not name.startswith(forbidden), f"{path.name} imports {name}"


# ---------------------------------------------------------------- startup verification
def _clone(model: TrainedModel, **changes: Any) -> TrainedModel:
    return dataclasses.replace(model, **changes)


def test_constructor_refuses_a_model_of_another_feature_spec() -> None:
    model = trained_model()
    assert model.spec_hash == feature_spec_hash()
    with pytest.raises(RankerConfigError, match="FEATURE_SPEC"):
        LTRReranker({PROFILE: _clone(model, spec_hash="0" * 64)})


def test_constructor_refuses_changed_feature_order_or_names() -> None:
    model = trained_model()
    swapped = (model.feature_names[1], model.feature_names[0], *model.feature_names[2:])
    with pytest.raises(RankerConfigError, match="feature"):
        LTRReranker({PROFILE: _clone(model, feature_names=swapped)})
    with pytest.raises(RankerConfigError, match="feature"):
        LTRReranker({PROFILE: _clone(model, feature_names=model.feature_names[:-1])})
    with pytest.raises(RankerConfigError, match="used feature"):
        LTRReranker({PROFILE: _clone(model, used_features=(*model.used_features, "bogus"))})


def test_constructor_refuses_a_model_registered_under_another_profile() -> None:
    with pytest.raises(RankerConfigError, match="profile"):
        LTRReranker({P.scene_discovery: trained_model(PROFILE)})


def test_constructor_refuses_a_booster_with_a_different_feature_count() -> None:
    model = trained_model()
    with pytest.raises(RankerConfigError, match="booster"):
        LTRReranker({PROFILE: _clone(model, used_features=model.used_features[:-1])})
