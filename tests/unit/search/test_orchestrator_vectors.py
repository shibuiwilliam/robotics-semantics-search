"""Waveform embedding, query-vector resolution and parameter helpers of the orchestrator."""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.providers.mock import MockTSEmbedder
from robosearch.schemas import (
    ParsedSearchPlan,
    QueryVectorKey,
    RangeFilter,
    SoftBoost,
    VectorQuery,
)
from robosearch.search._orchestrator.config import load_profiles_config
from robosearch.search._orchestrator.params import derive_param_targets, example_soft_boosts
from robosearch.search._orchestrator.vectors import (
    QueryVectorResolver,
    check_embedders_match_manifest,
    embed_waveform,
)
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    AlignedTS,
    contract_manifest,
    doc,
)

DIMS = {v.field: v.dims for v in contract_manifest().vector_fields}


def _wave(rows: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(rows, 16)).astype(np.float32)


class _CountingTS(MockTSEmbedder):
    def __init__(self, **kw: object) -> None:
        super().__init__(8, **kw)  # type: ignore[arg-type]
        self.shapes: list[tuple[int, ...]] = []

    def embed_windows(self, windows: np.ndarray) -> np.ndarray:  # type: ignore[type-arg, override]
        self.shapes.append(tuple(windows.shape))
        return super().embed_windows(windows)


def test_short_waveform_is_edge_padded_to_one_window() -> None:
    ts = _CountingTS()
    vec = embed_waveform(ts, _wave(30))
    assert ts.shapes == [(1, 100, 16)]
    assert vec.shape == (8,) and float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-5)


def test_long_waveform_uses_overlapping_windows_covering_the_end() -> None:
    ts = _CountingTS()
    embed_waveform(ts, _wave(260))
    # window 100, stride 50: starts 0, 50, 100, 150 and (appended to cover the end) 160
    assert ts.shapes == [(5, 100, 16)]


def test_window_count_is_capped() -> None:
    ts = _CountingTS()
    embed_waveform(ts, _wave(100 + 50 * 400))
    assert ts.shapes[0][0] <= 256


def test_waveform_is_resampled_to_the_embedder_rate() -> None:
    ts = _CountingTS(sample_rate_hz=25.0, window_len=50)
    embed_waveform(ts, _wave(100))  # 100 rows at 50 Hz -> 50 rows at 25 Hz = one window
    assert ts.shapes == [(1, 50, 16)]


def test_waveform_embedding_is_deterministic_and_discriminative() -> None:
    ts = AlignedTS()
    a1, a2 = embed_waveform(ts, _wave(120, 1)), embed_waveform(ts, _wave(120, 1))
    b = embed_waveform(ts, _wave(120, 2))
    assert np.array_equal(a1, a2)
    assert float(a1 @ b) < 0.999


def test_degenerate_waveforms() -> None:
    ts = AlignedTS()
    assert not embed_waveform(ts, np.zeros((120, 16), dtype=np.float32)).any()  # zero vector
    with pytest.raises(ValueError, match="must be"):
        embed_waveform(ts, np.zeros((120, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        embed_waveform(ts, np.full((120, 16), np.nan, dtype=np.float32))


def test_resolver_embeds_each_text_batch_once_and_reports_unresolved() -> None:
    text, image = AlignedText(), AlignedImageText()
    resolver = QueryVectorResolver(DIMS, text_embedder=text, image_embedder=image)
    plan = ParsedSearchPlan(
        vector_queries=(
            VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text="a b"),
            VectorQuery(key=QueryVectorKey.text_to_video_wrist, embed_text="a b"),
            VectorQuery(key=QueryVectorKey.text_to_video_third, embed_text="c"),
            VectorQuery(key=QueryVectorKey.motion_to_canonical, vector=[1.0] * 3),
        )
    )
    out = resolver.resolve(plan)
    assert text.calls == [(("a b",), "query")]
    assert image.calls == [(("a b", "c"), "query")]
    assert set(out.vectors) == {
        QueryVectorKey.text_to_text_emb,
        QueryVectorKey.text_to_video_wrist,
        QueryVectorKey.text_to_video_third,
    }
    assert [u.key for u in out.unresolved] == [QueryVectorKey.motion_to_canonical]
    assert out.unresolved[0].leg_id == "ann_motion_canonical:motion_to_canonical"


def test_explicit_plan_vector_wins_over_the_example() -> None:
    example = doc(0, episode=0)
    explicit = [0.0, 1.0] + [0.0] * 6
    plan = ParsedSearchPlan(
        vector_queries=(VectorQuery(key=QueryVectorKey.motion_to_canonical, vector=explicit),)
    )
    out = QueryVectorResolver(DIMS).resolve(plan, example=example)
    assert out.vectors[QueryVectorKey.motion_to_canonical].tolist() == explicit
    assert QueryVectorKey.example_text_to_text_emb in out.vectors


def test_manifest_check_passes_for_matching_embedders_and_none() -> None:
    manifest = contract_manifest()
    check_embedders_match_manifest(manifest)
    check_embedders_match_manifest(
        manifest,
        text_embedder=AlignedText(),
        image_embedder=AlignedImageText(),
        ts_embedder=AlignedTS(),
    )


def test_the_plain_mock_embedders_do_not_match_the_fixture_manifest() -> None:
    from robosearch.providers.mock import MockTextEmbedder
    from robosearch.schemas import ManifestMismatchError

    with pytest.raises(ManifestMismatchError):
        check_embedders_match_manifest(contract_manifest(), text_embedder=MockTextEmbedder(16))


def test_example_soft_boosts_follow_the_config() -> None:
    cfg = load_profiles_config().similar
    boosts = {b.filter.field: b for b in example_soft_boosts(doc(0), cfg)}
    assert set(boosts) == {
        "params.robot_model",
        "params.task_type",
        "params.ctrl_mode",
        "params.object_mass_kg",
        "params.surface_friction",
    }
    mass = boosts["params.object_mass_kg"]
    assert mass.weight == cfg.mass_weight
    assert (mass.filter.gte, mass.filter.lte) == (pytest.approx(0.9), pytest.approx(1.1))
    friction = boosts["params.surface_friction"].filter
    assert (friction.gte, friction.lte) == (pytest.approx(0.45), pytest.approx(0.55))


def test_tiny_example_parameters_still_get_a_band() -> None:
    cfg = load_profiles_config().similar
    boosts = {
        b.filter.field: b.filter
        for b in example_soft_boosts(doc(0, params__object_mass_kg=0.001), cfg)
    }
    mass = boosts["params.object_mass_kg"]
    assert mass.gte is not None and mass.lte is not None
    assert mass.lte - mass.gte == pytest.approx(0.02)  # abs_floor on both sides of 0.001


def test_param_targets_ignore_non_target_and_booleans() -> None:
    plan = ParsedSearchPlan(
        hard_filters=(
            RangeFilter(field="params.task_success", eq=True),
            RangeFilter(field="params.lighting_preset", eq="dim"),
        ),
        soft_boosts=(SoftBoost(filter=RangeFilter(field="params.robot_model", eq="franka_panda")),),
    )
    assert derive_param_targets(plan) == {"robot_model": "franka_panda"}
