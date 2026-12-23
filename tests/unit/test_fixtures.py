"""Contract fixtures (PLAN P0-05/P0-18): schema validity, Zarr layout, planted behaviour,
regeneration (tolerance-based), ``tests.fixture_support`` and the autouse env isolation.

Byte-exact hashes of Zarr chunks are NOT asserted here (brittle across zarr/numcodecs/numpy/CPU
builds, CLAUDE.md 1.3); they are checked only by ``scripts/make_fixtures.py --check``.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import zarr
from pydantic import JsonValue

from robosearch.schemas import (
    C_CANON,
    CANONICAL_CHANNELS,
    CANONICAL_DOWNSAMPLE_FACTOR,
    CONTACT_SUMMARY_COLUMNS,
    SAX_SOURCE_CHANNEL,
    TIMESTEP_SEC_DEFAULT,
    ZARR_ARRAY_NAMES,
    ZARR_FRAME_TIMESTAMPS_GROUP,
    CandidatePayload,
    EpisodeRecord,
    FeatureLog,
    IndexManifest,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryLogRecord,
    QueryVectorKey,
    SaxField,
    SegmentDocument,
    SegmentParams,
    feature_spec_hash,
    local_path_from_uri,
    query_hash_of,
)
from robosearch.schemas.episode import PLATFORM_PATTERN
from tests import fixture_support as fs

REPO = Path(__file__).resolve().parents[2]
FIXTURES = fs.FIXTURE_ROOT
GENERATOR = REPO / "scripts" / "make_fixtures.py"


def _load_generator() -> Any:
    spec = importlib.util.spec_from_file_location("make_fixtures", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_fixtures"] = module  # dataclasses need the module registered
    spec.loader.exec_module(module)
    return module


gen: Any = _load_generator()

T = 2000
DT = TIMESTEP_SEC_DEFAULT
EPISODE_ID: str = gen.EPISODE_IDS[0]
ZARR_PATH = FIXTURES / "episodes" / EPISODE_ID / "telemetry.zarr"
CAMERAS = ("wrist_cam", "third_person_cam")


def _group(path: Path = ZARR_PATH) -> Any:
    return zarr.open_group(str(path), mode="r")  # pyright: ignore[reportUnknownMemberType]


def _arr(group: Any, name: str) -> np.ndarray[Any, Any]:
    return np.asarray(group[name][...])


def _enum_value(v: Any) -> str:
    return str(getattr(v, "value", v))


def _assert_json_close(a: object, b: object, where: str = "$") -> None:
    """Structural JSON equality; floats compared with a tolerance."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        assert a == b, where
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        assert math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9), f"{where}: {a} != {b}"
    elif isinstance(a, dict) and isinstance(b, dict):
        da = cast("dict[str, object]", a)
        db = cast("dict[str, object]", b)
        assert list(da) == list(db), f"{where}: keys {list(da)} != {list(db)}"
        for k, v in da.items():
            _assert_json_close(v, db[k], f"{where}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        la = cast("list[object]", a)
        lb = cast("list[object]", b)
        assert len(la) == len(lb), f"{where}: length {len(la)} != {len(lb)}"
        for i, (x, y) in enumerate(zip(la, lb, strict=True)):
            _assert_json_close(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


@pytest.fixture(scope="module")
def gt() -> dict[str, Any]:
    return fs.load_ground_truth()


# ----------------------------------------------------------------------------- schema loading


@pytest.mark.unit
def test_episodes_load_and_vary() -> None:
    eps = fs.load_episodes()
    assert len(eps) == 3
    assert len({e.episode_id for e in eps}) == 3
    assert {e.failure_mode.value for e in eps} == {"slip", "drop", "none"}
    assert any("franka" in e.robot_model for e in eps)
    assert any("ur5e" in e.robot_model for e in eps)
    assert any(e.task_success for e in eps) and any(not e.task_success for e in eps)
    for e in eps:
        assert e.mjcf_uri.startswith(fs.PLACEHOLDER_ROOT + "/")
        assert e.platform == "darwin-arm64"
        assert re.match(PLATFORM_PATTERN, e.platform)
        assert re.fullmatch(r"[0-9a-f]{64}", e.mjcf_sha256)
        assert re.fullmatch(r"[0-9a-f]{7,40}", e.menagerie_commit)


@pytest.mark.unit
def test_controller_params_exercise_nested_json() -> None:
    nested = [
        e for e in fs.load_episodes() if isinstance(e.controller_params.get("waypoints"), list)
    ]
    assert nested, "one episode must carry a nested list in controller_params"
    waypoints = nested[0].controller_params["waypoints"]
    assert isinstance(waypoints, list) and isinstance(waypoints[0], list)
    assert any(isinstance(v, dict) for e in nested for v in e.controller_params.values())


@pytest.mark.unit
def test_segments_load_and_counts() -> None:
    segs = fs.load_segments()
    assert len(segs) == 30
    assert len({s.segment_id for s in segs}) == 30
    per_episode: dict[str, int] = {}
    for s in segs:
        per_episode[s.episode_id] = per_episode.get(s.episode_id, 0) + 1
    assert sorted(per_episode.values()) == [10, 10, 10]
    assert {s.segment_type.value for s in segs} == {"sliding_2s", "sliding_6s", "event_phase"}
    assert {s.caption_source.value for s in segs} == {"template"}


@pytest.mark.unit
def test_segments_carry_all_four_sax_fields_and_required_vectors() -> None:
    raw = json.loads((FIXTURES / "catalog" / "segments.json").read_text(encoding="utf-8"))
    for doc in raw:
        for field in SaxField:
            assert f"sax_tokens_{field.value}" in doc, (doc["segment_id"], field)
    for seg in fs.load_segments():
        assert seg.vectors.text_emb and seg.vectors.motion_sensor_emb_canonical
        assert 0.0 <= seg.sensor_stats.segment_entropy <= 1.0
    # slip SAX comes from max_slip_vel_mps; a window without contact is flat
    assert SAX_SOURCE_CHANNEL[SaxField.slip] == "max_slip_vel_mps"
    approach = next(
        s
        for s in fs.load_segments()
        if s.episode_id == EPISODE_ID and s.phase_label is not None and s.start_sec == 0.0
    )
    assert approach.sax_tokens_slip == "FLAT_0" and approach.sax_tokens_force == "FLAT_0"
    assert any(s.sax_tokens_slip not in ("", "FLAT_0") for s in fs.load_segments())


@pytest.mark.unit
def test_plans_load() -> None:
    plans = fs.load_plans()
    assert sorted(plans) == [
        "event_order_spike_then_slip",
        "ja_numeric_filter_drop",
        "waveform_motif",
    ]
    assert len(list((FIXTURES / "plans").glob("*.json"))) == 3
    a = plans["ja_numeric_filter_drop"]
    assert a.hard_filters and a.lexical_query and a.event_query is not None
    fields = {f.field for f in a.hard_filters}
    assert fields >= {"params.surface_friction", "params.object_mass_kg", "params.task_success"}
    assert [vq.key for vq in a.vector_queries] == [QueryVectorKey.text_to_text_emb]
    b = plans["event_order_spike_then_slip"]
    assert b.event_query is not None
    assert b.event_query.tokens == (
        PhysicsEventType.FORCE_SPIKE_Z,
        PhysicsEventType.TANGENTIAL_SLIP,
    )
    assert b.event_query.max_gap == 2 and b.event_query.ordered
    assert [sb.filter.field for sb in b.soft_boosts] == ["sensor_stats.peak_contact_force_n"]
    c = plans["waveform_motif"]
    assert c.ts_query_waveform is not None
    assert len(c.ts_query_waveform) == 40 and {len(r) for r in c.ts_query_waveform} == {C_CANON}
    assert (
        fs.load_plan_queries()["ja_numeric_filter_drop"] == "摩擦が0.3以下で重い箱を落としたシーン"
    )


@pytest.mark.unit
def test_index_manifest_matches_fixture_dims_and_feature_spec() -> None:
    m = fs.load_index_manifest()
    assert isinstance(m, IndexManifest)
    assert m.feature_spec_hash == feature_spec_hash()
    assert m.segment_count == 30
    dims = {v.field: v.dims for v in m.vector_fields}
    assert dims == {
        "text_emb": 16,
        "video_emb_wrist": 8,
        "video_emb_third_person": 8,
        "motion_sensor_emb_canonical": 8,
        "motion_sensor_emb_robot": 8,
    }
    assert {v.provider for v in m.vector_fields} == {"mock"}
    for seg in fs.load_segments():
        for name, vec in seg.vectors.model_dump().items():
            if vec is not None:
                assert len(vec) == dims[name], (seg.segment_id, name)


# ----------------------------------------------------------------------------- Zarr layout


@pytest.mark.unit
def test_zarr_layout_matches_claude_md_4_1() -> None:
    g = _group()
    expected: dict[str, tuple[str, tuple[int, ...], tuple[int, ...]]] = {
        "time": ("float64", (T,), (1000,)),
        "qpos": ("float32", (T, 9), (1000, 9)),
        "qvel": ("float32", (T, 9), (1000, 9)),
        "qacc": ("float32", (T, 9), (1000, 9)),
        "ctrl": ("float32", (T, 8), (1000, 8)),
        "act": ("float32", (T, 0), (1000, 1)),
        "actuator_force": ("float32", (T, 8), (1000, 8)),
        "sensordata": ("float32", (T, 12), (1000, 12)),
        "canonical": ("float32", (T, C_CANON), (1000, C_CANON)),
        "canonical_50hz": (
            "float32",
            (T // CANONICAL_DOWNSAMPLE_FACTOR, C_CANON),
            (100, C_CANON),
        ),
        "contact_summary": ("float32", (T, len(CONTACT_SUMMARY_COLUMNS)), (1000, 8)),
        f"{ZARR_FRAME_TIMESTAMPS_GROUP}/wrist_cam": ("float64", (120,), (120,)),
        f"{ZARR_FRAME_TIMESTAMPS_GROUP}/third_person_cam": ("float64", (120,), (120,)),
    }
    assert set(ZARR_ARRAY_NAMES) <= set(expected)
    for name, (dtype, shape, chunks) in expected.items():
        arr = g[name]
        assert str(arr.dtype) == dtype, name
        assert tuple(arr.shape) == shape, name
        assert tuple(arr.chunks) == chunks, name
        assert len(arr.compressors) == 1, name
        codec = arr.compressors[0]
        assert type(codec).__name__ == "BloscCodec", name
        assert _enum_value(codec.cname) == "zstd", name
        assert codec.clevel == 3, name
        assert _enum_value(codec.shuffle) == "bitshuffle", name
    assert list(g.attrs["canonical_channels"]) == list(CANONICAL_CHANNELS)
    assert list(g.attrs["contact_summary_columns"]) == list(CONTACT_SUMMARY_COLUMNS)
    assert g.attrs["timestep_sec"] == DT


@pytest.mark.unit
def test_time_is_strictly_monotonic_and_finite() -> None:
    g = _group()
    time = np.asarray(g["time"][:])
    assert np.all(np.diff(time) > 0.0)
    assert np.allclose(np.diff(time), DT, rtol=0.0, atol=1e-12)
    for name in ("qpos", "qvel", "qacc", "ctrl", "actuator_force", "sensordata", "canonical"):
        assert np.isfinite(np.asarray(g[name][:])).all(), name


@pytest.mark.unit
def test_canonical_50hz_is_block_mean() -> None:
    g = _group()
    can = np.asarray(g["canonical"][:], dtype=np.float64)
    c50 = np.asarray(g["canonical_50hz"][:], dtype=np.float64)
    f = CANONICAL_DOWNSAMPLE_FACTOR
    ref = can.reshape(T // f, f, C_CANON).mean(axis=1)
    # float32 storage of the mean: relative error <= ~6e-8; allow 1e-6, plus a tiny absolute
    # floor for near-zero means of zero-mean noise channels.
    np.testing.assert_allclose(c50, ref, rtol=1e-6, atol=1e-9)


@pytest.mark.unit
def test_frame_timestamps_are_members_of_time_and_near_k_over_30() -> None:
    g = _group()
    time = np.asarray(g["time"][:])
    for cam in CAMERAS:
        ts = np.asarray(g[f"{ZARR_FRAME_TIMESTAMPS_GROUP}/{cam}"][:])
        assert ts.dtype == np.float64
        assert np.isin(ts, time).all(), cam  # exact members (invariant 2), not re-computed
        k = np.arange(ts.shape[0], dtype=np.float64)
        assert np.all(np.abs(ts - k / 30.0) <= DT / 2 + 1e-12), cam
        assert np.all(np.diff(ts) > 0.0)


@pytest.mark.unit
def test_contact_summary_is_consistent_with_canonical() -> None:
    g = _group()
    cs = np.asarray(g["contact_summary"][:])
    can = np.asarray(g["canonical"][:])
    col = {name: i for i, name in enumerate(CONTACT_SUMMARY_COLUMNS)}
    ch = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
    np.testing.assert_array_equal(
        cs[:, col["total_normal_frc_n"]], can[:, ch["total_normal_force_n"]]
    )
    np.testing.assert_array_equal(
        cs[:, col["total_tangent_frc_n"]], can[:, ch["total_tangent_force_n"]]
    )
    np.testing.assert_array_equal(cs[:, col["max_slip_vel_mps"]], can[:, ch["max_slip_vel_mps"]])
    assert np.array_equal(cs[:, col["ee_contact_flag"]] > 0, can[:, ch["total_normal_force_n"]] > 0)


# ----------------------------------------------------------------------------- planted behaviour


@pytest.mark.unit
def test_planted_contact_spike_slip_and_motif(gt: dict[str, Any]) -> None:
    g = _group()
    can = np.asarray(g["canonical"][:], dtype=np.float64)
    ch = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
    force = can[:, ch["total_normal_force_n"]]
    tang = can[:, ch["total_tangent_force_n"]]
    slip = can[:, ch["max_slip_vel_mps"]]
    t = np.asarray(g["time"][:])

    first = int(np.argmax(force > 0.5))
    assert t[first] == pytest.approx(1.0, abs=DT / 2)
    assert gt["contact"] == {"start_sec": 1.0, "end_sec": 3.0}
    assert np.all(force[:first] == 0.0)
    end_i = round(3.0 / DT)
    assert force[end_i] == 0.0 and force[end_i - 1] > 0.0

    i_spike = round(gt["force_spike_z"]["t_sec"] / DT)
    assert gt["force_spike_z"]["channel_index"] == ch["total_normal_force_n"]
    assert force[i_spike] > 40.0
    assert int(np.argmax(force)) == pytest.approx(i_spike, abs=5)
    assert gt["force_spike_z"]["peak_n"] == pytest.approx(float(force[i_spike]), abs=1e-3)

    thr = gt["tangential_slip"]["threshold_mps"]
    above = slip > thr
    s0, s1 = gt["tangential_slip"]["start_sec"], gt["tangential_slip"]["end_sec"]
    assert (s0, s1) == (1.6, 1.9)
    inside = (t >= s0) & (t < s1)
    assert above[inside].all()
    assert not above[~inside].any()
    assert tang[inside].mean() / force[inside].mean() > 0.4  # friction mobilised during slip

    m = gt["motif"]
    p_idx = ch["mechanical_power_w"]
    assert m["channel_index"] == p_idx and m["start_sec"] == 2.2
    lo, hi = round(m["start_sec"] / DT), round(m["end_sec"] / DT)
    expected = gen.motif_signal(t)[lo:hi]
    observed = can[lo:hi, p_idx] - can[lo:hi, p_idx].mean()
    corr = float(np.corrcoef(observed, expected - expected.mean())[0, 1])
    assert corr > 0.95
    assert np.abs(can[lo:hi, p_idx] - 20.0).max() > 10.0  # distinctive vs. the quiet baseline
    assert np.abs(can[: lo - 50, p_idx] - 20.0).max() < 3.0


@pytest.mark.unit
def test_ground_truth_events_agree_with_segment_tokens(gt: dict[str, Any]) -> None:
    tokens = [e["token"] for e in gt["events"]]
    assert gt["event_sequence_tokens"] == " ".join(tokens)
    assert tokens == ["CONTACT_START", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "CONTACT_END"]
    times = {e["token"]: e["t_sec"] for e in gt["events"]}
    assert times == {
        "CONTACT_START": 1.0,
        "FORCE_SPIKE_Z": 1.5,
        "TANGENTIAL_SLIP": 1.6,
        "CONTACT_END": 3.0,
    }
    segs = [s for s in fs.load_segments() if s.episode_id == EPISODE_ID]
    for seg in segs:
        expect = " ".join(
            e["token"] for e in gt["events"] if seg.start_sec <= e["t_sec"] < seg.end_sec
        )
        assert seg.event_sequence_tokens == expect, seg.segment_id
    contact_phase = next(s for s in segs if s.phase_label is not None and s.start_sec == 1.0)
    assert contact_phase.sensor_stats.peak_contact_force_n > 40.0
    slip_phase = next(s for s in segs if s.start_sec == 1.6)
    assert slip_phase.sensor_stats.peak_slip_velocity_mps > gt["tangential_slip"]["threshold_mps"]


@pytest.mark.unit
def test_waveform_plan_is_cut_from_the_planted_motif(gt: dict[str, Any]) -> None:
    plan = fs.load_plans()["waveform_motif"]
    assert plan.ts_query_waveform is not None
    wave = np.asarray(plan.ts_query_waveform, dtype=np.float64)
    c50 = np.asarray(_group()["canonical_50hz"][:], dtype=np.float64)
    m0 = gt["motif"]["start_index_50hz"]
    np.testing.assert_allclose(wave, c50[m0 : m0 + wave.shape[0]], rtol=1e-4, atol=1e-5)


# ----------------------------------------------------------------------------- consistency


@pytest.mark.unit
def test_segment_params_and_outcomes_agree_with_episode() -> None:
    eps = {e.episode_id: e for e in fs.load_episodes()}
    for seg in fs.load_segments():
        ep = eps[seg.episode_id]
        assert seg.params == SegmentParams.from_episode(ep), seg.segment_id
        assert seg.end_sec <= ep.duration_sec + 1e-9, seg.segment_id
        assert seg.uris.zarr_uri.endswith(f"/episodes/{ep.episode_id}/telemetry.zarr")
        assert seg.segment_id.startswith(f"{ep.episode_id}:{seg.segment_type.value}:")
        if not ep.rendered:
            assert seg.vectors.video_emb_wrist is None
            assert seg.uris.video_wrist_uri is None


@pytest.mark.unit
def test_presence_flag_variety() -> None:
    segs = fs.load_segments()
    assert any(
        s.vectors.video_emb_wrist is None and s.vectors.video_emb_third_person is None for s in segs
    )
    assert any(s.vectors.video_emb_wrist is not None for s in segs)
    assert any(
        s.vectors.video_emb_wrist is not None and s.vectors.video_emb_third_person is None
        for s in segs
    )
    assert any(s.vectors.motion_sensor_emb_robot is None for s in segs)
    assert any(s.vectors.motion_sensor_emb_robot is not None for s in segs)
    for s in segs:  # a video vector is present iff its pointer is present
        assert (s.vectors.video_emb_wrist is None) == (s.uris.video_wrist_uri is None)
        assert (s.vectors.video_emb_third_person is None) == (s.uris.video_third_person_uri is None)


# ----------------------------------------------------------------------------- regeneration


@pytest.mark.unit
def test_regeneration_matches_committed_fixtures_within_tolerance(tmp_path: Path) -> None:
    """Decoded arrays (allclose) and JSON (structural, float tolerance); no byte hashes."""
    committed_manifest = json.loads((FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))
    out = tmp_path / "out"
    fresh = gen.generate(out)
    assert fresh["seed"] == committed_manifest["seed"] == gen.SEED
    assert fresh["generator_version"] == committed_manifest["generator_version"]
    # same set of generated files (names only), including every Zarr chunk file
    assert sorted(fresh["files"]) == sorted(committed_manifest["files"])

    for rel in sorted(fresh["files"]):
        if rel.endswith(".json") and "telemetry.zarr/" not in rel:
            a = json.loads((FIXTURES / rel).read_text(encoding="utf-8"))
            b = json.loads((out / rel).read_text(encoding="utf-8"))
            _assert_json_close(a, b, rel)

    fresh_group = _group(out / "episodes" / EPISODE_ID / "telemetry.zarr")
    committed_group = _group()
    names = [*ZARR_ARRAY_NAMES, *[f"{ZARR_FRAME_TIMESTAMPS_GROUP}/{c}" for c in CAMERAS]]
    for name in names:
        np.testing.assert_allclose(
            np.asarray(_arr(fresh_group, name)),
            np.asarray(_arr(committed_group, name)),
            rtol=1e-5,
            atol=1e-6,
            err_msg=name,
        )


@pytest.mark.unit
def test_generation_is_deterministic_within_one_machine(tmp_path: Path) -> None:
    a = gen.generate(tmp_path / "a")
    b = gen.generate(tmp_path / "b")
    assert a["zarr_array_content_sha256"] == b["zarr_array_content_sha256"]
    assert a["zarr_array_content_sha256"]  # at least the shipped Zarr
    assert a["files"] == b["files"]


@pytest.mark.unit
def test_check_logic_detects_tampering(tmp_path: Path) -> None:
    copy = tmp_path / "fx"
    gen.generate(copy)
    assert gen.check(copy) == []
    target = copy / "catalog" / "episodes.json"
    target.write_text(target.read_text("utf-8") + " ", encoding="utf-8")
    problems = gen.check(copy)
    assert any("catalog/episodes.json" in p for p in problems)
    assert gen.main(["--out", str(copy), "--check"]) == 1


@pytest.mark.unit
def test_hand_curated_er_directory_is_skipped_by_the_generator(tmp_path: Path) -> None:
    """``tests/fixtures/er`` (ADR-0023 contract fixtures) is hand-curated like ``phase4``."""
    assert set(gen.HAND_CURATED_DIRS) >= {"phase4", "vlm", "er"}
    assert (FIXTURES / "er" / "README.md").is_file()
    manifest = json.loads((FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))
    assert not [f for f in manifest["files"] if f.split("/")[0] in gen.HAND_CURATED_DIRS]
    tracked = {p.relative_to(FIXTURES).parts[0] for p in gen._tracked_files(FIXTURES)}
    assert tracked.isdisjoint(gen.HAND_CURATED_DIRS)
    # --check accepts a tree that carries the directory, and does not hash it
    copy = tmp_path / "fx"
    gen.generate(copy)
    for src in sorted(p for p in (FIXTURES / "er").rglob("*") if p.is_file()):
        target = copy / "er" / src.relative_to(FIXTURES / "er")  # includes er/gemini/** (P7-F1)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(src.read_bytes())
    assert gen.check(copy) == []
    assert gen.main(["--out", str(copy), "--check"]) == 0
    (copy / "er" / "answers.json").write_text("{}", encoding="utf-8")  # edits there are not drift
    assert gen.check(copy) == []


@pytest.mark.unit
def test_fixture_size_budget_and_readme() -> None:
    total = sum(p.stat().st_size for p in FIXTURES.rglob("*") if p.is_file())
    assert total < 2 * 1024 * 1024
    readme = (FIXTURES / "README.md").read_text(encoding="utf-8")
    assert "ILLUSTRATIVE" in readme and "file:///fixture-lake" in readme
    assert "README.md" not in json.loads((FIXTURES / "MANIFEST.json").read_text("utf-8"))["files"]


# ----------------------------------------------------------------------------- fixture_support


@pytest.mark.unit
def test_placeholder_root_is_shared_with_generator() -> None:
    assert fs.PLACEHOLDER_ROOT == gen.PLACEHOLDER_ROOT


@pytest.mark.unit
def test_rebase_uris_helper(tmp_path: Path) -> None:
    doc: JsonValue = {
        "a": f"{fs.PLACEHOLDER_ROOT}/x/y.zarr",
        "b": [f"{fs.PLACEHOLDER_ROOT}/z", 1, None],
    }
    root = tmp_path / "my lake"  # a space exercises percent-encoding
    out = fs.rebase_uris(doc, root)
    assert isinstance(out, dict) and isinstance(out["a"], str)
    assert out["a"].endswith("/my%20lake/x/y.zarr")
    assert local_path_from_uri(out["a"]) == root.resolve() / "x" / "y.zarr"
    assert fs.rebase_uris(doc, "s3://bucket/lake") == {
        "a": "s3://bucket/lake/x/y.zarr",
        "b": ["s3://bucket/lake/z", 1, None],
    }
    other: JsonValue = {"c": "s3://bucket/key"}
    assert fs.rebase_uris(other, tmp_path) == other


@pytest.mark.unit
def test_rebase_uris_trailing_slash_root_is_normalised_or_rejected() -> None:
    doc: JsonValue = {"a": f"{fs.PLACEHOLDER_ROOT}/x/y.zarr"}
    assert fs.rebase_uris(doc, "s3://bucket/lake/") == fs.rebase_uris(doc, "s3://bucket/lake")
    assert fs.rebase_uris(doc, "file:///some/dir//") == {"a": "file:///some/dir/x/y.zarr"}
    for bad in ("s3://bucket/", "file:///", "no-scheme/lake", ""):
        with pytest.raises(ValueError, match="invalid fixture root"):
            fs.rebase_uris(doc, bad)


@pytest.mark.unit
def test_materialize_fixture_lake_rebases_and_lists_dangling(tmp_path: Path) -> None:
    lake = fs.materialize_fixture_lake(tmp_path / "lake")
    assert lake == (tmp_path / "lake").resolve()
    episodes = fs.load_episodes(lake)
    segments = fs.load_segments(lake)
    assert len(episodes) == 3 and len(segments) == 30

    real_episode = EPISODE_ID
    real = [s for s in segments if s.episode_id == real_episode]
    assert len(real) == 10
    for seg in real:  # the shipped Zarr resolves through the rebased URI
        zpath = local_path_from_uri(seg.uris.zarr_uri)
        assert zpath == lake / "episodes" / real_episode / "telemetry.zarr"
        assert (zpath / "zarr.json").is_file()
        assert np.asarray(_group(zpath)["canonical_50hz"][:]).shape == (200, C_CANON)

    dangling = fs.dangling_pointers(lake)
    assert dangling and all(not local_path_from_uri(u).exists() for u in dangling)
    assert all(u.startswith(lake.as_uri()) for u in dangling)
    suffixes = {u.rsplit(".", 1)[-1] for u in dangling}
    assert suffixes == {"xml", "mp4", "zarr"}
    assert set(fs.DANGLING_POINTER_KINDS) == {
        "mjcf_uri",
        "video_wrist_uri",
        "video_third_person_uri",
        "zarr_uri",
    }
    other_zarr = {u for u in dangling if u.endswith(".zarr")}
    assert all(real_episode not in u for u in other_zarr) and len(other_zarr) == 2
    # everything else that is a file:// pointer resolves
    for seg in segments:
        for uri in (seg.uris.zarr_uri, seg.uris.video_wrist_uri, seg.uris.video_third_person_uri):
            if uri is not None and uri not in dangling:
                assert local_path_from_uri(uri).exists()
    # the source tree was not modified
    assert fs.PLACEHOLDER_ROOT in (FIXTURES / "catalog" / "episodes.json").read_text("utf-8")


@pytest.mark.unit
def test_conftest_fixture_wrappers(
    fixture_lake: Path,
    fixture_episodes: list[EpisodeRecord],
    fixture_segments: list[SegmentDocument],
    fixture_plans: dict[str, ParsedSearchPlan],
    fixture_manifest: IndexManifest,
) -> None:
    assert (fixture_lake / "catalog" / "segments.json").is_file()
    assert len(fixture_episodes) == 3 and len(fixture_segments) == 30
    assert len(fixture_plans) == 3
    assert fixture_manifest.segment_count == len(fixture_segments)
    assert all(not s.uris.zarr_uri.startswith(fs.PLACEHOLDER_ROOT) for s in fixture_segments)


# ----------------------------------------------------------------------------- env isolation


@pytest.mark.unit
def test_isolate_environment_strips_forces_and_redirects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "99")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    monkeypatch.setenv("HF_TOKEN", "hf_fake")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", str(tmp_path / "hostile.env"))
    unrelated = "ROBOSEARCH_FIXTURE_TEST_UNRELATED_PREFIXED"
    monkeypatch.setenv(unrelated, "x")

    fs.isolate_environment(monkeypatch, tmp_path / "elsewhere")

    for key in (
        "ROBOSEARCH_ALLOW_API",
        "ROBOSEARCH_WORKERS",
        unrelated,
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "HF_TOKEN",
    ):
        assert key not in os.environ, key
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["ROBOSEARCH_DATA_DIR"] == str(tmp_path / "elsewhere")
    assert os.environ["ROBOSEARCH_ENV_FILE"] == ""  # set-but-empty: no env file


@pytest.mark.unit
def test_autouse_fixture_isolated_this_test(tmp_path: Path) -> None:
    from robosearch.settings import get_settings

    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["ROBOSEARCH_DATA_DIR"] == str(tmp_path / "data")
    allowed = {"ROBOSEARCH_DATA_DIR", "ROBOSEARCH_ENV_FILE", "ROBOSEARCH_HEAVY_LOCK"}
    assert os.environ["ROBOSEARCH_HEAVY_LOCK"] == str(tmp_path / "heavy-lock" / "heavy.lock")
    assert not any(k.startswith("ROBOSEARCH_") and k not in allowed for k in os.environ)
    assert os.environ["ROBOSEARCH_ENV_FILE"] == ""
    assert "OPENAI_API_KEY" not in os.environ and "HF_TOKEN" not in os.environ
    assert get_settings().data_dir == (tmp_path / "data").resolve()


@pytest.mark.unit
def test_hostile_env_file_is_ignored_after_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from robosearch.settings import Settings

    hostile = tmp_path / "hostile.env"
    hostile.write_text("ROBOSEARCH_ALLOW_API=1\nROBOSEARCH_WORKERS=77\n", encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", str(hostile))
    # control: without isolation the file is honoured
    leaked = Settings()
    assert leaked.allow_api is True and leaked.workers == 77

    fs.isolate_environment(monkeypatch, tmp_path / "data2")
    isolated = Settings()
    assert isolated.allow_api is False
    assert isolated.workers != 77
    assert isolated.data_dir == (tmp_path / "data2").resolve()


# ----------------------------------------------------------------------------- replay fixtures


def _roundtrips(obj: Any) -> None:
    assert pickle.loads(pickle.dumps(obj)) == obj
    assert copy.deepcopy(obj) == obj
    assert copy.copy(obj) == obj


@pytest.mark.unit
def test_query_log_record(fixture_query_log: QueryLogRecord, fixture_lake: Path) -> None:
    rec = fs.load_query_log()
    text = fs.load_plan_queries()["ja_numeric_filter_drop"]
    assert text is not None
    assert rec.query_text == text and rec.query_hash == query_hash_of(text)
    assert rec.manifest_feature_spec_hash == feature_spec_hash()
    assert rec.ranking_profile == rec.plan.ranking_profile
    assert rec.vector_keys[0] is QueryVectorKey.text_to_text_emb
    assert rec.plan.ts_query_waveform is not None and len(rec.plan.ts_query_waveform) == 40
    assert rec.query_vectors_ref == f"{fs.PLACEHOLDER_ROOT}/{fs.QUERY_VECTORS_REL}"
    _roundtrips(rec)
    # rebased copy: the vectors file resolves and holds exactly the logged keys
    assert fixture_query_log.query_vectors_ref is not None
    path = local_path_from_uri(fixture_query_log.query_vectors_ref)
    assert path == fixture_lake / fs.QUERY_VECTORS_REL and path.is_file()
    vectors = fs.load_query_vectors(fixture_lake)
    assert set(vectors) == {k.value for k in rec.vector_keys}
    assert len(vectors["text_to_text_emb"]) == 16 and len(vectors["motion_to_canonical"]) == 8
    assert fixture_query_log.query_vectors_ref not in fs.dangling_pointers(fixture_lake)


@pytest.mark.unit
def test_payloads_and_feature_logs_are_consistent() -> None:
    payloads = fs.load_payloads()
    logs = fs.load_feature_logs()
    assert len(payloads) == len(logs) == 3
    seg_ids = {s.segment_id for s in fs.load_segments()}
    rec = fs.load_query_log()
    for p, fl in zip(payloads, logs, strict=True):
        assert p.segment_id in seg_ids and p.segment in fs.load_segments()
        assert fl.candidate_id == p.segment_id and fl.query_id == rec.query_id
        assert fl.ranking_profile == rec.ranking_profile
        assert fl.candidate == p.inputs()
        assert set(fl.features) == set(gen.feature_names())
        # the reference feature computation reproduces the logged values
        assert dict(fl.features) == pytest.approx(gen.candidate_features(p), abs=1e-9)
        assert fl.features["has_video_emb"] == float(p.has_video_emb)
        assert fl.features["has_robot_emb"] == float(p.has_robot_emb)
        assert fl.features["has_dtw"] == float(p.has_dtw)
        assert fl.features["has_query_text"] == 1.0 and fl.features["has_example_video"] == 0.0
        assert fl.features["rrf_rank_score"] == p.rrf_score
        assert fl.features["channel_hit_count"] == float(p.channel_hit_count)
        assert p.rrf_score == pytest.approx(
            sum(1.0 / (60 + r) for r in p.channel_ranks.values()), abs=1e-6
        )
    # variety required by the P0-22 brief
    assert sum(p.has_dtw for p in payloads) == 1
    dtw = next(p for p in payloads if p.ts_match is not None)
    assert dtw.ts_match is not None
    assert set(dtw.ts_match.xcorr_peak) == {"total_normal_force_n"}
    assert "total_normal_force_n" in dtw.ts_match.channel_distances
    wrist_only = [
        p
        for p in payloads
        if p.segment.vectors.video_emb_wrist is not None
        and p.segment.vectors.video_emb_third_person is None
    ]
    assert len(wrist_only) == 1 and wrist_only[0].has_video_emb
    assert [fl.rank_displayed for fl in logs].count(None) == 1
    assert any(p.segment.vectors.video_emb_wrist is None for p in payloads)  # no-video candidate
    comps = {leg: c for p in payloads for leg, c in p.channel_components.items()}
    assert set(comps["bm25f"]) <= {"task", "events", "caption", "entities"}
    assert set(comps["sax_ngram"]) == {"sax_force", "sax_slip"}
    assert any(
        set(p.channel_components.get("bm25f", {})) == {"task", "events", "caption", "entities"}
        for p in payloads
    )


@pytest.mark.unit
def test_payloads_and_feature_logs_roundtrip() -> None:
    for obj in (*fs.load_payloads(), *fs.load_feature_logs(), fs.load_payloads()[1].inputs()):
        _roundtrips(obj)
    for fl in fs.load_feature_logs():
        again = type(fl).model_validate_json(fl.model_dump_json())
        assert again == fl


@pytest.mark.unit
def test_video_vectors_require_matching_uris_everywhere() -> None:
    for s in [*fs.load_segments(), *(p.segment for p in fs.load_payloads())]:
        if s.vectors.video_emb_wrist is not None:
            assert s.uris.video_wrist_uri is not None, s.segment_id
        if s.vectors.video_emb_third_person is not None:
            assert s.uris.video_third_person_uri is not None, s.segment_id


@pytest.mark.unit
def test_conftest_replay_fixtures(
    fixture_query_log: QueryLogRecord,
    fixture_feature_logs: list[FeatureLog],
    fixture_payloads: list[CandidatePayload],
) -> None:
    assert len(fixture_feature_logs) == len(fixture_payloads) == 3
    assert fixture_query_log.query_id == fixture_feature_logs[0].query_id
    assert all(
        not p.segment.uris.zarr_uri.startswith(fs.PLACEHOLDER_ROOT) for p in fixture_payloads
    )
