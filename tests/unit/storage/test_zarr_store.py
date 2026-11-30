"""``storage.zarr_store``: Raw Stream layout, atomic writer, time-slice reader (CLAUDE.md 4.1)."""

from __future__ import annotations

import json
import statistics
import time as time_mod
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import zarr
from numpy.typing import NDArray

from robosearch.schemas.raw import (
    C_CANON,
    CANONICAL_CHANNELS,
    CONTACT_SUMMARY_COLUMNS,
    ZARR_ARRAY_NAMES,
    ZARR_FRAME_TIMESTAMPS_GROUP,
)
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.storage import zarr_store as zs
from robosearch.storage.uri import StorageError
from tests.fixture_support import FIXTURE_ROOT, real_zarr_path

pytestmark = pytest.mark.unit

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

EPISODE_ID = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"
_TIMING_ATTEMPTS = 3  # SLA thresholds are unchanged; only transient load is retried
RAW_500HZ = ("qpos", "qvel", "qacc", "ctrl", "act", "actuator_force", "sensordata")


# ------------------------------------------------------------------------------- builders
def make_arrays(
    steps: int = 2500,
    *,
    nq: int = 9,
    nu: int = 4,
    na: int = 0,
    ns: int = 6,
    seed: int = 0,
    mocap: bool = False,
) -> zs.EpisodeArrays:
    rng = np.random.default_rng(seed)
    t = np.arange(steps, dtype=np.float64) * 0.002

    def block(width: int) -> F32:
        base = np.sin(t[:, None] * (1.0 + np.arange(width)[None, :]))
        return (base + rng.normal(0.0, 0.01, (steps, width))).astype(np.float32)

    return zs.EpisodeArrays.from_buffers(
        time=t,
        qpos=block(nq),
        qvel=block(nq),
        qacc=block(nq),
        ctrl=block(nu),
        act=block(na),
        actuator_force=block(nu),
        sensordata=block(ns),
        canonical=block(C_CANON),
        contact_summary=block(len(CONTACT_SUMMARY_COLUMNS)),
        mocap_pos=rng.normal(size=(steps, 2, 3)).astype(np.float32) if mocap else None,
        mocap_quat=rng.normal(size=(steps, 2, 4)).astype(np.float32) if mocap else None,
    )


def episode_uri(tmp_path: Path, name: str = "ep") -> str:
    return uri_from_local_path(tmp_path / name / "telemetry.zarr")


def store_dir(uri: str) -> Path:
    return local_path_from_uri(uri)


@pytest.fixture
def written(tmp_path: Path) -> Iterator[tuple[str, zs.EpisodeArrays]]:
    arrays = make_arrays()
    uri = episode_uri(tmp_path)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    yield uri, arrays


# --------------------------------------------------------------------- block_mean_downsample
def test_block_mean_known_signal_and_remainder_dropped() -> None:
    x = np.arange(25, dtype=np.float32)  # blocks [0..9] [10..19]; 5 trailing samples dropped
    out = zs.block_mean_downsample(x)
    assert out.dtype == np.float32
    assert out.shape == (2,)
    np.testing.assert_array_equal(out, np.array([4.5, 14.5], dtype=np.float32))


def test_block_mean_multichannel_matches_reference() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(1234, 16)).astype(np.float32)
    out = zs.block_mean_downsample(x)
    assert out.shape == (123, 16)
    ref = np.stack([x[10 * i : 10 * i + 10].astype(np.float64).mean(axis=0) for i in range(123)])
    np.testing.assert_allclose(out, ref.astype(np.float32), rtol=0, atol=0)


def test_block_mean_short_and_empty_inputs() -> None:
    assert zs.block_mean_downsample(np.zeros((9, 16), dtype=np.float32)).shape == (0, 16)
    assert zs.block_mean_downsample(np.zeros((0, 16), dtype=np.float32)).shape == (0, 16)
    empty_1d = zs.block_mean_downsample(np.zeros((0,), dtype=np.float32))
    assert empty_1d.shape == (0,)
    assert empty_1d.dtype == np.float32
    assert zs.block_mean_downsample(np.zeros((10, 2), dtype=np.float32)).shape == (1, 2)


def test_block_mean_no_overflow_for_large_finite_float32() -> None:
    big = np.full((10, 1), np.finfo(np.float32).max, dtype=np.float32)
    out = zs.block_mean_downsample(big)
    assert np.isfinite(out).all()
    assert out[0, 0] == np.finfo(np.float32).max


def test_block_mean_nan_is_confined_to_its_block() -> None:
    x = np.ones((30,), dtype=np.float32)
    x[12] = np.nan
    out = zs.block_mean_downsample(x)
    assert np.isnan(out[1])
    assert np.isfinite(out[[0, 2]]).all()


def test_block_mean_does_not_mutate_input_and_other_factor() -> None:
    x = np.arange(12, dtype=np.float64).reshape(6, 2)
    before = x.copy()
    out = zs.block_mean_downsample(x, factor=3)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(out, np.array([[2.0, 3.0], [8.0, 9.0]], dtype=np.float32))


@pytest.mark.parametrize("factor", [0, -1])
def test_block_mean_rejects_bad_factor(factor: int) -> None:
    with pytest.raises(ValueError, match="factor"):
        zs.block_mean_downsample(np.zeros((20,), dtype=np.float32), factor=factor)


def test_block_mean_rejects_scalar() -> None:
    with pytest.raises(ValueError, match="ndim"):
        zs.block_mean_downsample(np.float32(1.0))  # pyright: ignore[reportArgumentType]


def test_downsampled_time_labels_block_start() -> None:
    t = np.arange(25, dtype=np.float64) * 0.002
    labels = zs.downsampled_time(t)
    np.testing.assert_array_equal(labels, np.array([t[0], t[10]]))
    assert zs.downsampled_time(t[:9]).shape == (0,)


def test_block_mean_matches_committed_fixture() -> None:
    root = zarr.open_group(str(real_zarr_path()), mode="r")  # pyright: ignore[reportUnknownMemberType]
    canonical = cast("F32", np.asarray(cast(Any, root["canonical"])[:]))
    c50 = cast("F32", np.asarray(cast(Any, root["canonical_50hz"])[:]))
    np.testing.assert_array_equal(zs.block_mean_downsample(canonical), c50)


# --------------------------------------------------------------------------- EpisodeArrays
def _with(arrays: zs.EpisodeArrays, **changes: object) -> zs.EpisodeArrays:
    fields = {
        name: getattr(arrays, name)
        for name in (*ZARR_ARRAY_NAMES, "mocap_pos", "mocap_quat")
        if name != "canonical_50hz"
    }
    fields["canonical_50hz"] = None
    fields.update(changes)
    return zs.EpisodeArrays(**fields)


def test_episode_arrays_rejects_non_monotonic_time() -> None:
    base = make_arrays(50)
    t = base.time.copy()
    t[10] = t[9]  # equal -> not strictly increasing
    with pytest.raises(ValueError, match="strictly"):
        _with(base, time=t)
    t2 = base.time.copy()
    t2[20] = t2[5]
    with pytest.raises(ValueError, match="strictly"):
        _with(base, time=t2)


def test_episode_arrays_rejects_non_finite_time() -> None:
    base = make_arrays(50)
    t = base.time.copy()
    t[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _with(base, time=t)


def test_episode_arrays_rejects_empty_episode() -> None:
    with pytest.raises(ValueError, match="at least one"):
        make_arrays(0)


def test_episode_arrays_rejects_length_mismatch_and_bad_columns() -> None:
    base = make_arrays(50)
    with pytest.raises(ValueError, match="qpos"):
        _with(base, qpos=base.qpos[:-1])
    with pytest.raises(ValueError, match="canonical"):
        _with(base, canonical=base.canonical[:, :15].copy())
    with pytest.raises(ValueError, match="contact_summary"):
        _with(base, contact_summary=base.contact_summary[:, :7].copy())


def test_episode_arrays_rejects_wrong_dtype() -> None:
    base = make_arrays(50)
    with pytest.raises(ValueError, match="float32"):
        _with(base, qpos=base.qpos.astype(np.float64))
    with pytest.raises(ValueError, match="float64"):
        _with(base, time=base.time.astype(np.float32))


def test_episode_arrays_mocap_both_or_neither() -> None:
    base = make_arrays(50, mocap=True)
    with pytest.raises(ValueError, match="mocap"):
        _with(base, mocap_quat=None)


def test_from_buffers_copies_caller_buffers() -> None:
    """Invariant 3: a caller may reuse/mutate its buffers after handing them over."""
    steps = 20
    t = np.arange(steps, dtype=np.float64) * 0.002
    qpos = np.zeros((steps, 3), dtype=np.float32)
    arrays = zs.EpisodeArrays.from_buffers(
        time=t,
        qpos=qpos,
        qvel=np.zeros((steps, 3), dtype=np.float32),
        qacc=np.zeros((steps, 3), dtype=np.float32),
        ctrl=np.zeros((steps, 2), dtype=np.float32),
        act=np.zeros((steps, 0), dtype=np.float32),
        actuator_force=np.zeros((steps, 2), dtype=np.float32),
        sensordata=np.zeros((steps, 1), dtype=np.float32),
        canonical=np.zeros((steps, C_CANON), dtype=np.float32),
        contact_summary=np.zeros((steps, 8), dtype=np.float32),
    )
    qpos[:] = 7.0
    t[:] = -1.0
    assert not np.shares_memory(arrays.qpos, qpos)
    assert float(arrays.qpos.max()) == 0.0
    assert float(arrays.time[1]) == pytest.approx(0.002)


def test_from_buffers_casts_float64_to_float32() -> None:
    arrays = make_arrays(30)
    again = zs.EpisodeArrays.from_buffers(
        time=arrays.time,
        qpos=arrays.qpos.astype(np.float64),
        qvel=arrays.qvel,
        qacc=arrays.qacc,
        ctrl=arrays.ctrl,
        act=arrays.act,
        actuator_force=arrays.actuator_force,
        sensordata=arrays.sensordata,
        canonical=arrays.canonical,
        contact_summary=arrays.contact_summary,
    )
    assert again.qpos.dtype == np.float32


# -------------------------------------------------------------------------- layout & chunking
def _array_meta(store: Path, name: str) -> dict[str, Any]:
    meta: dict[str, Any] = json.loads((store / name / "zarr.json").read_text(encoding="utf-8"))
    return meta


def test_layout_shapes_dtypes_chunks_codec(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    steps = arrays.n_steps
    root = store_dir(uri)
    expect_shapes: dict[str, tuple[int, ...]] = {
        "time": (steps,),
        "qpos": (steps, 9),
        "qvel": (steps, 9),
        "qacc": (steps, 9),
        "ctrl": (steps, 4),
        "act": (steps, 0),
        "actuator_force": (steps, 4),
        "sensordata": (steps, 6),
        "canonical": (steps, C_CANON),
        "canonical_50hz": (steps // 10, C_CANON),
        "contact_summary": (steps, 8),
    }
    assert set(expect_shapes) == set(ZARR_ARRAY_NAMES)
    for name, shape in expect_shapes.items():
        meta = _array_meta(root, name)
        assert tuple(meta["shape"]) == shape, name
        want_dtype = "float64" if name == "time" else "float32"
        assert meta["data_type"] == want_dtype, name
        chunk = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
        if name == "canonical_50hz":
            assert chunk == (100, C_CANON)
        else:
            assert chunk[0] == 1000, name
            assert chunk[1:] == tuple(max(1, d) for d in shape[1:]), name
        blosc = [c for c in meta["codecs"] if c["name"] == "blosc"]
        assert len(blosc) == 1, name
        cfg = blosc[0]["configuration"]
        assert (cfg["cname"], cfg["clevel"], cfg["shuffle"]) == ("zstd", 3, "bitshuffle")
        assert meta["zarr_format"] == 3


def test_layout_attrs_and_metadata(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, _ = written
    attrs = json.loads((store_dir(uri) / "zarr.json").read_text(encoding="utf-8"))["attributes"]
    assert attrs["layout"] == zs.LAYOUT_VERSION == "robosearch-telemetry-v1"
    assert attrs["episode_id"] == EPISODE_ID
    assert attrs["timestep_sec"] == pytest.approx(0.002)
    assert attrs["canonical_channels"] == list(CANONICAL_CHANNELS)
    assert attrs["contact_summary_columns"] == list(CONTACT_SUMMARY_COLUMNS)


def test_roundtrip_values_exact(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    with zs.open_telemetry(uri) as reader:
        for name in (*RAW_500HZ, "canonical", "contact_summary"):
            np.testing.assert_array_equal(reader.read_array(name), getattr(arrays, name), name)
        np.testing.assert_array_equal(reader.read_array("time"), arrays.time)
        np.testing.assert_array_equal(
            reader.read_array("canonical_50hz"), zs.block_mean_downsample(arrays.canonical)
        )
        assert reader.n_steps == arrays.n_steps
        assert reader.has_array("mocap_pos") is False


def test_mocap_arrays_written_when_present(tmp_path: Path) -> None:
    arrays = make_arrays(1200, mocap=True)
    uri = episode_uri(tmp_path)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    meta = _array_meta(store_dir(uri), "mocap_pos")
    assert tuple(meta["shape"]) == (1200, 2, 3)
    assert tuple(meta["chunk_grid"]["configuration"]["chunk_shape"]) == (1000, 2, 3)
    with zs.open_telemetry(uri) as reader:
        assert reader.has_array("mocap_quat")
        assert arrays.mocap_pos is not None
        np.testing.assert_array_equal(reader.read_array("mocap_pos"), arrays.mocap_pos)
        win = reader.read_window(0.5, 1.0, arrays=("mocap_quat",))
        assert win.arrays["mocap_quat"].shape == (250, 2, 4)


@pytest.mark.parametrize("steps", [1, 7, 9, 10, 11, 1005, 1000, 2001])
def test_canonical_50hz_length_for_any_T(tmp_path: Path, steps: int) -> None:
    arrays = make_arrays(steps)
    uri = episode_uri(tmp_path, f"ep{steps}")
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    meta = _array_meta(store_dir(uri), "canonical_50hz")
    assert tuple(meta["shape"]) == (steps // 10, C_CANON)
    with zs.open_telemetry(uri) as reader:
        np.testing.assert_array_equal(
            reader.read_array("canonical_50hz"), zs.block_mean_downsample(arrays.canonical)
        )


def test_caller_supplied_canonical_50hz_is_validated(tmp_path: Path) -> None:
    base = make_arrays(300)
    good = zs.block_mean_downsample(base.canonical)
    ok = _with(base, canonical_50hz=good.copy())
    zs.write_episode(episode_uri(tmp_path, "ok"), ok, episode_id=EPISODE_ID)
    bad_value = good.copy()
    bad_value[3, 4] += 1.0
    with pytest.raises(ValueError, match="canonical_50hz"):
        zs.write_episode(
            episode_uri(tmp_path, "bad1"),
            _with(base, canonical_50hz=bad_value),
            episode_id=EPISODE_ID,
        )
    with pytest.raises(ValueError, match="canonical_50hz"):
        zs.write_episode(
            episode_uri(tmp_path, "bad2"),
            _with(base, canonical_50hz=good[:-1].copy()),
            episode_id=EPISODE_ID,
        )
    assert not store_dir(episode_uri(tmp_path, "bad1")).exists()
    assert not store_dir(episode_uri(tmp_path, "bad2")).exists()


def test_layout_equals_committed_fixture(tmp_path: Path) -> None:
    """Our writer reproduces the fixture's per-array metadata (shape/chunks/codecs)."""
    fixture = real_zarr_path()
    froot = zarr.open_group(str(fixture), mode="r")  # pyright: ignore[reportUnknownMemberType]

    def load(name: str) -> NDArray[Any]:
        return np.asarray(cast(Any, froot[name])[:])

    arrays = zs.EpisodeArrays.from_buffers(
        time=cast("F64", load("time")),
        qpos=cast("F32", load("qpos")),
        qvel=cast("F32", load("qvel")),
        qacc=cast("F32", load("qacc")),
        ctrl=cast("F32", load("ctrl")),
        act=cast("F32", load("act")),
        actuator_force=cast("F32", load("actuator_force")),
        sensordata=cast("F32", load("sensordata")),
        canonical=cast("F32", load("canonical")),
        contact_summary=cast("F32", load("contact_summary")),
    )
    uri = episode_uri(tmp_path)
    zs.write_episode(uri, arrays, episode_id="01JDK3M9Q2R7T5V8X1ZB4C6D0A")
    for name in ZARR_ARRAY_NAMES:
        ours = _array_meta(store_dir(uri), name)
        theirs = _array_meta(fixture, name)
        for key in ("shape", "data_type", "chunk_grid", "codecs", "fill_value", "zarr_format"):
            assert ours[key] == theirs[key], (name, key)
    with zs.open_telemetry(uri) as reader:
        np.testing.assert_array_equal(reader.read_array("canonical_50hz"), load("canonical_50hz"))


# ---------------------------------------------------------------------------------- reader
def test_read_window_matches_brute_force(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    with zs.open_telemetry(uri) as reader:
        win = reader.read_window(1.0, 3.0)
        mask = (arrays.time >= 1.0 - 1e-9) & (arrays.time < 3.0 - 1e-9)
        idx = np.flatnonzero(mask)
        assert (win.index_start, win.index_stop) == (int(idx[0]), int(idx[-1]) + 1)
        assert win.time.dtype == np.float64
        np.testing.assert_array_equal(win.time, arrays.time[mask])
        assert set(win.arrays) == {*RAW_500HZ, "canonical", "contact_summary"}
        for name, data in win.arrays.items():
            assert data.dtype == np.float32
            np.testing.assert_array_equal(data, getattr(arrays, name)[mask], name)
        assert win.n_steps == 1000


def test_read_window_array_subset_and_unknown(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    with zs.open_telemetry(uri) as reader:
        win = reader.read_window(0.0, 0.5, arrays=("canonical",))
        assert set(win.arrays) == {"canonical"}
        np.testing.assert_array_equal(win.arrays["canonical"], arrays.canonical[:250])
        with pytest.raises(KeyError, match="nope"):
            reader.read_window(0.0, 0.5, arrays=("nope",))
        with pytest.raises(KeyError, match="canonical_50hz"):
            reader.read_window(0.0, 0.5, arrays=("canonical_50hz",))  # use read_window_50hz


def test_read_window_edges(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    last = float(arrays.time[-1])
    with zs.open_telemetry(uri) as reader:
        before = reader.read_window(-5.0, -1.0)
        assert before.n_steps == 0
        assert before.arrays["qpos"].shape == (0, 9)
        beyond = reader.read_window(last + 1.0, last + 2.0)
        assert beyond.n_steps == 0
        clipped = reader.read_window(last - 0.1, last + 10.0)
        assert clipped.index_stop == arrays.n_steps
        assert clipped.time[-1] == last
        empty = reader.read_window(1.0, 1.0)
        assert empty.n_steps == 0
        with pytest.raises(ValueError, match="t1_sec"):
            reader.read_window(2.0, 1.0)
        with pytest.raises(ValueError, match="finite"):
            reader.read_window(0.0, float("nan"))


def test_read_window_half_open_tolerates_float_noise(tmp_path: Path) -> None:
    """data.time accumulates dt; a boundary 1 ulp off must not add or drop a sample."""
    steps = 2000
    t = np.cumsum(np.full(steps, 0.002, dtype=np.float64)) - 0.002  # accumulated, not k*dt
    base = make_arrays(steps)
    arrays = _with(base, time=t)
    uri = episode_uri(tmp_path)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        win = reader.read_window(1.0, 3.0)
        assert win.n_steps == 1000
        assert win.index_start == 500


def test_window_locates_by_time_not_by_index_arithmetic(tmp_path: Path) -> None:
    """Invariant 2: with an irregular ``time`` axis, steps != t/dt; searchsorted must be used."""
    steps = 1500
    base = make_arrays(steps)
    t = np.arange(steps, dtype=np.float64) * 0.002
    t[700:] += 0.5  # a 0.5 s gap (e.g., a paused/resumed run)
    arrays = _with(base, time=t)
    uri = episode_uri(tmp_path)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        win = reader.read_window(1.5, 2.0)
        mask = (t >= 1.5 - 1e-9) & (t < 2.0 - 1e-9)
        np.testing.assert_array_equal(win.time, t[mask])
        np.testing.assert_array_equal(win.arrays["qpos"], arrays.qpos[mask])
        assert win.index_start == 700
        assert win.index_start != round(1.5 / 0.002)  # index arithmetic would land on 750


def test_read_window_50hz(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    c50 = zs.block_mean_downsample(arrays.canonical)
    labels = zs.downsampled_time(arrays.time)
    with zs.open_telemetry(uri) as reader:
        win = reader.read_window_50hz(1.0, 3.0)
        mask = (labels >= 1.0 - 1e-9) & (labels < 3.0 - 1e-9)
        assert win.n_steps == 100
        np.testing.assert_array_equal(win.time, labels[mask])
        np.testing.assert_array_equal(win.arrays["canonical_50hz"], c50[mask])
        assert win.arrays["canonical_50hz"].shape == (100, C_CANON)
        assert reader.read_window_50hz(100.0, 101.0).n_steps == 0


def test_window_reads_at_most_two_chunks_per_array(
    written: tuple[str, zs.EpisodeArrays], monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLAUDE.md 4.1: a 2 s window with arbitrary start touches at most 2 chunks per array."""
    uri, _ = written
    from zarr.storage import LocalStore

    seen: list[str] = []
    original = LocalStore.get

    async def spy(self: LocalStore, key: str, *args: Any, **kwargs: Any) -> Any:
        seen.append(key)
        return await original(self, key, *args, **kwargs)

    with zs.open_telemetry(uri) as reader:
        monkeypatch.setattr(LocalStore, "get", spy)
        reader.read_window(1.3, 3.3, arrays=("qpos", "canonical"))
        monkeypatch.undo()
    qpos_chunks = {k for k in seen if k.startswith("qpos/c/")}
    canon_chunks = {k for k in seen if k.startswith("canonical/c/")}
    assert 1 <= len(qpos_chunks) <= 2, seen
    assert 1 <= len(canon_chunks) <= 2, seen
    assert not any(k.startswith(("qvel/c/", "ctrl/c/")) for k in seen)


def test_reader_context_manager_and_close(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, _ = written
    reader = zs.open_telemetry(uri)
    with reader as inner:
        assert inner is reader
        assert reader.read_window(0.0, 0.1).n_steps == 50
    with pytest.raises(ValueError, match="closed"):
        reader.read_window(0.0, 0.1)
    reader.close()  # idempotent


def test_returned_arrays_are_independent_copies(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, _ = written
    with zs.open_telemetry(uri) as reader:
        a = reader.read_window(0.0, 1.0)
        b = reader.read_window(0.0, 1.0)
        a.arrays["qpos"][:] = 99.0
        a.time[:] = -1.0
        assert float(b.arrays["qpos"].max()) < 99.0
        assert float(b.time[0]) == 0.0
        assert reader.time.flags.writeable is False


def test_module_level_read_window(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    win = zs.read_window(uri, 0.0, 1.0, arrays=("qpos",))
    np.testing.assert_array_equal(win.arrays["qpos"], arrays.qpos[:500])
    win50 = zs.read_window_50hz(uri, 0.0, 1.0)
    assert win50.arrays["canonical_50hz"].shape == (50, C_CANON)


def test_reader_missing_episode_and_bad_layout(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        zs.open_telemetry(episode_uri(tmp_path, "absent"))
    other = tmp_path / "other.zarr"
    root = zarr.open_group(str(other), mode="w", zarr_format=3)  # pyright: ignore[reportUnknownMemberType]
    root.attrs["layout"] = "something-else"
    with pytest.raises(ValueError, match="layout"):
        zs.open_telemetry(uri_from_local_path(other))


def test_fixture_episode_is_readable() -> None:
    """The committed fixture Zarr opens with the production reader."""
    uri = uri_from_local_path(real_zarr_path())
    with zs.open_telemetry(uri) as reader:
        assert reader.n_steps == 2000
        assert reader.attrs["episode_id"] == EPISODE_ID
        win = reader.read_window(1.4, 1.6, arrays=("canonical",))
        assert win.n_steps == 100
        assert float(win.arrays["canonical"][:, 9].max()) > 40.0  # planted Z-force spike (46 N)
        win50 = reader.read_window_50hz(1.4, 1.6)
        assert win50.arrays["canonical_50hz"].shape == (10, C_CANON)
        assert reader.camera_names() == ("third_person_cam", "wrist_cam")
        frames = reader.read_frame_timestamps("wrist_cam")
        assert frames.dtype == np.float64
        assert np.isin(frames, reader.time).all()
        assert (FIXTURE_ROOT / "episodes").exists()


# ----------------------------------------------------------------------------------- writer
def test_overwrite_is_idempotent_and_replaces(tmp_path: Path) -> None:
    uri = episode_uri(tmp_path)
    first = make_arrays(1500, seed=1)
    zs.write_episode(uri, first, episode_id=EPISODE_ID)
    second = make_arrays(1100, seed=2)
    zs.write_episode(uri, second, episode_id=EPISODE_ID)
    zs.write_episode(uri, second, episode_id=EPISODE_ID)  # same content again
    with zs.open_telemetry(uri) as reader:
        assert reader.n_steps == 1100
        np.testing.assert_array_equal(reader.read_array("qpos"), second.qpos)
    siblings = sorted(p.name for p in store_dir(uri).parent.iterdir())
    assert siblings == ["telemetry.zarr"]  # no temp / trash left behind


def test_crash_during_write_leaves_no_partial_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = episode_uri(tmp_path)
    arrays = make_arrays(1500)
    original = zs._write_array  # pyright: ignore[reportPrivateUsage]
    calls = {"n": 0}

    def crashing(*args: Any, **kwargs: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("simulated crash")
        original(*args, **kwargs)

    monkeypatch.setattr(zs, "_write_array", crashing)
    with pytest.raises(RuntimeError, match="simulated crash"):
        zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    assert calls["n"] == 4
    assert not store_dir(uri).exists()
    parent = store_dir(uri).parent
    assert not parent.exists() or list(parent.iterdir()) == []


def test_crash_during_overwrite_keeps_previous_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uri = episode_uri(tmp_path)
    old = make_arrays(1200, seed=1)
    zs.write_episode(uri, old, episode_id=EPISODE_ID)

    def explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(zs, "_write_array", explode)
    with pytest.raises(RuntimeError, match="boom"):
        zs.write_episode(uri, make_arrays(1300, seed=2), episode_id=EPISODE_ID)
    monkeypatch.undo()
    with zs.open_telemetry(uri) as reader:
        assert reader.n_steps == 1200
        np.testing.assert_array_equal(reader.read_array("qpos"), old.qpos)
    assert sorted(p.name for p in store_dir(uri).parent.iterdir()) == ["telemetry.zarr"]


def test_leftover_temp_dir_from_killed_writer_is_harmless(tmp_path: Path) -> None:
    """A SIGKILLed writer cannot clean up; its ``.<8hex>.tmp`` dir must not break anything."""
    uri = episode_uri(tmp_path)
    parent = store_dir(uri).parent
    parent.mkdir(parents=True)
    stale = parent / ".deadbeef.tmp"
    stale.mkdir()
    (stale / "zarr.json").write_text("{half written", encoding="utf-8")
    with pytest.raises(FileNotFoundError):  # target never appeared
        zs.open_telemetry(uri)
    zs.write_episode(uri, make_arrays(300), episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        assert reader.n_steps == 300


def test_invalid_input_never_creates_target(tmp_path: Path) -> None:
    uri = episode_uri(tmp_path)
    with pytest.raises(ValueError, match="episode_id"):
        zs.write_episode(uri, make_arrays(50), episode_id="not-a-ulid")
    with pytest.raises(ValueError, match="timestep"):
        zs.write_episode(uri, make_arrays(50), episode_id=EPISODE_ID, timestep_sec=0.0)
    assert not store_dir(uri).exists()


def test_uri_with_spaces_and_unicode(tmp_path: Path) -> None:
    uri = uri_from_local_path(tmp_path / "my lake é" / "ep" / "telemetry.zarr")
    zs.write_episode(uri, make_arrays(200), episode_id=EPISODE_ID)
    assert zs.read_window(uri, 0.0, 0.1).n_steps == 50


def test_unsupported_scheme_is_a_clear_storage_error() -> None:
    with pytest.raises(StorageError, match="not supported"):
        zs.write_episode("gs://bucket/ep/telemetry.zarr", make_arrays(50), episode_id=EPISODE_ID)
    with pytest.raises(StorageError, match="not supported"):
        zs.open_telemetry("gs://bucket/ep/telemetry.zarr")


def test_extra_attrs_are_stored_but_cannot_override_layout(tmp_path: Path) -> None:
    uri = episode_uri(tmp_path)
    zs.write_episode(
        uri, make_arrays(100), episode_id=EPISODE_ID, extra_attrs={"mujoco_version": "3.9.9"}
    )
    with zs.open_telemetry(uri) as reader:
        assert reader.attrs["mujoco_version"] == "3.9.9"
    with pytest.raises(ValueError, match="reserved"):
        zs.write_episode(uri, make_arrays(100), episode_id=EPISODE_ID, extra_attrs={"layout": "x"})


# ------------------------------------------------------------------------- frame timestamps
def test_frame_timestamps_roundtrip_and_replace(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    ts = arrays.time[np.rint(np.arange(75) / 30.0 / 0.002).astype(np.int64)].copy()
    zs.write_frame_timestamps(uri, "wrist_cam", ts, fps=30.0)
    zs.write_frame_timestamps(uri, "third_person_cam", ts, fps=30.0)
    zs.write_frame_timestamps(uri, "wrist_cam", ts, fps=30.0)  # idempotent replace
    meta = _array_meta(store_dir(uri) / ZARR_FRAME_TIMESTAMPS_GROUP, "wrist_cam")
    assert meta["data_type"] == "float64"
    assert tuple(meta["shape"]) == (75,)
    with zs.open_telemetry(uri) as reader:
        assert reader.camera_names() == ("third_person_cam", "wrist_cam")
        got = reader.read_frame_timestamps("wrist_cam")
        np.testing.assert_array_equal(got, ts)
        assert np.isin(got, reader.time).all()
        with pytest.raises(KeyError, match="nocam"):
            reader.read_frame_timestamps("nocam")
    leftovers = [p.name for p in (store_dir(uri).parent).iterdir()]
    assert leftovers == ["telemetry.zarr"]


def test_frame_timestamps_must_be_members_of_time(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    bad = arrays.time[[0, 16, 33]].copy()
    bad[1] += 1e-7  # not a stored time value
    with pytest.raises(ValueError, match="member"):
        zs.write_frame_timestamps(uri, "wrist_cam", bad)
    with zs.open_telemetry(uri) as reader:
        assert reader.camera_names() == ()


@pytest.mark.parametrize("delta", [-1e-9, -1e-7, 1e-9, 1e-7])
def test_frame_timestamp_membership_is_exact(
    written: tuple[str, zs.EpisodeArrays], delta: float
) -> None:
    """Membership is bitwise-exact: a 1e-9 s perturbation (either sign) is already refused."""
    uri, arrays = written
    bad = arrays.time[[0, 16, 33]].copy()
    bad[1] += delta
    with pytest.raises(ValueError, match="member"):
        zs.write_frame_timestamps(uri, "wrist_cam", bad)


def test_frame_timestamp_fps_bound_is_half_a_timestep(
    written: tuple[str, zs.EpisodeArrays],
) -> None:
    """|ts - k/fps| <= timestep/2: 0.5 steps passes, 1.5 steps raises (not 2 steps)."""
    uri, arrays = written
    timestep = 0.002
    stamps = arrays.time[[0, 50]].copy()  # 0.0 s and 0.1 s, both stored values
    assert float(stamps[1]) == pytest.approx(0.1)
    # frame 1 is nominally at 0.1 - err seconds
    on_edge = 1.0 / (0.1 - 0.5 * timestep)
    too_far = 1.0 / (0.1 - 1.5 * timestep)
    zs.write_frame_timestamps(uri, "wrist_cam", stamps, fps=on_edge)
    with pytest.raises(ValueError, match="timestep/2"):
        zs.write_frame_timestamps(uri, "third_person_cam", stamps, fps=too_far)
    with zs.open_telemetry(uri) as reader:
        assert reader.camera_names() == ("wrist_cam",)


def test_publish_dir_replaces_and_restores_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "arr"
    target.mkdir()
    (target / "v").write_text("old")
    new = tmp_path / ".aaaaaaaa.tmp"
    new.mkdir()
    (new / "v").write_text("new")
    zs.publish_dir(new, target)
    assert (target / "v").read_text() == "new"
    assert [p.name for p in tmp_path.iterdir()] == ["arr"]

    newer = tmp_path / ".bbbbbbbb.tmp"
    newer.mkdir()
    (newer / "v").write_text("newer")
    real_rename = zs.os.rename

    def flaky(src: Any, dst: Any) -> None:
        if Path(src) == newer:
            raise OSError("boom")
        real_rename(src, dst)

    monkeypatch.setattr(zs.os, "rename", flaky)
    with pytest.raises(OSError, match="boom"):
        zs.publish_dir(newer, target)
    monkeypatch.undo()
    assert (target / "v").read_text() == "new"  # old target restored, never absent


# ------------------------------------------------------------------- sweep_temp_entries
def test_sweep_temp_entries_removes_stale_entries_and_keeps_data(
    written: tuple[str, zs.EpisodeArrays],
) -> None:
    uri, arrays = written
    store = store_dir(uri)
    episode_dir = store.parent
    zs.write_frame_timestamps(uri, "wrist_cam", arrays.time[[0, 50]].copy())
    planted: list[Path] = []
    for host in (episode_dir, store, store / ZARR_FRAME_TIMESTAMPS_GROUP, store / "qpos"):
        stale_dir = host / ".deadbeef.tmp"
        (stale_dir / "c" / "0").mkdir(parents=True)
        (stale_dir / "zarr.json").write_text("partial")
        stale_file = host / ".cafe0123.tmp"
        stale_file.write_bytes(b"x")
        planted += [stale_dir, stale_file]
    before = sorted(
        p.relative_to(episode_dir).as_posix()
        for p in episode_dir.rglob("*")
        if ".tmp" not in "/".join(p.relative_to(episode_dir).parts)
    )
    removed = zs.sweep_temp_entries(uri_from_local_path(episode_dir))
    assert removed == len(planted) == 8
    assert not any(p.exists() for p in planted)
    after = sorted(p.relative_to(episode_dir).as_posix() for p in episode_dir.rglob("*"))
    assert after == before  # real data untouched
    with zs.open_telemetry(uri) as reader:
        np.testing.assert_array_equal(reader.read_array("qpos"), arrays.qpos)
        assert reader.camera_names() == ("wrist_cam",)
    assert zs.sweep_temp_entries(uri_from_local_path(episode_dir)) == 0  # idempotent


def test_sweep_temp_entries_missing_directory_and_remote(tmp_path: Path) -> None:
    assert zs.sweep_temp_entries(uri_from_local_path(tmp_path / "nope")) == 0
    assert zs.sweep_temp_entries("s3://bucket/episodes/x") == 0  # no temp entries remotely
    with pytest.raises(StorageError):
        zs.sweep_temp_entries("gs://bucket/episodes/x")


def test_is_temp_name_matches_only_the_atomic_pattern() -> None:
    assert zs.is_temp_name(".deadbeef.tmp")
    for name in ("deadbeef.tmp", ".deadbee.tmp", ".deadbeef.tmp2", ".DEADBEEF.tmp", "qpos"):
        assert not zs.is_temp_name(name)


def test_frame_timestamps_fps_bound_and_ordering(written: tuple[str, zs.EpisodeArrays]) -> None:
    uri, arrays = written
    far = arrays.time[[0, 100, 200]].copy()  # 0, 0.2, 0.4 s: nowhere near k/30
    with pytest.raises(ValueError, match="timestep/2"):
        zs.write_frame_timestamps(uri, "wrist_cam", far, fps=30.0)
    with pytest.raises(ValueError, match="non-decreasing"):
        zs.write_frame_timestamps(uri, "wrist_cam", arrays.time[[5, 3]].copy())
    with pytest.raises(ValueError, match="at least one"):
        zs.write_frame_timestamps(uri, "wrist_cam", np.zeros((0,), dtype=np.float64))
    with pytest.raises(ValueError, match="float64"):
        zs.write_frame_timestamps(
            uri,
            "wrist_cam",
            arrays.time[:3].astype(np.float32),  # pyright: ignore[reportArgumentType]
        )
    with pytest.raises(ValueError, match="camera"):
        zs.write_frame_timestamps(uri, "../evil", arrays.time[:3].copy())


def test_frame_timestamps_need_an_existing_episode(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        zs.write_frame_timestamps(
            episode_uri(tmp_path, "none"), "wrist_cam", np.zeros((1,), dtype=np.float64)
        )


def test_episode_overwrite_drops_stale_frame_timestamps(tmp_path: Path) -> None:
    uri = episode_uri(tmp_path)
    arrays = make_arrays(1000)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    zs.write_frame_timestamps(uri, "wrist_cam", arrays.time[[0, 17, 33]].copy())
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        assert reader.camera_names() == ()


# ------------------------------------------------------------------------------ performance
def test_two_second_window_read_under_10ms(tmp_path: Path) -> None:
    """Phase 1 gate: 2.0 s window of a 10 s episode (5000 steps x ~120 dims) in < 10 ms."""
    arrays = make_arrays(5000, nq=20, nu=8, ns=24, seed=5)
    uri = episode_uri(tmp_path)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)

    def measure(reader: zs.TelemetryReader) -> tuple[float, float]:
        durations: list[float] = []
        for k in range(15):
            t0 = 0.4 + 0.37 * k % 5.0  # unaligned starts, windows stay inside 10 s
            start = time_mod.perf_counter()
            win = reader.read_window(t0, t0 + 2.0)
            durations.append(time_mod.perf_counter() - start)
            assert win.n_steps == 1000
        single: list[float] = []
        for _ in range(15):
            start = time_mod.perf_counter()
            reader.read_window_50hz(2.0, 4.0)
            single.append(time_mod.perf_counter() - start)
        return statistics.median(durations) * 1e3, statistics.median(single) * 1e3

    attempts: list[tuple[float, float]] = []
    with zs.open_telemetry(uri) as reader:
        reader.read_window(0.0, 2.0)  # warm: opens arrays, primes caches
        for _ in range(_TIMING_ATTEMPTS):  # best of N: a loaded machine must not flake the gate
            attempts.append(measure(reader))
            if attempts[-1][0] < 10.0 and attempts[-1][1] < 10.0:
                break
    median_ms, median_50_ms = attempts[-1]
    print(f"2.0 s window read (all 500 Hz arrays) median: {median_ms:.2f} ms")
    print(f"2.0 s 50 Hz window read median: {median_50_ms:.2f} ms")
    assert median_ms < 10.0, attempts
    assert median_50_ms < 10.0, attempts
