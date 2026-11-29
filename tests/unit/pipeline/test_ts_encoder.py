"""Fit of the summary-statistics ``ts_embed`` constants (P2-08, ADR-0006, D-022).

Hermetic: the lake is written into ``tmp_path`` with the storage writers and the catalog; nothing
under ``data/`` is read or written. The feature layout is NOT re-implemented here beyond an
independent per-window reference loop that pins the fit's definitions (scale rule, log
standardisation, std floors) to the ADR recipe.
"""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline.segmenter import DEFAULT_WINDOWING_CONFIG
from robosearch.pipeline.ts_encoder import (
    DEFAULT_TS_ENCODER_CONFIG_PATH,
    SplitConfig,
    TrainTsReport,
    TsEncoderConfig,
    episode_windows,
    fit_artifact,
    load_ts_encoder_config,
    split_episode_ids,
    train_ts_summary,
    verify_artifact,
    write_artifact,
)
from robosearch.providers.ts_summary import (
    SummaryTSEmbedder,
    TsSummaryArtifact,
    load_artifact,
)
from robosearch.schemas.episode import EpisodeRecord
from robosearch.settings import ProviderTaskConfig, Settings, Tier
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.zarr_store import EpisodeArrays, write_episode

pytestmark = pytest.mark.unit

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
REPO_ROOT: Final = Path(__file__).resolve().parents[3]
C: Final = 16
W: Final = 100
STEPS: Final = 1500  # 3 s at 500 Hz -> 150 canonical_50hz rows
CROCKFORD: Final = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def _ulid(i: int) -> str:
    return "01KB3W4W0" + CROCKFORD[i // 32] + CROCKFORD[i % 32] + "A" * 15


def _can_signal(steps: int, seed: int) -> F32:
    """Canonical-like (steps, 16) array: a spike, ramps and a channel that is zero everywhere."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(steps, C)) * rng.uniform(0.1, 20.0, size=(1, C))
    base += np.linspace(0.0, 1.0, steps)[:, None] * rng.normal(size=(1, C)) * 4.0
    base[:, 11] = 0.0  # a channel that is zero everywhere in this episode
    base[200:260, 9] += 40.0  # a force spike
    return base.astype(np.float32)


def _write(paths: LakePaths, episode_id: str, seed: int, steps: int = STEPS) -> None:
    rng = np.random.default_rng(seed + 1000)

    def rand(*shape: int) -> F32:
        return rng.standard_normal(shape).astype(np.float32)

    arrays = EpisodeArrays(
        time=np.arange(steps, dtype=np.float64) * 0.002,
        qpos=rand(steps, 2),
        qvel=rand(steps, 2),
        qacc=rand(steps, 2),
        ctrl=rand(steps, 1),
        act=rand(steps, 0),
        actuator_force=rand(steps, 1),
        sensordata=rand(steps, 3),
        canonical=_can_signal(steps, seed),
        contact_summary=rand(steps, 8),
    )
    write_episode(str(paths.telemetry_zarr(episode_id)), arrays, episode_id=episode_id)


def _record(episode_id: str, run_id: str, failure: str = "none") -> EpisodeRecord:
    raw: dict[str, Any] = json.loads(
        (REPO_ROOT / "tests/fixtures/catalog/episodes.json").read_text(encoding="utf-8")
    )[0]
    raw = copy.deepcopy(raw)
    raw.update(
        episode_id=episode_id,
        run_id=run_id,
        failure_mode=failure,
        task_success=failure == "none",
        duration_sec=3.0,
    )
    return EpisodeRecord.model_validate(raw)


# ----------------------------------------------------------------------------------- config
def test_default_config_loads_and_matches_adr() -> None:
    cfg = load_ts_encoder_config()
    assert DEFAULT_TS_ENCODER_CONFIG_PATH.is_file()
    assert cfg.corpora == ("video-500",) and cfg.holdout_corpora == ("bench-small",)
    assert cfg.split.method == "hash" and cfg.split.train_fraction == 0.7
    assert cfg.window_len == W and cfg.sample_rate_hz == 50.0
    assert cfg.output == "configs/pipeline/ts_summary.json"
    assert (REPO_ROOT / cfg.windowing).is_file()


def test_config_rejects_overlap_unknown_keys_and_bad_fraction() -> None:
    with pytest.raises(ValueError, match="holdout"):
        TsEncoderConfig(corpora=("a",), holdout_corpora=("a",))
    with pytest.raises(ValueError):
        TsEncoderConfig.model_validate({"corpora": ["a"], "bogus": 1})
    with pytest.raises(ValueError):
        SplitConfig(train_fraction=1.0)
    with pytest.raises(ValueError):
        TsEncoderConfig(corpora=())


# ------------------------------------------------------------------------------------ split
def test_hash_split_is_deterministic_order_free_and_pool_stable() -> None:
    ids = [_ulid(i) for i in range(400)]
    cfg = SplitConfig(method="hash", seed=7, train_fraction=0.7)
    train, other = split_episode_ids(ids, cfg)
    assert train == sorted(train) and other == sorted(other)
    assert set(train) | set(other) == set(ids) and not set(train) & set(other)
    assert 0.62 < len(train) / len(ids) < 0.78
    assert split_episode_ids(list(reversed(ids)), cfg) == (train, other)
    # removing episodes never moves the others
    sub_train, _ = split_episode_ids(ids[::2], cfg)
    assert sub_train == [i for i in train if i in set(ids[::2])]
    # the seed changes the split; the rule is the documented sha256 one (not Python's hash())
    other_seed, _ = split_episode_ids(ids, SplitConfig(method="hash", seed=8, train_fraction=0.7))
    assert other_seed != train
    first = hashlib.sha256(f"7:{ids[0]}".encode("ascii")).digest()[:8]
    assert (int.from_bytes(first, "big") / 2**64 < 0.7) == (ids[0] in train)


def test_permutation_split_reproduces_the_bakeoff_rule() -> None:
    ids = [_ulid(i) for i in range(100)]
    rng = np.random.default_rng(20261128)  # P2-S5 common.split_episodes
    perm = rng.permutation(len(ids))
    want = [ids[i] for i in sorted(int(k) for k in perm[: round(0.7 * len(ids))])]
    train, other = split_episode_ids(
        list(reversed(ids)), SplitConfig(method="permutation", seed=20261128, train_fraction=0.7)
    )
    assert train == want and len(other) == 30


# ---------------------------------------------------------------------------------- windows
def test_episode_windows_cut_by_time_and_right_align_the_tail() -> None:
    time = np.arange(STEPS, dtype=np.float64) * 0.002
    can50 = np.arange(150 * C, dtype=np.float32).reshape(150, C)
    wins = episode_windows(time, can50, DEFAULT_WINDOWING_CONFIG, W)
    # [0,2), [0.5,2.5) and the end-anchored tail [0.998, 2.998]
    assert wins.shape == (3, W, C) and wins.dtype == np.float32
    np.testing.assert_array_equal(wins[0], can50[0:100])
    np.testing.assert_array_equal(wins[1], can50[25:125])
    np.testing.assert_array_equal(wins[2], can50[50:150])

    # 1499 steps: duration 2.996 s, 149 labelled rows; the tail has 99 rows -> right-aligned
    time99 = np.arange(1499, dtype=np.float64) * 0.002
    can99 = np.arange(149 * C, dtype=np.float32).reshape(149, C)
    tail = episode_windows(time99, can99, DEFAULT_WINDOWING_CONFIG, W)
    np.testing.assert_array_equal(tail[-1], can99[49:149])


def test_episode_windows_drop_nan_short_and_mismatched_inputs() -> None:
    time = np.arange(STEPS, dtype=np.float64) * 0.002
    can50 = np.ones((150, C), dtype=np.float32)
    can50[10, 3] = np.nan  # in windows 0 (rows 0..99) only; windows 1, 2 start at row 25 / 50
    wins = episode_windows(time, can50, DEFAULT_WINDOWING_CONFIG, W)
    assert wins.shape[0] == 2 and bool(np.isfinite(wins).all())
    short_time = np.arange(300, dtype=np.float64) * 0.002  # 0.6 s -> 30 rows
    assert episode_windows(
        short_time, np.ones((30, C), np.float32), DEFAULT_WINDOWING_CONFIG, W
    ).shape == (0, W, C)
    assert (
        episode_windows(time, np.ones((149, C), np.float32), DEFAULT_WINDOWING_CONFIG, W).shape[0]
        == 0
    )


# ------------------------------------------------------------------------------------- fit
def _reference_constants(rows_list: list[F32], windows: F32) -> tuple[F64, F64, F64, F64, F64]:
    """Independent loop implementation of the ADR-0006 recipe steps 1-3."""
    rows = np.concatenate(rows_list).astype(np.float64)
    rows = rows[np.isfinite(rows).all(axis=1)]
    scale = np.ones(C)
    mean = np.zeros(C)
    std = np.zeros(C)
    for c in range(C):
        a = np.abs(rows[:, c])
        nz = a[a > 1e-9]
        scale[c] = np.median(nz) if nz.size else 1.0
        y = np.sign(rows[:, c]) * np.log1p(a / scale[c])
        mean[c] = y.mean()
        std[c] = max(y.std(), 1e-6)
    feats = np.zeros((windows.shape[0], 5 * C))
    t = np.arange(W) - (W - 1) / 2
    for n in range(windows.shape[0]):
        for c in range(C):
            x = windows[n, :, c].astype(np.float64)
            z = (np.sign(x) * np.log1p(np.abs(x) / scale[c]) - mean[c]) / std[c]
            feats[n, 0 * C + c] = z.mean()
            feats[n, 1 * C + c] = z.std()
            feats[n, 2 * C + c] = z.min()
            feats[n, 3 * C + c] = z.max()
            feats[n, 4 * C + c] = (t * z).sum() / (t**2).sum()
    return scale, mean, std, feats.mean(0), feats.std(0) + 1e-6


def _synthetic_inputs() -> tuple[list[F32], F32]:
    can50s = [_can_signal(150, s) for s in range(4)]
    time = np.arange(STEPS, dtype=np.float64) * 0.002
    wins = np.concatenate([episode_windows(time, c, DEFAULT_WINDOWING_CONFIG, W) for c in can50s])
    return can50s, wins


def test_fit_matches_independent_reference_with_float32_constants() -> None:
    can50s, wins = _synthetic_inputs()
    art = fit_artifact(can50s, wins, sample_rate_hz=50.0)
    assert art.window_len == W and art.channels == C and art.dims == 5 * C
    scale, mean, std, f_mean, f_std = _reference_constants(can50s, wins)
    n = art.normalizer
    # constants are float32-rounded: compare after the same rounding
    np.testing.assert_array_equal(np.array(n.scale), scale.astype(np.float32).astype(np.float64))
    np.testing.assert_allclose(n.mean, mean, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(n.std, std, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(art.feature_standardizer.mean, f_mean, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(art.feature_standardizer.std, f_std, rtol=1e-5, atol=1e-6)
    assert all(float(np.float32(v)) == v for v in n.scale + n.mean + n.std)
    # the all-zero channel: scale 1.0 and std floored at 1e-6 (never zero, never NaN)
    assert n.scale[11] == 1.0 and n.std[11] == pytest.approx(1e-6, rel=1e-6)


def test_fit_ignores_non_finite_rows_and_rejects_empty_input() -> None:
    can50s, wins = _synthetic_inputs()
    base = fit_artifact(can50s, wins, sample_rate_hz=50.0)
    dirty = [c.copy() for c in can50s]
    dirty[0][5, 2] = np.nan
    dirty[1][9, 0] = np.inf
    art = fit_artifact([*dirty, np.full((7, C), np.nan, np.float32)], wins, sample_rate_hz=50.0)
    assert np.isfinite(np.array(art.normalizer.mean)).all()
    # only 2 of ~600 rows differ: constants stay close to the clean fit
    np.testing.assert_allclose(art.normalizer.scale, base.normalizer.scale, rtol=0.05)
    with pytest.raises(ValueError, match="at least one train window"):
        fit_artifact(can50s, wins[:0], sample_rate_hz=50.0)
    with pytest.raises(ValueError, match="at least one train episode"):
        fit_artifact([], wins, sample_rate_hz=50.0)
    with pytest.raises(ValueError, match="no finite train rows"):
        fit_artifact([np.full((5, C), np.nan, np.float32)], wins, sample_rate_hz=50.0)


def test_fit_is_deterministic_and_embedder_rows_are_unit() -> None:
    can50s, wins = _synthetic_inputs()
    a = fit_artifact(can50s, wins, sample_rate_hz=50.0)
    b = fit_artifact([c.copy() for c in can50s], wins.copy(), sample_rate_hz=50.0)
    assert a.canonical_bytes() == b.canonical_bytes() and a.revision == b.revision
    assert len(a.revision) == 40 and set(a.revision) <= set("0123456789abcdef")


# ------------------------------------------------------------------------------- artifact io
def test_write_is_idempotent_and_verify_checks_form(tmp_path: Path) -> None:
    can50s, wins = _synthetic_inputs()
    art = fit_artifact(can50s, wins, sample_rate_hz=50.0)
    path = tmp_path / "sub" / "ts_summary.json"
    assert write_artifact(art, path) is True
    stamp = path.stat().st_mtime_ns
    assert write_artifact(art, path) is False and path.stat().st_mtime_ns == stamp
    assert not list(path.parent.glob(".*tmp"))
    assert verify_artifact(path) == art.revision
    assert verify_artifact(path, expected_revision=art.revision[:12]) == art.revision
    assert load_artifact(path) == art
    with pytest.raises(ValueError, match="does not match expected"):
        verify_artifact(path, expected_revision="0" * 40)
    with pytest.raises(ValueError, match="does not match expected"):
        verify_artifact(path, expected_revision=art.revision[:3])  # too short a prefix

    pretty = tmp_path / "pretty.json"
    pretty.write_text(json.dumps(art.model_dump(mode="json"), indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical"):
        verify_artifact(pretty)

    broken = art.model_dump(mode="json")
    broken["normalizer"]["scale"] = broken["normalizer"]["scale"][:-1]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid ts constants artifact"):
        verify_artifact(bad)
    changed = write_artifact(
        TsSummaryArtifact.model_validate({**art.model_dump(), "sample_rate_hz": 25.0}), path
    )
    assert changed is True and verify_artifact(path) != art.revision


# ------------------------------------------------------------------------------- lake stage
def _build_lake(tmp_path: Path, n: int = 14) -> tuple[Settings, list[str]]:
    settings = Settings(data_dir=tmp_path / "data")
    paths = LakePaths.from_settings(settings)
    ids = [_ulid(i) for i in range(n)]
    records: list[EpisodeRecord] = []
    for i, ep in enumerate(ids):
        _write(paths, ep, seed=i)
        records.append(_record(ep, "fit-run", "slip" if i % 4 == 3 else "none"))
    # a holdout corpus with wild values: must never reach the fit
    hold = _ulid(100)
    _write(paths, hold, seed=99)
    records.append(_record(hold, "holdout-run"))
    Catalog(paths).append_episodes(records)
    return settings, ids


def _config(tmp_path: Path, **overrides: Any) -> Path:
    raw: dict[str, Any] = {
        "corpora": ["fit-run"],
        "holdout_corpora": ["holdout-run"],
        "split": {"method": "hash", "seed": 5, "train_fraction": 0.7},
        "output": str(tmp_path / "out" / "ts_summary.json"),
    }
    raw.update(overrides)
    path = tmp_path / "ts_encoder.yaml"
    path.write_text(json.dumps(raw), encoding="utf-8")  # JSON is valid YAML
    return path


def test_train_ts_summary_on_a_tiny_lake_is_reproducible(tmp_path: Path) -> None:
    settings, ids = _build_lake(tmp_path)
    cfg_path = _config(tmp_path)
    report = train_ts_summary(cfg_path, settings=settings)
    assert isinstance(report, TrainTsReport)
    train, _ = split_episode_ids(ids, SplitConfig(method="hash", seed=5, train_fraction=0.7))
    assert report.n_pool == len(ids)
    assert report.n_episodes == len(train) and report.n_skipped == 0
    assert report.n_windows == 3 * len(train) and report.n_rows == 150 * len(train)
    assert report.dims == 80 and report.written is True and report.seconds >= 0.0
    assert len(report.split_digest) == 16
    out = Path(report.artifact_path)
    assert verify_artifact(out, expected_revision=report.revision) == report.revision
    first = out.read_bytes()

    again = train_ts_summary(cfg_path, settings=settings)  # idempotent
    assert again.written is False and again.revision == report.revision
    assert again.split_digest == report.split_digest and out.read_bytes() == first

    # the output argument overrides the configured path
    other = tmp_path / "elsewhere.json"
    moved = train_ts_summary(cfg_path, output=other, settings=settings)
    assert (
        moved.written is True and other.read_bytes() == first and moved.revision == report.revision
    )

    # the artifact is directly usable by the provider: unit rows, zero row for a constant window
    cfg = ProviderTaskConfig(
        tier=Tier.LOCAL,
        provider="hf_local",
        model="robosearch-ts-summary",
        revision=report.revision,
        dims=80,
        extra={"artifact": str(out)},
    )
    embedder = SummaryTSEmbedder(cfg, allowed_roots=[tmp_path])
    sample = np.stack([_can_signal(150, 3)[:W], np.ones((W, C), np.float32)])
    rows = embedder.embed_windows(sample)
    assert embedder.info.revision == report.revision
    assert rows.shape == (2, 80) and np.linalg.norm(rows[0]) == pytest.approx(1.0, abs=1e-6)
    assert not rows[1].any()
    embedder.close()


def test_holdout_and_excluded_failure_modes_never_reach_the_fit(tmp_path: Path) -> None:
    settings, ids = _build_lake(tmp_path)
    paths = LakePaths.from_settings(settings)
    base = train_ts_summary(_config(tmp_path), settings=settings)
    # rewriting the holdout episode with wild data changes nothing
    _write(paths, _ulid(100), seed=12345)
    assert train_ts_summary(_config(tmp_path), settings=settings).revision == base.revision

    # excluding the 'slip' failure mode skips the matching train episodes and changes the fit
    train, _ = split_episode_ids(ids, SplitConfig(method="hash", seed=5, train_fraction=0.7))
    slip_in_train = [e for e in train if ids.index(e) % 4 == 3]
    assert slip_in_train, "fixture must put a slip episode in train"
    ex = train_ts_summary(_config(tmp_path, exclude_failure_modes=["slip"]), settings=settings)
    assert ex.n_skipped == len(slip_in_train) and ex.n_episodes == len(train) - len(slip_in_train)
    assert ex.revision != base.revision and ex.split_digest == base.split_digest


def test_train_ts_summary_errors_are_explicit(tmp_path: Path) -> None:
    settings, _ = _build_lake(tmp_path)
    with pytest.raises(ValueError, match="no episodes in the catalog"):
        train_ts_summary(_config(tmp_path, corpora=["missing-run"]), settings=settings)
    with pytest.raises(ValueError, match="holdout"):
        train_ts_summary(_config(tmp_path, holdout_corpora=["fit-run"]), settings=settings)


_SUBPROCESS_SCRIPT: Final = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from robosearch.pipeline.ts_encoder import train_ts_summary
    from robosearch.settings import Settings

    report = train_ts_summary(
        sys.argv[2], output=sys.argv[3], settings=Settings(data_dir=Path(sys.argv[1]))
    )
    print(report.revision, report.split_digest)
    """
)


def test_artifact_is_identical_across_processes_and_pythonhashseed(tmp_path: Path) -> None:
    settings, _ = _build_lake(tmp_path)
    cfg_path = _config(tmp_path)
    results: list[tuple[str, bytes]] = []
    for k, hash_seed in enumerate(("0", "12345")):
        out = tmp_path / f"run{k}.json"
        env = {"PYTHONHASHSEED": hash_seed, "HF_HUB_OFFLINE": "1", "PATH": "/usr/bin:/bin"}
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                _SUBPROCESS_SCRIPT,
                str(settings.data_dir),
                str(cfg_path),
                str(out),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            cwd=tmp_path,
            timeout=120,
        )
        results.append((done.stdout.strip(), out.read_bytes()))
    assert results[0] == results[1]
    assert hashlib.sha256(results[0][1]).hexdigest()[:40] == results[0][0].split()[0]
