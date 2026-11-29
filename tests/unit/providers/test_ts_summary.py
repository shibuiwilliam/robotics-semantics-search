"""``robosearch-ts-summary`` (D-022): contract, definition vs an independent reference, safety."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.providers import ts_summary
from robosearch.providers.base import Provider, TSEmbedder
from robosearch.providers.ts_summary import (
    FEATURE_NAMES,
    SummaryTSEmbedder,
    TsFeatureStandardizer,
    TsNormalizer,
    TsSummaryArtifact,
    load_artifact,
    raw_summary_features,
)
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import Tier
from tests.unit.providers.local_support import local_cfg

pytestmark = pytest.mark.unit

T, C = 100, 16
MODEL = "robosearch-ts-summary"


def _windows(n: int, seed: int) -> NDArray[np.float32]:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n, T, C)) * rng.uniform(0.1, 30.0, size=(1, 1, C))
    ramp = np.linspace(0.0, 1.0, T)[None, :, None] * rng.normal(size=(n, 1, C)) * 5.0
    return (base + ramp).astype(np.float32)


def synthetic_artifact(seed: int = 0) -> TsSummaryArtifact:
    """Test-only stand-in for the P2-08 fit: constants from synthetic train windows."""
    train = _windows(64, seed)
    x = train.reshape(-1, C).astype(np.float64)
    a = np.abs(x)
    scale = np.array([np.median(a[:, c][a[:, c] > 1e-9]) for c in range(C)])
    y = np.sign(x) * np.log1p(a / scale)
    norm = TsNormalizer(
        scale=tuple(scale.tolist()),
        mean=tuple(y.mean(0).tolist()),
        std=tuple(np.maximum(y.std(0), 1e-6).tolist()),
    )
    feats = raw_summary_features(train, norm)
    std = feats.std(0) + 1e-6
    return TsSummaryArtifact(
        window_len=T,
        sample_rate_hz=50.0,
        channels=C,
        normalizer=norm,
        feature_standardizer=TsFeatureStandardizer(
            mean=tuple(feats.mean(0).tolist()), std=tuple(std.tolist())
        ),
    )


def _norm(row: NDArray[np.float32]) -> float:
    return math.sqrt(float(np.dot(row, row)))


def _reference(art: TsSummaryArtifact, window: NDArray[np.float32]) -> NDArray[np.float64]:
    """Independent per-window loop (np.polyfit slope, explicit formulas), not the module's path."""
    x = window.astype(np.float64)
    out = np.zeros(5 * C)
    for c in range(C):
        s, m, d = art.normalizer.scale[c], art.normalizer.mean[c], art.normalizer.std[c]
        col = x[:, c]
        z = (np.sign(col) * np.log(1.0 + np.abs(col) / s) - m) / d
        slope = np.polyfit(np.arange(T, dtype=np.float64), z, 1)[0]
        out[c], out[C + c], out[2 * C + c], out[3 * C + c], out[4 * C + c] = (
            z.mean(),
            np.sqrt(((z - z.mean()) ** 2).mean()),
            z.min(),
            z.max(),
            slope,
        )
    g = (out - np.array(art.feature_standardizer.mean)) / np.array(art.feature_standardizer.std)
    return g / np.linalg.norm(g)


@pytest.fixture
def art() -> TsSummaryArtifact:
    return synthetic_artifact()


class Make(Protocol):
    def __call__(
        self,
        *,
        revision: str | None = ...,
        dims: int | None = ...,
        extra: dict[str, Any] | None = ...,
    ) -> SummaryTSEmbedder: ...


@pytest.fixture
def make(tmp_path: Path, art: TsSummaryArtifact) -> Make:
    art.write(tmp_path / "ts.json")

    def build(
        *,
        revision: str | None = art.revision,
        dims: int | None = 80,
        extra: dict[str, Any] | None = None,
    ) -> SummaryTSEmbedder:
        cfg = local_cfg(
            "hf_local",
            MODEL,
            revision=revision,
            dims=dims,
            extra={"artifact": "ts.json"} if extra is None else extra,
        )
        return SummaryTSEmbedder(cfg, allowed_roots=[tmp_path])

    return build


# ------------------------------------------------------------------------------ contract
def test_info_spec_and_protocols(make: Make, art: TsSummaryArtifact) -> None:
    emb = make()
    assert isinstance(emb, Provider) and isinstance(emb, TSEmbedder)
    info = emb.info
    assert (info.provider, info.model, info.dims, info.tier) == ("hf_local", MODEL, 80, Tier.LOCAL)
    assert info.task == "ts_embed"
    assert info.revision == art.revision and len(art.revision) == 40
    assert (emb.spec.window_len, emb.spec.sample_rate_hz, emb.spec.channels) == (100, 50.0, 16)


def test_shape_dtype_norm_and_reference(make: Make, art: TsSummaryArtifact) -> None:
    w = _windows(7, seed=1)
    out = make().embed_windows(w)
    assert out.shape == (7, 80) and out.dtype == np.float32 and out.flags.c_contiguous
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    for i in range(7):
        np.testing.assert_allclose(out[i], _reference(art, w[i]), atol=2e-5)


def test_feature_layout_is_block_major(art: TsSummaryArtifact) -> None:
    assert FEATURE_NAMES == ("mean", "std", "min", "max", "slope")
    w = np.zeros((1, T, C))
    w[0, :, 3] = np.linspace(0.0, 4.0, T)  # a ramp on channel 3 only
    f = raw_summary_features(w, art.normalizer)
    assert f.shape == (1, 80)
    z = f[0].reshape(5, C)  # row = statistic, column = channel
    assert z[4, 3] > 0.0  # slope of the rising channel
    assert z[2, 3] < z[3, 3]  # min < max


def test_deterministic_and_batch_invariant(make: Make) -> None:
    emb = make()
    w = _windows(37, seed=2)
    full = emb.embed_windows(w)
    assert full.tobytes() == emb.embed_windows(w).tobytes()
    parts = np.concatenate(
        [emb.embed_windows(w[:1]), emb.embed_windows(w[1:20]), emb.embed_windows(w[20:])]
    )
    assert parts.tobytes() == full.tobytes()
    perm = np.random.default_rng(0).permutation(37)
    assert emb.embed_windows(w[perm]).tobytes() == full[perm].tobytes()


def test_empty_batch_and_big_batch_chunking(make: Make) -> None:
    emb = make()
    assert emb.embed_windows(np.zeros((0, T, C), np.float32)).shape == (0, 80)
    w = np.tile(_windows(3, seed=3), (1500, 1, 1))  # 4500 rows > one chunk
    out = emb.embed_windows(w)
    np.testing.assert_array_equal(out[:3], out[3:6])
    np.testing.assert_array_equal(out[-3:], out[:3])


def test_input_is_not_modified(make: Make) -> None:
    w = _windows(4, seed=4)
    before = w.copy()
    make().embed_windows(w)
    np.testing.assert_array_equal(w, before)


# ------------------------------------------------------------------------------ degenerate
def test_degenerate_windows_give_zero_rows_never_nan(make: Make) -> None:
    w = _windows(6, seed=5)
    w[0] = 3.5  # every channel constant
    w[1] = 0.0
    w[2, 10, 4] = np.nan
    w[3, 0, 0] = np.inf
    w[4, :, 5] = -np.inf
    out = make().embed_windows(w)
    assert np.isfinite(out).all()
    assert (out[:5] == 0.0).all()
    assert abs(_norm(out[5]) - 1.0) < 1e-6


def test_one_constant_channel_is_not_degenerate(make: Make, art: TsSummaryArtifact) -> None:
    w = _windows(1, seed=6)
    w[0, :, 9] = 7.0  # e.g. constant normal force: zero variance on one channel only
    out = make().embed_windows(w)
    assert np.isfinite(out).all() and abs(_norm(out[0]) - 1.0) < 1e-6
    np.testing.assert_allclose(out[0], _reference(art, w[0]), atol=2e-5)


def test_float64_input_is_accepted_and_cast(make: Make) -> None:
    w = _windows(2, seed=7)
    emb = make()
    assert emb.embed_windows(w.astype(np.float64)).tobytes()  # type: ignore[arg-type] == emb.embed_windows(w).tobytes()


@pytest.mark.parametrize("shape", [(2, 99, 16), (2, 100, 15), (100, 16), (2, 100, 16, 1)])
def test_bad_shapes_are_rejected(make: Make, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="windows must have shape"):
        make().embed_windows(np.zeros(shape, np.float32))


def test_non_float_input_is_rejected(make: Make) -> None:
    with pytest.raises(ValueError, match="float array"):
        make().embed_windows(np.zeros((1, T, C), np.int32))  # type: ignore[arg-type]


def test_use_after_close_raises_and_close_is_idempotent(make: Make) -> None:
    emb = make()
    emb.close()
    emb.close()
    with pytest.raises(ProviderUnavailableError, match="closed"):
        emb.embed_windows(_windows(1, seed=8))


# ------------------------------------------------------------------------------ revision/dims
def test_revision_is_hash_of_canonical_bytes_and_whitespace_independent(
    tmp_path: Path,
    art: TsSummaryArtifact,
    make: Make,
) -> None:
    expected = hashlib.sha256(art.canonical_bytes()).hexdigest()[:40]
    assert art.revision == expected
    pretty = tmp_path / "pretty.json"
    pretty.write_text(json.dumps(json.loads(art.canonical_bytes()), indent=4), encoding="ascii")
    emb = make(extra={"artifact": "pretty.json"})
    assert emb.info.revision == expected
    assert load_artifact(pretty).revision == expected


def test_changed_constants_change_the_revision() -> None:
    assert synthetic_artifact(0).revision != synthetic_artifact(1).revision


def test_revision_prefix_is_accepted_and_mismatch_rejected(
    make: Make,
    art: TsSummaryArtifact,
) -> None:
    assert make(revision=art.revision[:7]).info.revision == art.revision
    flipped = ("0" if art.revision[0] != "0" else "1") + art.revision[1:]
    with pytest.raises(ValueError, match="does not match the constants artifact"):
        make(revision=flipped)


def test_dims_mismatch_is_a_hard_error(make: Make) -> None:
    with pytest.raises(ValueError, match="dims"):
        make(dims=256)


def test_wrong_model_and_unknown_extra_are_rejected(tmp_path: Path, art: TsSummaryArtifact) -> None:
    art.write(tmp_path / "ts.json")
    bad_model = local_cfg("hf_local", "org/other", dims=80, extra={"artifact": "ts.json"})
    with pytest.raises(ValueError, match="model must be"):
        SummaryTSEmbedder(bad_model, allowed_roots=[tmp_path])
    extra = local_cfg("hf_local", MODEL, extra={"artifact": "ts.json", "device": "mps"})
    with pytest.raises(ValueError, match="unknown extra"):
        SummaryTSEmbedder(extra, allowed_roots=[tmp_path])
    none = local_cfg("hf_local", MODEL, extra={})
    with pytest.raises(ValueError, match=r"extra\.artifact"):
        SummaryTSEmbedder(none, allowed_roots=[tmp_path])


# ------------------------------------------------------------------------------ artifact schema
def test_schema_rejects_bad_artifacts(tmp_path: Path, art: TsSummaryArtifact) -> None:
    good = json.loads(art.canonical_bytes())

    def load(mutate: object) -> None:
        doc = json.loads(json.dumps(good))
        mutate(doc)  # type: ignore[operator]
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(doc))
        load_artifact(p)

    def short_scale(d: dict[str, object]) -> None:
        d["normalizer"]["scale"].pop()  # type: ignore[index, attr-defined]

    def zero_std(d: dict[str, object]) -> None:
        d["feature_standardizer"]["std"][3] = 0.0  # type: ignore[index]

    def bad_version(d: dict[str, object]) -> None:
        d["version"] = 2

    def bad_features(d: dict[str, object]) -> None:
        d["features"] = ["mean", "std"]

    def extra_key(d: dict[str, object]) -> None:
        d["weights"] = "x"

    for mutate in (short_scale, zero_std, bad_version, bad_features, extra_key):
        with pytest.raises(ValueError, match="invalid ts constants artifact"):
            load(mutate)
    (tmp_path / "junk.json").write_text("{not json")
    with pytest.raises(ValueError, match="invalid ts constants artifact"):
        load_artifact(tmp_path / "junk.json")
    nan = tmp_path / "nan.json"
    nan.write_text(json.dumps(good).replace(str(good["sample_rate_hz"]), "NaN", 1))
    with pytest.raises(ValueError):
        load_artifact(nan)


def test_oversized_artifact_is_rejected(tmp_path: Path) -> None:
    big = tmp_path / "big.json"
    big.write_bytes(b" " * ((1 << 20) + 1))
    with pytest.raises(ValueError, match="exceeds"):
        load_artifact(big)


# ------------------------------------------------------------------------------ path safety
def _cfg_for(path: str) -> object:
    return local_cfg("hf_local", MODEL, revision=None, extra={"artifact": path})


def test_relative_and_absolute_paths_inside_roots_work(
    tmp_path: Path, art: TsSummaryArtifact
) -> None:
    (tmp_path / "sub").mkdir()
    art.write(tmp_path / "sub" / "ts.json")
    for raw in ("sub/ts.json", str(tmp_path / "sub" / "ts.json")):
        emb = SummaryTSEmbedder(_cfg_for(raw), allowed_roots=[tmp_path])  # type: ignore[arg-type]
        assert emb.info.revision == art.revision


def test_escaping_paths_are_rejected(tmp_path: Path, art: TsSummaryArtifact) -> None:
    root = tmp_path / "root"
    root.mkdir()
    art.write(tmp_path / "outside.json")
    (root / "link.json").symlink_to(tmp_path / "outside.json")
    for raw in ("../outside.json", str(tmp_path / "outside.json"), "link.json"):
        with pytest.raises(ValueError, match="outside the allowed roots"):
            SummaryTSEmbedder(_cfg_for(raw), allowed_roots=[root])  # type: ignore[arg-type]


def test_missing_directory_and_fifo_artifacts_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ProviderUnavailableError, match="not found"):
        SummaryTSEmbedder(_cfg_for("nope.json"), allowed_roots=[tmp_path])  # type: ignore[arg-type]
    (tmp_path / "d").mkdir()
    with pytest.raises(ValueError, match="not a regular file"):
        SummaryTSEmbedder(_cfg_for("d"), allowed_roots=[tmp_path])  # type: ignore[arg-type]
    os.mkfifo(tmp_path / "pipe.json")
    with pytest.raises(ValueError, match="not a regular file"):
        SummaryTSEmbedder(_cfg_for("pipe.json"), allowed_roots=[tmp_path])  # type: ignore[arg-type]


def testdefault_artifact_roots_include_repo_and_data_dir() -> None:
    roots = ts_summary.default_artifact_roots()
    assert any((r / "pyproject.toml").is_file() for r in roots)
    assert len(roots) == 2
