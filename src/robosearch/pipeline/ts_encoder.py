"""Fit the constants of the summary-statistics time-series embedder (``ts_embed``; ADR-0006, D-022).

The embedder (``providers/ts_summary.py``, served as ``robosearch-ts-summary``) has no model
weights: its only state is a small JSON artifact of constants estimated here from the TRAIN
episodes of the data lake. ``robosearch train-ts`` (wired by the CLI task) calls
:func:`train_ts_summary`; the artifact is committed (``configs/pipeline/ts_summary.json``) and its
hash is the ``revision`` of the ``ts_embed`` row of ``configs/providers.yaml``.

Fit (everything on train episodes only; no random state besides the split):

1. episodes = catalog rows of ``corpora`` minus the failure modes of ``exclude_failure_modes``;
   train = a deterministic ~70 % split (stable sha256 hash of ``seed:episode_id``, or the P2-S5
   seeded permutation; see ``configs/pipeline/ts_encoder.yaml``). Never Python's randomised
   ``hash``.
2. windows = ``sliding_2s`` windows of the finished segmenter (:func:`segment_episode`) cut from
   ``canonical_50hz`` by ``time`` labels (:func:`downsampled_time`); the end-anchored tail window
   has ``window_len - 1`` labelled rows and is right-aligned to ``window_len`` rows; other ragged
   windows and windows with NaN/inf are dropped.
3. ``TsNormalizer``: per channel ``scale`` = median of ``|x|`` over rows with ``|x| > 1e-9`` (1.0
   if none), ``y = sign(x) * log1p(|x| / scale)``, ``mean`` / ``std`` of ``y`` over ALL finite train
   50 Hz rows (std floored at 1e-6).
4. ``TsFeatureStandardizer``: mean and ``std + 1e-6`` of the 80 raw features
   (:func:`robosearch.providers.ts_summary.raw_summary_features`, the single source of the feature
   layout) over the train windows.
5. All constants are rounded to float32 (the bake-off's precision) before they enter the artifact,
   which is written in canonical bytes (``TsSummaryArtifact.write`` form) only when it differs.

L3: imports ``schemas``, ``storage``, ``providers`` (L2) and ``settings``; never ``search``/``api``.
"""

from __future__ import annotations

import hashlib
import os
import time as _time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, model_validator

from robosearch.pipeline.segmenter import (
    WindowingConfig,
    load_windowing_config,
    segment_episode,
)
from robosearch.providers.ts_summary import (
    TsFeatureStandardizer,
    TsNormalizer,
    TsSummaryArtifact,
    load_artifact,
    raw_summary_features,
)
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.raw import C_CANON
from robosearch.schemas.segment import SegmentType
from robosearch.settings import Settings, get_settings
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.zarr_store import downsampled_time, open_telemetry

__all__ = [
    "DEFAULT_TS_ENCODER_CONFIG_PATH",
    "SplitConfig",
    "TrainTsReport",
    "TsEncoderConfig",
    "episode_windows",
    "fit_artifact",
    "load_ts_encoder_config",
    "split_episode_ids",
    "train_ts_summary",
    "verify_artifact",
    "write_artifact",
]

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

_ABS_EPS: Final = 1e-9  # |x| <= this is "zero" for the scale median
_STD_FLOOR: Final = 1e-6
_FEATURE_STD_EPS: Final = 1e-6
_CHUNK: Final = 2048  # windows per raw_summary_features call (bounds float64 temporaries)
_HASH_BYTES: Final = 8


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above pipeline/ts_encoder")


_REPO_ROOT: Final[Path] = _repo_root()
DEFAULT_TS_ENCODER_CONFIG_PATH: Final[Path] = (
    _REPO_ROOT / "configs" / "pipeline" / "ts_encoder.yaml"
)


# ---------------------------------------------------------------------------------- config
class SplitConfig(BaseModel):
    """Train/holdout split of the fit pool (see ``ts_encoder.yaml``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    method: Literal["hash", "permutation"] = "hash"
    seed: StrictInt = Field(default=20261128, ge=0)
    train_fraction: FiniteFloat = Field(default=0.7, gt=0.0, lt=1.0)


class TsEncoderConfig(BaseModel):
    """``configs/pipeline/ts_encoder.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    corpora: tuple[str, ...] = Field(min_length=1)
    holdout_corpora: tuple[str, ...] = ()
    split: SplitConfig = SplitConfig()
    windowing: str = "configs/pipeline/windowing.yaml"
    window_len: StrictInt = Field(default=100, gt=1)
    sample_rate_hz: FiniteFloat = Field(default=50.0, gt=0.0)
    exclude_failure_modes: tuple[FailureMode, ...] = (FailureMode.divergence,)
    output: str = "configs/pipeline/ts_summary.json"

    @model_validator(mode="after")
    def _check(self) -> TsEncoderConfig:
        if len(set(self.corpora)) != len(self.corpora):
            raise ValueError("corpora must not repeat")
        overlap = sorted(set(self.corpora) & set(self.holdout_corpora))
        if overlap:
            raise ValueError(f"corpora {overlap} are also holdout corpora (never fit on a holdout)")
        return self


def load_ts_encoder_config(path: str | Path | None = None) -> TsEncoderConfig:
    """Parse and validate a ``ts_encoder.yaml`` (unknown keys are rejected)."""
    target = Path(path) if path is not None else DEFAULT_TS_ENCODER_CONFIG_PATH
    raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{target.name}: expected a mapping at the top level")
    return TsEncoderConfig.model_validate(cast("Mapping[str, object]", raw))


def _repo_path(raw: str | Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else _REPO_ROOT / p


# ---------------------------------------------------------------------------------- split
def _hash_unit(seed: int, episode_id: str) -> float:
    digest = hashlib.sha256(f"{seed}:{episode_id}".encode("ascii")).digest()[:_HASH_BYTES]
    return int.from_bytes(digest, "big") / float(1 << (8 * _HASH_BYTES))


def split_episode_ids(ids: Sequence[str], cfg: SplitConfig) -> tuple[list[str], list[str]]:
    """``(train, other)`` id lists, each sorted; deterministic and independent of the input order.

    ``hash``: train iff ``sha256(f"{seed}:{id}")`` mapped to ``[0, 1)`` is below ``train_fraction``.
    ``permutation``: the P2-S5 rule on the sorted distinct ids.
    """
    pool = sorted(set(ids))
    if cfg.method == "hash":
        train = [i for i in pool if _hash_unit(cfg.seed, i) < cfg.train_fraction]
    else:
        perm = np.random.default_rng(cfg.seed).permutation(len(pool))
        n_train = round(cfg.train_fraction * len(pool))
        train = [pool[i] for i in sorted(int(k) for k in perm[:n_train])]
    chosen = set(train)
    return train, [i for i in pool if i not in chosen]


def _digest(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("ascii")).hexdigest()[:16]


# ---------------------------------------------------------------------------------- windows
def episode_windows(
    time: F64,
    can50: F32,
    windowing: WindowingConfig,
    window_len: int,
) -> F32:
    """The ``sliding_2s`` windows of one episode, ``(n, window_len, C)`` float32 (finite only).

    ``time`` is the stored 500 Hz time array and ``can50`` the matching ``canonical_50hz`` (row
    ``i`` labelled ``time[10 * i]``); windows are located by ``time`` (searchsorted on the labels),
    never by integer arithmetic on the sample index. Ragged windows are dropped, except the
    end-anchored tail window with ``window_len - 1`` rows, which is right-aligned.
    """
    channels = int(can50.shape[1]) if can50.ndim == 2 else C_CANON
    empty: F32 = np.zeros((0, window_len, channels), dtype=np.float32)
    labels = downsampled_time(time)
    if can50.ndim != 2 or can50.shape[0] != labels.shape[0] or can50.shape[0] < window_len:
        return empty
    atol = windowing.time_atol_sec
    wins: list[F32] = []
    for spec in segment_episode(time, (), windowing):
        if spec.segment_type is not SegmentType.sliding_2s:
            continue
        lo = int(np.searchsorted(labels, spec.start_sec - atol, side="left"))
        hi = int(np.searchsorted(labels, spec.end_sec - atol, side="left"))
        if spec.closed_end:
            hi = int(labels.shape[0])
        if hi - lo == window_len - 1 and spec.closed_end and hi >= window_len:
            lo = hi - window_len
        if hi - lo != window_len:
            continue
        win = can50[lo:hi]
        if bool(np.isfinite(win).all()):
            wins.append(win)
    return np.stack(wins).astype(np.float32) if wins else empty


# -------------------------------------------------------------------------------- the fit
def _f32(values: NDArray[np.float64]) -> tuple[float, ...]:
    """float32-rounded values as Python floats (the bake-off's constant precision)."""
    return tuple(float(v) for v in values.astype(np.float32))


def _fit_normalizer(rows: F64) -> TsNormalizer:
    """``rows`` ``(R, C)`` finite 50 Hz canonical rows -> normalizer constants."""
    if rows.shape[0] == 0:
        raise ValueError("no finite train rows to fit the normalizer on")
    a = np.abs(rows)
    scale = np.ones(rows.shape[1], dtype=np.float64)
    for c in range(rows.shape[1]):
        nz = a[:, c][a[:, c] > _ABS_EPS]
        if nz.size:
            scale[c] = float(np.median(nz))
    y = np.sign(rows) * np.log1p(a / scale)
    std = np.maximum(y.std(axis=0), _STD_FLOOR)
    return TsNormalizer(scale=_f32(scale), mean=_f32(y.mean(axis=0)), std=_f32(std))


def _raw_features(windows: F32, normalizer: TsNormalizer) -> F64:
    parts = [
        raw_summary_features(windows[lo : lo + _CHUNK], normalizer)
        for lo in range(0, windows.shape[0], _CHUNK)
    ]
    return np.concatenate(parts, axis=0)


def fit_artifact(
    can50_per_episode: Sequence[F32],
    windows: F32,
    *,
    sample_rate_hz: float,
) -> TsSummaryArtifact:
    """Constants artifact from train ``canonical_50hz`` arrays and train windows.

    Pure and deterministic: the same inputs in the same order give the same bytes. Non-finite
    50 Hz rows are ignored by the normalizer fit; ``windows`` must be finite ``(N, T, C)``.
    """
    if windows.ndim != 3 or windows.shape[0] == 0:
        raise ValueError("need at least one train window of shape (N, window_len, channels)")
    n_win, window_len, channels = (int(s) for s in windows.shape)
    if not can50_per_episode:
        raise ValueError("need at least one train episode")
    rows = np.concatenate([np.asarray(c, dtype=np.float64) for c in can50_per_episode], axis=0)
    if rows.ndim != 2 or rows.shape[1] != channels:
        raise ValueError(f"canonical rows must have {channels} channels, got {rows.shape}")
    rows = rows[np.isfinite(rows).all(axis=1)]
    normalizer = _fit_normalizer(rows)
    feats = _raw_features(windows, normalizer)
    if feats.shape != (n_win, 5 * channels) or not bool(np.isfinite(feats).all()):
        raise ValueError("raw summary features are not finite on the train windows")
    standardizer = TsFeatureStandardizer(
        mean=_f32(feats.mean(axis=0)), std=_f32(feats.std(axis=0) + _FEATURE_STD_EPS)
    )
    return TsSummaryArtifact(
        window_len=window_len,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        normalizer=normalizer,
        feature_standardizer=standardizer,
    )


def write_artifact(artifact: TsSummaryArtifact, path: Path) -> bool:
    """Write the canonical bytes if they differ; returns whether the file changed (atomic)."""
    data = artifact.canonical_bytes()
    if path.is_file() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def verify_artifact(path: Path, *, expected_revision: str | None = None) -> str:
    """Load ``path``, check shapes, canonical form and hash; returns the 40-hex revision.

    Raises :class:`ValueError` when the schema/shape validation fails, the file is not the
    canonical byte form (so the file hash would not equal the revision), a constant is not finite
    and positive where required, or ``expected_revision`` (>= 7 hex) is not a prefix of the hash.
    """
    artifact = load_artifact(path)  # schema, shapes, positivity (TsSummaryArtifact validators)
    raw = path.read_bytes()
    if raw != artifact.canonical_bytes():
        raise ValueError(f"{path.name}: not in canonical byte form (rewrite with write_artifact)")
    revision = hashlib.sha256(raw).hexdigest()[: len(artifact.revision)]
    if revision != artifact.revision:  # pragma: no cover - guarded by the canonical-form check
        raise ValueError(f"{path.name}: revision mismatch")
    if artifact.dims != 5 * artifact.channels:
        raise ValueError(f"{path.name}: dims {artifact.dims} != 5 * channels")
    if expected_revision is not None and not (
        len(expected_revision) >= 7 and revision.startswith(expected_revision)
    ):
        raise ValueError(
            f"{path.name}: revision {revision} does not match expected {expected_revision!r}"
        )
    return revision


# ------------------------------------------------------------------------------ the stage
@dataclass(frozen=True, slots=True)
class TrainTsReport:
    """Outcome of one :func:`train_ts_summary` run (no absolute paths beyond ``artifact_path``)."""

    n_pool: int  # episodes of the configured corpora
    n_episodes: int  # train episodes used for the fit
    n_skipped: int  # train episodes dropped (excluded failure mode, no usable windows)
    n_windows: int
    n_rows: int  # finite 50 Hz rows behind the normalizer
    split_digest: str  # sha256[:16] of the sorted train episode ids (after the split, before skips)
    artifact_path: str
    revision: str  # 40 lowercase hex: the `ts_embed` revision
    dims: int
    written: bool  # False when the existing artifact already had these bytes
    seconds: float


def train_ts_summary(
    config_path: str | Path | None = None,
    *,
    output: str | Path | None = None,
    settings: Settings | None = None,
) -> TrainTsReport:
    """Fit the constants on the lake's train episodes and write the artifact (idempotent).

    ``config_path`` defaults to ``configs/pipeline/ts_encoder.yaml``; ``output`` overrides the
    configured artifact path (relative paths are anchored at the repository root);
    ``settings`` selects the lake (default :func:`get_settings`). Re-running on an unchanged lake
    leaves the file untouched and returns the same revision.
    """
    started = _time.perf_counter()
    cfg = load_ts_encoder_config(config_path)
    cfg_settings = settings if settings is not None else get_settings()
    paths = LakePaths.from_settings(cfg_settings)
    catalog = Catalog(paths)
    records = [r for run in cfg.corpora for r in catalog.query_episodes(run_id=run)]
    if not records:
        raise ValueError(f"no episodes in the catalog for corpora {list(cfg.corpora)}")
    excluded = {m.value for m in cfg.exclude_failure_modes}
    mode_of = {r.episode_id: r.failure_mode.value for r in records}
    train_ids, _ = split_episode_ids(list(mode_of), cfg.split)
    if not train_ids:
        raise ValueError("the split left no train episodes")
    usable = [i for i in train_ids if mode_of[i] not in excluded]

    windowing = load_windowing_config(_repo_path(cfg.windowing))
    can50s: list[F32] = []
    chunks: list[F32] = []
    for episode_id in usable:
        with open_telemetry(str(paths.telemetry_zarr(episode_id))) as reader:
            time = reader.time
            can50 = reader.read_array("canonical_50hz").astype(np.float32)
        wins = episode_windows(time, can50, windowing, cfg.window_len)
        if wins.shape[0] == 0:
            continue
        can50s.append(can50)
        chunks.append(wins)
    if not chunks:
        raise ValueError("no train windows (every train episode was empty or ragged)")
    windows = np.concatenate(chunks, axis=0)
    artifact = fit_artifact(can50s, windows, sample_rate_hz=cfg.sample_rate_hz)
    target = _repo_path(output if output is not None else cfg.output)
    written = write_artifact(artifact, target)
    n_rows = int(sum(int(np.isfinite(c).all(axis=1).sum()) for c in can50s))
    return TrainTsReport(
        n_pool=len(mode_of),
        n_episodes=len(can50s),
        n_skipped=len(train_ids) - len(can50s),
        n_windows=int(windows.shape[0]),
        n_rows=n_rows,
        split_digest=_digest(train_ids),
        artifact_path=str(target),
        revision=artifact.revision,
        dims=artifact.dims,
        written=written,
        seconds=round(_time.perf_counter() - started, 3),
    )
