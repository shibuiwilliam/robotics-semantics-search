"""Weight-free time-series embedder: per-channel summary statistics (``ts_embed``, D-022).

Served through ``hf_local`` as model id ``robosearch-ts-summary``. There are no model weights, no
torch and no network: the only state is a small JSON **constants artifact** fitted on train
episodes (the fit is the pipeline's job, task P2-08; this module only defines the feature map and
loads the constants). Pure NumPy.

Feature definition (identical to the P2-S5 bake-off ``SummaryStats``), for one canonical 50 Hz
window ``x`` of shape ``(T, C)`` = ``(100, 16)`` (CLAUDE.md 4.3):

1. log-standardisation per channel ``c`` with artifact constants ``scale_c, mean_c, std_c``::

       y = sign(x) * log1p(|x| / scale_c);   z = (y - mean_c) / std_c

2. five statistics of ``z`` over time, concatenated **block-major** (all channels of one statistic
   together; index ``k * C + c``): ``mean``, ``std`` (population, ddof 0), ``min``, ``max`` and
   ``slope`` = ``sum_t (t - (T-1)/2) z_t / sum_t (t - (T-1)/2)^2`` (least-squares slope per
   sample) -> ``5 * C`` = 80 values ``f``;
3. feature standardisation with the artifact vectors ``feature_mean, feature_std`` (fitted on
   the train windows' ``f``): ``g = (f - feature_mean) / feature_std``;
4. **L2 normalisation** of ``g`` (rows have unit norm, dot == cosine).

Degenerate input yields a ZERO row, never NaN: a window whose every channel is exactly constant
(zero variance everywhere), a window containing NaN/inf, and a row whose standardised vector has
zero norm. Arithmetic is float64 internally (result cast to float32), so results do not depend on
batch size and are deterministic.

``info().revision`` is the first 40 hex digits of the sha256 of the artifact's canonical bytes
(:meth:`TsSummaryArtifact.canonical_bytes`: key-sorted compact JSON, so whitespace is irrelevant);
a configured ``revision`` that is not a prefix (>= 7 hex) of it is a hard error (invariant 12).
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError, model_validator

from robosearch.providers._extra import extra_str
from robosearch.providers.base import ClosableProviderMixin, ProviderInfo, TSEmbedderSpec
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import ProviderTaskConfig, Tier, get_settings

__all__ = [
    "FEATURE_NAMES",
    "SUMMARY_TS_MODEL_ID",
    "SummaryTSEmbedder",
    "TsNormalizer",
    "TsSummaryArtifact",
    "default_artifact_roots",
    "load_artifact",
    "raw_summary_features",
]

SUMMARY_TS_MODEL_ID: Final = "robosearch-ts-summary"
FEATURE_NAMES: Final[tuple[str, ...]] = ("mean", "std", "min", "max", "slope")
_MAX_ARTIFACT_BYTES: Final = 1 << 20
_CHUNK_ROWS: Final = 4096
_NORM_EPS: Final = 1e-12
_REVISION_HEX: Final = 40
_MIN_REVISION_PREFIX: Final = 7


# ----------------------------------------------------------------------------- artifact
class TsNormalizer(BaseModel):
    """Per-channel log-standardisation constants (``scale`` = median of non-zero ``|x|``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scale: tuple[FiniteFloat, ...]
    mean: tuple[FiniteFloat, ...]
    std: tuple[FiniteFloat, ...]


class TsFeatureStandardizer(BaseModel):
    """Per-feature (``5 * channels``) mean / std of the raw summary features on train windows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mean: tuple[FiniteFloat, ...]
    std: tuple[FiniteFloat, ...]


class TsSummaryArtifact(BaseModel):
    """Schema of the constants JSON (``version`` 1).

    ``{"version": 1, "kind": "robosearch-ts-summary", "window_len": 100, "sample_rate_hz": 50.0,
    "channels": 16, "features": ["mean","std","min","max","slope"],
    "normalizer": {"scale": [C], "mean": [C], "std": [C]},
    "feature_standardizer": {"mean": [5C], "std": [5C]}}``; every ``scale`` / ``std`` entry > 0.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    kind: Literal["robosearch-ts-summary"] = "robosearch-ts-summary"
    window_len: int = Field(gt=1)
    sample_rate_hz: FiniteFloat = Field(gt=0.0)
    channels: int = Field(gt=0)
    features: tuple[str, ...] = FEATURE_NAMES
    normalizer: TsNormalizer
    feature_standardizer: TsFeatureStandardizer

    @model_validator(mode="after")
    def _check_shapes(self) -> Self:
        if self.features != FEATURE_NAMES:
            raise ValueError(f"features must be exactly {list(FEATURE_NAMES)}")
        c = self.channels
        for name in ("scale", "mean", "std"):
            if len(getattr(self.normalizer, name)) != c:
                raise ValueError(f"normalizer.{name} must have {c} entries")
        n_feat = len(FEATURE_NAMES) * c
        for name in ("mean", "std"):
            if len(getattr(self.feature_standardizer, name)) != n_feat:
                raise ValueError(f"feature_standardizer.{name} must have {n_feat} entries")
        positive = self.normalizer.scale + self.normalizer.std + self.feature_standardizer.std
        if min(positive) <= 0.0:
            raise ValueError(
                "normalizer.scale, normalizer.std and feature_standardizer.std must be > 0"
            )
        return self

    @property
    def dims(self) -> int:
        return len(FEATURE_NAMES) * self.channels

    def canonical_bytes(self) -> bytes:
        """Key-sorted compact ASCII JSON of the validated content (the hashed form)."""
        payload = self.model_dump(mode="json")
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
        ).encode("ascii")

    @property
    def revision(self) -> str:
        """First 40 hex digits of ``sha256(canonical_bytes())``."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()[:_REVISION_HEX]

    def write(self, path: Path) -> None:
        """Write the canonical bytes (what P2-08's fit stores); the file hash == the revision's."""
        path.write_bytes(self.canonical_bytes())


def default_artifact_roots() -> tuple[Path, ...]:
    """Allowed artifact roots: the repo checkout (if any) and the configured data dir."""
    roots: list[Path] = [get_settings().data_dir.resolve()]
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            roots.insert(0, parent)
            break
    return tuple(roots)


def _resolve_artifact_path(raw: str, roots: Sequence[Path]) -> Path:
    resolved_roots = [r.resolve() for r in roots]
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = resolved_roots[0] / candidate
    resolved = candidate.resolve()  # follows symlinks: a link out of the roots is rejected below
    if not any(resolved.is_relative_to(root) for root in resolved_roots):
        raise ValueError(
            f"extra.artifact {raw!r} resolves outside the allowed roots (repo, data dir)"
        )
    if not resolved.is_file():
        if not resolved.exists():
            raise ProviderUnavailableError(
                f"ts_embed constants artifact not found: {raw!r} (fit it with the train-ts stage)"
            )
        raise ValueError(f"extra.artifact {raw!r} is not a regular file")
    return resolved


def load_artifact(path: Path) -> TsSummaryArtifact:
    """Read and validate a constants JSON (size-capped; strict schema)."""
    if path.stat().st_size > _MAX_ARTIFACT_BYTES:
        raise ValueError(f"ts constants artifact {path.name!r} exceeds {_MAX_ARTIFACT_BYTES} bytes")
    try:
        return TsSummaryArtifact.model_validate_json(path.read_bytes())
    except ValidationError as exc:
        raise ValueError(f"invalid ts constants artifact {path.name!r}: {exc}") from exc


# ----------------------------------------------------------------------------- feature map
def _f64(values: tuple[float, ...]) -> NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64)


def raw_summary_features(
    windows: NDArray[np.floating],
    normalizer: TsNormalizer,
) -> NDArray[np.float64]:
    """Steps 1-2 of the module docstring: ``(N, T, C)`` -> ``(N, 5 * C)`` float64.

    Single source of truth for the feature layout; the fit (P2-08) calls it on train windows to
    obtain ``feature_mean`` / ``feature_std``. Input must be finite.
    """
    x = np.asarray(windows, dtype=np.float64)  # shape: (N, T, C)
    y = np.sign(x) * np.log1p(np.abs(x) / _f64(normalizer.scale))
    z = (y - _f64(normalizer.mean)) / _f64(normalizer.std)
    t = np.arange(x.shape[1], dtype=np.float64) - (x.shape[1] - 1) / 2.0
    slope = (z * t[None, :, None]).sum(axis=1) / float((t**2).sum())
    return np.concatenate([z.mean(axis=1), z.std(axis=1), z.min(axis=1), z.max(axis=1), slope], 1)


class SummaryTSEmbedder(ClosableProviderMixin):
    """``TSEmbedder`` over per-channel summary statistics; stateless after construction.

    Config: task row with ``model: robosearch-ts-summary``, ``dims`` (optional, must be 80),
    ``revision`` (optional here, mandatory by the config policy; must prefix the artifact hash) and
    ``extra: {artifact: <path>}`` (repo-relative or absolute, inside the repo or the data dir).
    ``allowed_roots`` overrides those roots (tests).
    """

    def __init__(
        self,
        cfg: ProviderTaskConfig,
        *,
        task: str = "ts_embed",
        allowed_roots: Sequence[Path] | None = None,
    ) -> None:
        if cfg.model != SUMMARY_TS_MODEL_ID:
            raise ValueError(f"{task}: model must be {SUMMARY_TS_MODEL_ID!r}, got {cfg.model!r}")
        unknown = sorted(set(cfg.extra) - {"artifact"})
        if unknown:
            raise ValueError(f"{task}: unknown extra keys {unknown}; only 'artifact' is accepted")
        raw = extra_str(cfg.extra, "artifact", None)
        if raw is None or not raw.strip():
            raise ValueError(f"{task}: extra.artifact (path of the constants JSON) is required")
        roots = tuple(allowed_roots) if allowed_roots is not None else default_artifact_roots()
        artifact = load_artifact(_resolve_artifact_path(raw, roots))
        if cfg.dims is not None and cfg.dims != artifact.dims:
            raise ValueError(
                f"{task}: configured dims {cfg.dims} != {artifact.dims} of the constants artifact"
            )
        revision = artifact.revision
        pinned = cfg.revision
        if pinned is not None and not (
            len(pinned) >= _MIN_REVISION_PREFIX and revision.startswith(pinned)
        ):
            raise ValueError(
                f"{task}: configured revision {pinned!r} does not match the constants artifact "
                f"hash {revision!r} (embedding-space integrity)"
            )
        self._artifact = artifact
        self._info = ProviderInfo(
            provider="hf_local",
            model=SUMMARY_TS_MODEL_ID,
            revision=revision,
            dims=artifact.dims,
            tier=Tier.LOCAL,
            task=task,
        )
        self._spec = TSEmbedderSpec(
            window_len=artifact.window_len,
            sample_rate_hz=artifact.sample_rate_hz,
            channels=artifact.channels,
        )
        self._feature_mean = _f64(artifact.feature_standardizer.mean)
        self._feature_std = _f64(artifact.feature_standardizer.std)
        self._lock = threading.Lock()
        self._closed = False

    @property
    def info(self) -> ProviderInfo:
        return self._info

    @property
    def spec(self) -> TSEmbedderSpec:
        return self._spec

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def embed_windows(self, windows: NDArray[np.float32]) -> NDArray[np.float32]:
        if self._closed:
            raise ProviderUnavailableError("ts_embed provider is closed")
        spec = self._spec
        arr = np.asarray(windows)
        if arr.dtype.kind != "f":
            raise ValueError(f"windows must be a float array, got {arr.dtype}")
        if arr.ndim != 3 or arr.shape[1:] != (spec.window_len, spec.channels):
            raise ValueError(
                f"windows must have shape (N, {spec.window_len}, {spec.channels}), "
                f"got {tuple(arr.shape)}"
            )
        out = np.zeros((arr.shape[0], self._artifact.dims), dtype=np.float32)
        for lo in range(0, arr.shape[0], _CHUNK_ROWS):
            out[lo : lo + _CHUNK_ROWS] = self._embed_chunk(arr[lo : lo + _CHUNK_ROWS])
        return out

    def _embed_chunk(self, chunk: NDArray[np.floating]) -> NDArray[np.float32]:
        x = chunk.astype(np.float32).astype(np.float64)  # shape: (n, T, C); contract is float32
        ok = np.isfinite(x).all(axis=(1, 2)) & ~(x.max(axis=1) == x.min(axis=1)).all(axis=1)
        out = np.zeros((x.shape[0], self._artifact.dims), dtype=np.float32)
        if not ok.any():
            return out
        with np.errstate(all="ignore"):
            f = raw_summary_features(x[ok], self._artifact.normalizer)
            g = (f - self._feature_mean) / self._feature_std
            norm = np.linalg.norm(g, axis=1, keepdims=True)
            rows = np.where(norm > _NORM_EPS, g / np.maximum(norm, _NORM_EPS), 0.0)
        rows = rows.astype(np.float32)
        rows[~np.isfinite(rows).all(axis=1)] = 0.0
        out[ok] = rows
        return out
