"""Typed loader of ``configs/search/dtw.yaml`` (exact Subsequence DTW parameters)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.schemas.raw import CANONICAL_CHANNELS, DERIVED_CHANNELS

__all__ = [
    "FORCE_CHANNEL",
    "CacheConfig",
    "ChannelSpec",
    "DtwConfig",
    "DtwConfigError",
    "UnmeasuredConfig",
    "default_dtw_path",
    "load_dtw_config",
    "parse_dtw_config",
]

DTW_FILE: Final[str] = "dtw.yaml"
FORCE_CHANNEL: Final[str] = "total_normal_force_n"
"""The channel the force features read (CLAUDE.md 4.6): ``subseq_dtw_force`` from
``TsMatch.channel_distances`` and ``xcorr_peak_force`` from ``TsMatch.xcorr_peak``. A missing
entry reads downstream as 0.0 (for a distance: a perfect match), so ``dtw.yaml`` must list it in
``channels`` and use it as ``xcorr.channel``."""
STORED_RATE_HZ: Final[int] = 50
"""Rate of ``canonical_50hz`` (a layout constant, ``raw.CANONICAL_DOWNSAMPLE_FACTOR`` x 500 Hz)."""

_KNOWN_CHANNELS: Final[frozenset[str]] = frozenset(CANONICAL_CHANNELS) | frozenset(DERIVED_CHANNELS)


class DtwConfigError(ValueError):
    """``dtw.yaml`` is missing, unparsable or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChannelSpec(_Frozen):
    """Fixed amplitude scale (channel units) and relative weight of one DTW channel."""

    scale: FiniteFloat = Field(gt=0.0)
    weight: FiniteFloat = Field(gt=0.0)


class QueryLimits(_Frozen):
    min_len_samples: int = Field(ge=2)
    max_len_sec: FiniteFloat = Field(gt=0.0)
    inactive_level_scaled: FiniteFloat = Field(ge=0.0)
    min_range_scaled: FiniteFloat = Field(ge=0.0)


class WindowConfig(_Frozen):
    pad_sec: FiniteFloat = Field(ge=0.0)
    min_query_ratio: FiniteFloat = Field(ge=1.0)
    max_window_sec: FiniteFloat = Field(gt=0.0)


class UnmeasuredConfig(_Frozen):
    """Raw values emitted for a channel the query did not measure (never a 'perfect' 0.0)."""

    distance_fill: FiniteFloat = Field(gt=0.0)  # per-channel mean cost; >= cost_clip (the worst)
    xcorr_fill: FiniteFloat = Field(ge=-1.0, le=1.0)  # xcorr peak when undefined (no evidence)


class XcorrConfig(_Frozen):
    channel: str
    max_lag_sec: FiniteFloat = Field(ge=0.0)

    @model_validator(mode="after")
    def _canonical_column(self) -> XcorrConfig:
        if self.channel not in CANONICAL_CHANNELS:
            raise ValueError(f"xcorr.channel must be a stored canonical channel: {self.channel!r}")
        return self


class IoConfig(_Frozen):
    workers: int = Field(ge=1, le=64)


class CacheConfig(_Frozen):
    max_mb: FiniteFloat = Field(ge=0.0)
    max_episode_samples: int = Field(ge=1)


class DtwConfig(_Frozen):
    """The validated content of ``dtw.yaml``."""

    version: int
    sample_rate_hz: int
    band_ratio: FiniteFloat = Field(ge=0.0, le=1.0)
    cost_clip: FiniteFloat = Field(gt=0.0)
    channels: Mapping[str, ChannelSpec] = Field(min_length=1)
    query: QueryLimits
    window: WindowConfig
    unmeasured: UnmeasuredConfig = UnmeasuredConfig(distance_fill=4.0, xcorr_fill=0.0)
    xcorr: XcorrConfig
    io: IoConfig
    cache: CacheConfig

    @model_validator(mode="after")
    def _consistent(self) -> DtwConfig:
        if self.sample_rate_hz != STORED_RATE_HZ:
            raise ValueError(f"sample_rate_hz must be {STORED_RATE_HZ} (canonical_50hz)")
        unknown = sorted(set(self.channels) - _KNOWN_CHANNELS)
        if unknown:
            raise ValueError(f"unknown DTW channels {unknown}; allowed {sorted(_KNOWN_CHANNELS)}")
        if FORCE_CHANNEL not in self.channels:
            raise ValueError(
                f"channels must include {FORCE_CHANNEL!r}: the force features read it and a "
                "missing distance would read as 0.0 (a perfect match)"
            )
        if self.xcorr.channel != FORCE_CHANNEL:
            raise ValueError(
                f"xcorr.channel must be {FORCE_CHANNEL!r}: the force xcorr feature reads only it"
            )
        if self.window.max_window_sec < self.window.min_query_ratio * self.query.max_len_sec:
            raise ValueError("window.max_window_sec must be >= min_query_ratio * max_len_sec")
        if self.unmeasured.distance_fill < self.cost_clip:
            raise ValueError("unmeasured.distance_fill must be >= cost_clip (the worst real value)")
        return self

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Configured channels in file order."""
        return tuple(self.channels)

    @property
    def max_query_samples(self) -> int:
        return int(self.query.max_len_sec * self.sample_rate_hz)

    def with_cache_mb(self, max_mb: float) -> DtwConfig:
        """A copy with a different cache size (``0`` disables the cache)."""
        return self.model_copy(update={"cache": self.cache.model_copy(update={"max_mb": max_mb})})

    def with_workers(self, workers: int) -> DtwConfig:
        """A copy with a different thread count (tests, ``ROBOSEARCH_WORKERS``)."""
        return self.model_copy(update={"io": IoConfig(workers=workers)})


def default_dtw_path() -> Path:
    """``configs/search/dtw.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "search" / DTW_FILE
        if candidate.is_file():
            return candidate
    raise DtwConfigError(f"configs/search/{DTW_FILE} not found above {__file__}")


def parse_dtw_config(raw: object) -> DtwConfig:
    """Validate an already parsed YAML document (used by the loader and by tests)."""
    if not isinstance(raw, dict):
        raise DtwConfigError("dtw.yaml must be a mapping")
    doc: dict[str, Any] = {str(k): v for k, v in raw.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    try:
        return DtwConfig.model_validate(doc)
    except ValueError as exc:
        raise DtwConfigError(f"invalid {DTW_FILE}: {exc}") from exc


def load_dtw_config(path: Path | str | None = None) -> DtwConfig:
    """Parse and validate ``dtw.yaml`` (default: the repository's ``configs/search``)."""
    target = Path(path) if path is not None else default_dtw_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise DtwConfigError(f"cannot read {target.name}: {exc}") from exc
    return parse_dtw_config(raw)
