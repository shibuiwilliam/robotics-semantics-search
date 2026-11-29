"""The ship config of ADR-0012 (``configs/ltr/ship.yaml``): which profiles serve a model.

G3 (rev1) is decided on the SHIPPED profiles; a profile in ``rrf_fallback_profiles`` serves the RRF
order (its model files stay on disk, unchanged) and is excluded from the G3 conjunction. The config
also records the deviations from the section 1.3 targets that the user approved (ADR-0012 D-3).

Contract (ADR-0012 D-7.9): unknown keys are rejected; ``shipped_model_profiles`` and the keys of
``rrf_fallback_profiles`` are disjoint, are :class:`~robosearch.schemas.RankingProfile` values and
together cover all of them; every fallback entry has a non-empty ``reason``; at least one profile is
shipped; ``approved_deviations`` are gate target ids (:data:`GATE_TARGET_IDS`) and carry the date of
the user's approval (``approved_on``) and the ``quality_digest`` of the evidence report the user
approved them on (``evidence_quality_digest``, next to ``evidence_run``): the gate honours them only
for a report with that digest. Imports only ``schemas`` and ``yaml`` (L5 sibling of the serving
wiring that reads it; the API layer calls :func:`load_ship_config`).

A missing or invalid file is a :class:`ShipConfigError` (its message carries no filesystem path);
the serving side must then fail safe (no model is served), see ADR-0012 D-8.2.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from robosearch.schemas import RankingProfile

__all__ = [
    "GATE_TARGET_IDS",
    "SHIP_FILE",
    "FallbackEntry",
    "ShipConfig",
    "ShipConfigError",
    "default_ship_config_path",
    "load_ship_config",
    "ship_config_sha256",
]

SHIP_FILE: Final[str] = "ship.yaml"
GATE_TARGET_IDS: Final[frozenset[str]] = frozenset(
    {
        "scene_discovery:ndcg@10",
        "sensor_anomaly_debug:recall_episode@50",
        "sensor_anomaly_debug:mrr",
        "training_data_mining:diversity_gain",
        "training_data_mining:corrupted_rate",
        "sim_config_match:param_error",
        "scene_discovery:latency_p95",
        "sensor_anomaly_debug:latency_p95",
        "sim_config_match:latency_p95",
        "sensor_anomaly_debug:dtw_200",
    }
)
"""The target ids of ``ltr/_eval/gate.py`` (``tests/ranking_eval``), as ``<profile>:<target>``."""
_ALL: Final[frozenset[str]] = frozenset(p.value for p in RankingProfile)


class ShipConfigError(ValueError):
    """``ship.yaml`` is missing or invalid; messages carry no filesystem paths."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FallbackEntry(_Frozen):
    """Why a profile serves the RRF order."""

    reason: str = Field(min_length=1)


class ShipConfig(_Frozen):
    """The validated ``configs/ltr/ship.yaml``."""

    version: Literal[1]
    adr: Literal["0012"]
    g3_rule: Literal["adr-0012-rev1"]
    decided_on: date
    evidence_run: str = Field(min_length=1)
    # quality_digest of the evidence report; required when deviations are approved
    evidence_quality_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    shipped_model_profiles: tuple[str, ...]
    rrf_fallback_profiles: dict[str, FallbackEntry]
    approved_on: date | None = None
    approved_deviations: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> ShipConfig:
        shipped = list(self.shipped_model_profiles)
        fallback = list(self.rrf_fallback_profiles)
        if not shipped:
            raise ValueError("at least one profile must be shipped")
        if len(set(shipped)) != len(shipped):
            raise ValueError("shipped_model_profiles has duplicates")
        for name in (*shipped, *fallback):
            if name not in _ALL:
                raise ValueError(
                    f"{name!r} is not a ranking profile (expected one of {sorted(_ALL)})"
                )
        both = set(shipped) & set(fallback)
        if both:
            raise ValueError(f"profiles both shipped and rrf_fallback: {sorted(both)}")
        missing = _ALL - set(shipped) - set(fallback)
        if missing:
            raise ValueError(f"profiles neither shipped nor rrf_fallback: {sorted(missing)}")
        deviations = list(self.approved_deviations)
        if len(set(deviations)) != len(deviations):
            raise ValueError("approved_deviations has duplicates")
        unknown = sorted(set(deviations) - GATE_TARGET_IDS)
        if unknown:
            raise ValueError(
                f"approved_deviations {unknown} are not gate target ids {sorted(GATE_TARGET_IDS)}"
            )
        if deviations and self.approved_on is None:
            raise ValueError("approved_deviations need the date of the approval (approved_on)")
        if deviations and self.evidence_quality_digest is None:
            raise ValueError(
                "approved_deviations need the evidence they were approved on "
                "(evidence_quality_digest)"
            )
        return self

    @property
    def shipped(self) -> frozenset[str]:
        """The profiles that serve their model."""
        return frozenset(self.shipped_model_profiles)

    @property
    def fallback(self) -> frozenset[str]:
        """The profiles that serve the RRF order."""
        return frozenset(self.rrf_fallback_profiles)

    def is_fallback(self, profile: str) -> bool:
        return profile in self.rrf_fallback_profiles

    def fallback_reason(self, profile: str) -> str | None:
        """The recorded reason of a fallback profile (``None`` for a shipped one)."""
        entry = self.rrf_fallback_profiles.get(profile)
        return None if entry is None else entry.reason

    def report_block(self) -> dict[str, Any]:
        """The ``ship`` block of ``report.json`` (ADR-0012 D-7.3): hash and the two lists."""
        return {
            "sha256": ship_config_sha256(self),
            "shipped_model_profiles": list(self.shipped_model_profiles),
            "rrf_fallback_profiles": list(self.rrf_fallback_profiles),
        }


def default_ship_config_path() -> Path:
    """``configs/ltr/ship.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / SHIP_FILE
        if candidate.is_file():
            return candidate
    raise ShipConfigError(f"configs/ltr/{SHIP_FILE} not found above this module")


def _read_failure(exc: Exception) -> str:
    """What went wrong while reading, without the path an ``OSError`` message carries."""
    if isinstance(exc, OSError):
        return f"{type(exc).__name__} ({exc.strerror or 'I/O error'})"
    if isinstance(exc, yaml.MarkedYAMLError) and exc.problem_mark is not None:
        mark = exc.problem_mark
        return f"{type(exc).__name__} at line {mark.line + 1}, column {mark.column + 1}"
    return type(exc).__name__


def _invalid_fields(exc: ValidationError) -> str:
    """``field: reason`` of every error; the offending input values are not echoed."""
    return "; ".join(
        f"{'.'.join(str(part) for part in e['loc']) or 'config'}: {e['msg']}"
        for e in exc.errors(include_url=False, include_input=False, include_context=False)
    )


def load_ship_config(path: Path | str | None = None) -> ShipConfig:
    """Parse and validate the ship config (default: the repository's).

    The error is raised without its cause: a logged traceback must not carry the file path either.
    """
    target = Path(path) if path is not None else default_ship_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ShipConfigError(f"cannot read {SHIP_FILE}: {_read_failure(exc)}") from None
    try:
        return ShipConfig.model_validate(raw)
    except ValidationError as exc:
        raise ShipConfigError(f"{SHIP_FILE} is invalid: {_invalid_fields(exc)}") from None


def ship_config_sha256(cfg: ShipConfig) -> str:
    """sha256 of the canonical JSON of the validated config (formatting-independent)."""
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
