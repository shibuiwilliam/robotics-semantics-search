"""Tier-1 `Episode` contract and simulation configuration (CLAUDE.md section 4.1).

Frames: this module carries no spatial vectors; scalar parameters are SI (see suffixes).
"""

from __future__ import annotations

import json
import platform as _platform
from enum import StrEnum
from typing import Annotated, Any, Final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)

from ._json import assert_finite_json
from .raw import TIMESTEP_SEC_DEFAULT
from .uri import StorageURI

ULID_PATTERN: Final[str] = r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$"
"""26 chars of Crockford base32 (no I, L, O, U), upper case; first char <= 7 (128-bit limit)."""

SHA256_PATTERN: Final[str] = r"^[0-9a-f]{64}$"
GIT_COMMIT_PATTERN: Final[str] = r"^[0-9a-f]{7,40}$"

UlidStr = Annotated[str, StringConstraints(pattern=ULID_PATTERN)]
Sha256Hex = Annotated[str, StringConstraints(pattern=SHA256_PATTERN)]
GitCommit = Annotated[str, StringConstraints(pattern=GIT_COMMIT_PATTERN)]
NonEmptyStr = Annotated[str, StringConstraints(min_length=1)]

PLATFORM_PATTERN: Final[str] = r"^(darwin|linux|windows)-(arm64|x86_64)$"
"""``<os>-<arch>``, e.g. ``darwin-arm64`` (lower-case ``sys.platform``-style OS name)."""

MAX_RANDOM_SEED: Final[int] = 2**63 - 1

_OS_TOKENS: Final[dict[str, str]] = {"darwin": "darwin", "linux": "linux", "windows": "windows"}
_ARCH_TOKENS: Final[dict[str, str]] = {
    "arm64": "arm64",
    "aarch64": "arm64",
    "x86_64": "x86_64",
    "amd64": "x86_64",
}


def platform_token() -> str:
    """Current ``<os>-<arch>`` token matching ``PLATFORM_PATTERN`` (e.g. ``darwin-arm64``).

    Built from ``platform.system()`` / ``platform.machine()``; arm64/aarch64 and x86_64/amd64
    are normalised. Raises ``ValueError`` on an unsupported OS or CPU.
    """
    system = _platform.system().lower()
    machine = _platform.machine().lower()
    if system not in _OS_TOKENS or machine not in _ARCH_TOKENS:
        raise ValueError(f"unsupported platform: system={system!r} machine={machine!r}")
    return f"{_OS_TOKENS[system]}-{_ARCH_TOKENS[machine]}"


KNOWN_LIGHTING_PRESETS: Final[tuple[str, ...]] = ("default", "dim", "bright", "warm", "cool")
"""Documented lighting presets. ``lighting_preset`` is an open string (new presets are config)."""

DEFAULT_TIMESTEP_SEC: Final[float] = TIMESTEP_SEC_DEFAULT
"""500 Hz physics step (CLAUDE.md section 4.2); alias of ``raw.TIMESTEP_SEC_DEFAULT``."""


class CtrlMode(StrEnum):
    position = "position"
    velocity = "velocity"
    torque = "torque"
    impedance = "impedance"


class FailureMode(StrEnum):
    none = "none"
    slip = "slip"
    drop = "drop"
    collision = "collision"
    timeout = "timeout"
    divergence = "divergence"


class DomainRandParams(BaseModel):
    """Concrete (sampled) domain-randomization values for one episode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    object_mass_kg: FiniteFloat = Field(gt=0.0)
    surface_friction: FiniteFloat = Field(ge=0.0)  # dimensionless Coulomb coefficient
    gravity_mps2: FiniteFloat = Field(
        ge=0.0, le=100.0
    )  # magnitude along -z, world frame; 0 = zero-g
    lighting_preset: NonEmptyStr = "default"
    disturbance_force_n: FiniteFloat = Field(default=0.0, ge=0.0)  # magnitude, world frame


class SimConfig(BaseModel):
    """Everything `sim/` needs to build and roll out one episode (besides the seed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    robot_model: NonEmptyStr
    task_type: NonEmptyStr
    ctrl_mode: CtrlMode
    params: DomainRandParams
    duration_sec: FiniteFloat = Field(gt=0.0)
    timestep_sec: FiniteFloat = Field(default=DEFAULT_TIMESTEP_SEC, gt=0.0)
    render_fps: int = Field(default=30, gt=0)
    render_width_px: int = Field(default=320, gt=0)
    render_height_px: int = Field(default=240, gt=0)
    camera_names: tuple[NonEmptyStr, ...] = ("wrist_cam", "third_person_cam")

    @model_validator(mode="after")
    def _duration_covers_one_step(self) -> SimConfig:
        if self.duration_sec < self.timestep_sec:
            raise ValueError("duration_sec must be >= timestep_sec")
        if len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("camera_names must be unique")
        return self


class EpisodeRecord(BaseModel):
    """Tier-1 catalog row (`data/lake/catalog/episodes.parquet`). Flat on purpose.

    ``controller_params`` is a free-form JSON object (finite numbers only, at any depth); the
    catalog stores it as a JSON string column (see ``to_catalog_row``). ``frozen`` forbids
    attribute assignment but inner containers stay mutable and the model is not hashable.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Identity / reproducibility
    episode_id: UlidStr
    run_id: NonEmptyStr
    mjcf_sha256: Sha256Hex
    asset_manifest_sha256: Sha256Hex
    menagerie_commit: GitCommit
    mjcf_uri: StorageURI
    mujoco_version: NonEmptyStr
    platform: Annotated[str, StringConstraints(pattern=PLATFORM_PATTERN)]
    random_seed: int = Field(ge=0, le=MAX_RANDOM_SEED)
    controller_id: NonEmptyStr
    controller_params: dict[str, JsonValue] = Field(default_factory=lambda: {})
    policy_checkpoint_uri: StorageURI | None = None

    # Params
    robot_model: NonEmptyStr
    task_type: NonEmptyStr
    object_mass_kg: FiniteFloat = Field(gt=0.0)
    surface_friction: FiniteFloat = Field(ge=0.0)
    gravity_mps2: FiniteFloat = Field(ge=0.0, le=100.0)
    ctrl_mode: CtrlMode
    lighting_preset: NonEmptyStr
    disturbance_force_n: FiniteFloat = Field(ge=0.0)

    # Outcomes
    duration_sec: FiniteFloat = Field(gt=0.0)
    task_success: bool
    failure_mode: FailureMode
    total_energy_j: FiniteFloat = Field(ge=0.0)
    physics_stability_score: FiniteFloat = Field(ge=0.0, le=1.0)
    rendered: bool

    def to_catalog_row(self) -> dict[str, Any]:
        """Flat, Parquet-friendly row: enums as str, ``controller_params`` JSON-encoded.

        ``controller_params`` (heterogeneous per episode) becomes the string column
        ``controller_params_json`` (sorted keys, deterministic); everything else is the
        ``model_dump(mode="json")`` value.
        """
        row: dict[str, Any] = self.model_dump(mode="json")
        params: dict[str, JsonValue] = row.pop("controller_params")
        row["controller_params_json"] = json.dumps(
            params, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return row

    @classmethod
    def from_catalog_row(cls, row: dict[str, Any]) -> EpisodeRecord:
        """Inverse of :meth:`to_catalog_row`."""
        data = dict(row)
        data["controller_params"] = json.loads(data.pop("controller_params_json"))
        return cls.model_validate(data)

    @field_validator("controller_params")
    @classmethod
    def _finite_params(cls, v: dict[str, JsonValue]) -> dict[str, JsonValue]:
        assert_finite_json(v, "controller_params")
        return v

    @model_validator(mode="after")
    def _success_excludes_failure(self) -> EpisodeRecord:
        if self.task_success and self.failure_mode is not FailureMode.none:
            raise ValueError("task_success=True requires failure_mode='none'")
        return self
