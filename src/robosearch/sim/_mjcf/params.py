"""Typed inputs of the MJCF builder: scenario parameters and camera configuration."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from robosearch.schemas.episode import CtrlMode
from robosearch.sim.robot_descriptor import ObjectShape

from .lighting import LightingPresetName

__all__ = [
    "CAMERA_NAMES",
    "MAX_FRICTION",
    "MAX_GRAVITY_MPS2",
    "MAX_OBJECT_MASS_KG",
    "RUNTIME_PARAM_KEYS",
    "CameraConfig",
    "SceneParams",
]

CAMERA_NAMES: Final[tuple[str, ...]] = ("wrist_cam", "third_person_cam")
"""Injected cameras, lower-case ids as used by ``frame_timestamps_sec/<cam>`` and ``SimConfig``."""

MAX_OBJECT_MASS_KG: Final[float] = 100.0
MAX_FRICTION: Final[float] = 10.0
MAX_GRAVITY_MPS2: Final[float] = 100.0  # matches schemas.episode.DomainRandParams
MAX_DAMPING_SCALE: Final[float] = 100.0
MAX_RESOLUTION_PX: Final[int] = 8192

RUNTIME_PARAM_KEYS: Final[frozenset[str]] = frozenset(
    {
        "robot_model",
        "task_type",
        "disturbance_force_n",
        "controller_kp_scale",
        "controller_kd_scale",
        "waypoint_jitter_m",
        "ctrl_noise_std",
    }
)
"""Sampled keys that are NOT part of the MJCF: scenario identity (chosen by the caller) and
runtime/controller quantities. ``disturbance_force_n`` in particular is a force the controller
applies to the object while stepping; it is never baked into the XML."""


class SceneParams(BaseModel):
    """Scenario parameters applied in the XML. Defaults are the nominal scene.

    Units: SI. ``surface_friction`` is the Coulomb sliding coefficient (dimensionless),
    ``gravity_mps2`` the magnitude along world ``-z``, ``joint_damping_scale`` multiplies the
    nominal arm-joint damping (see ``FALLBACK_JOINT_DAMPING_NM_S_PER_RAD``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_mass_kg: FiniteFloat = Field(default=0.15, gt=0.0, le=MAX_OBJECT_MASS_KG)
    surface_friction: FiniteFloat = Field(default=1.0, ge=0.0, le=MAX_FRICTION)
    gravity_mps2: FiniteFloat = Field(default=9.81, ge=0.0, le=MAX_GRAVITY_MPS2)
    joint_damping_scale: FiniteFloat = Field(default=1.0, gt=0.0, le=MAX_DAMPING_SCALE)
    lighting_preset: LightingPresetName = "default"
    ctrl_mode: CtrlMode = CtrlMode.position
    # box / cylinder: the template bodies of the base scene; sphere / capsule / ellipsoid exist
    # only in a scenario scene (``build_scene(..., layout=...)``, ADR-0021 D-3)
    object_shape: ObjectShape = "cylinder"

    @classmethod
    def from_sampled(
        cls,
        sampled: Mapping[str, object],
        ignore: Collection[str] = RUNTIME_PARAM_KEYS,
    ) -> SceneParams:
        """Pick the builder's parameters out of a sampler row.

        Keys in ``ignore`` (default :data:`RUNTIME_PARAM_KEYS`) are skipped; any other key the
        builder does not know raises ``ValueError`` so a new sampled parameter cannot be silently
        dropped.
        """
        known = set(cls.model_fields)
        unknown = sorted(k for k in sampled if k not in known and k not in ignore)
        if unknown:
            raise ValueError(f"parameters the MJCF builder does not know: {unknown}")
        return cls.model_validate({k: v for k, v in sampled.items() if k in known})


class CameraConfig(BaseModel):
    """Render size and vertical field of view of one injected camera."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    width_px: int = Field(default=320, gt=0, le=MAX_RESOLUTION_PX)
    height_px: int = Field(default=240, gt=0, le=MAX_RESOLUTION_PX)
    fovy_deg: FiniteFloat = Field(default=45.0, gt=0.0, lt=180.0)
