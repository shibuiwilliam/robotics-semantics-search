"""Typed per-robot controller configuration (``configs/sim/controllers/<robot>.yaml``).

Everything embodiment specific that is *not* a joint / actuator / site name (those come from
:mod:`robosearch.sim.robot_descriptor`) lives here: tool orientation, IK gains, motion
geometry, grasp timing and the documented outcome thresholds. State machines never contain
literals; a new robot adds a YAML file and a registry entry (P1-07b).

Units: SI (``_m``, ``_mps``, ``_sec``, ``_rad``, ``_radps``, ``_n``); frames are ``world`` unless
stated otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictStr, model_validator

__all__ = [
    "CONTROLLER_CONFIG_DIR",
    "ControllerConfig",
    "IkConfig",
    "MotionConfig",
    "NoiseConfig",
    "OutcomeThresholds",
    "load_controller_config",
]


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above config.py")


CONTROLLER_CONFIG_DIR: Final[Path] = _repo_root() / "configs" / "sim" / "controllers"

_Pos = Field(gt=0)
_NonNeg = Field(ge=0)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class IkConfig(_Frozen):
    """Damped-least-squares resolved-rate IK on the tool site."""

    damping: FiniteFloat = _Pos  # DLS lambda (m or rad per unit twist)
    pos_gain_per_sec: FiniteFloat = _Pos  # default; the ``ik_gain`` param overrides it
    rot_gain_per_sec: FiniteFloat = _Pos
    nullspace_gain_per_sec: FiniteFloat = _NonNeg  # pull towards the home posture
    max_joint_speed_radps: FiniteFloat = _Pos
    max_lead_rad: FiniteFloat = _Pos  # |q_cmd - q_measured| cap (anti-windup)
    joint_limit_margin_rad: FiniteFloat = _NonNeg
    servo_lead_gain: FiniteFloat = _NonNeg  # x (kd / kp) of each servo, from the compiled model


class MotionConfig(_Frozen):
    """Waypoint geometry, speeds and phase budgets."""

    hover_height_m: FiniteFloat = _Pos  # pre-grasp height above the grasp pose
    grasp_z_offset_m: FiniteFloat  # tool site above the object centre while grasping
    lift_height_m: FiniteFloat = _Pos
    place_drop_clearance_m: FiniteFloat = _NonNeg  # extra tool height when lowering to place
    retreat_height_m: FiniteFloat = _Pos
    min_move_sec: FiniteFloat = _Pos
    pos_tol_m: FiniteFloat = _Pos
    fine_tol_m: FiniteFloat = _Pos  # tool-site tolerance of the grasp descent (finger centring)
    rot_tol_rad: FiniteFloat = _Pos
    settle_joint_speed_radps: FiniteFloat = _Pos
    timeout_factor: FiniteFloat = Field(gt=1.0)  # move budget = factor * nominal + settle budget
    settle_timeout_sec: FiniteFloat = _Pos
    grasp_dwell_sec: FiniteFloat = _Pos
    release_dwell_sec: FiniteFloat = _Pos
    grasp_jitter_fraction: FiniteFloat = _NonNeg  # of waypoint_jitter_m, at the grasp xy
    place_jitter_fraction: FiniteFloat = _NonNeg
    transit_z_jitter_fraction: FiniteFloat = _NonNeg
    place_offset_min_m: FiniteFloat = _Pos
    place_offset_max_m: FiniteFloat = _Pos
    place_direction_x: FiniteFloat  # unit-ish (x, y) direction of the transport move; the y sign
    place_direction_y: FiniteFloat  # points away from the other object (see pick_place.py)
    place_direction_spread_rad: FiniteFloat = _NonNeg
    pick_place_disturbance: bool  # apply the disturbance pulse during transport too
    hold_min_sec: FiniteFloat = _Pos
    tail_margin_sec: FiniteFloat = _NonNeg  # lift_hold: hold ends this long before the episode

    @model_validator(mode="after")
    def _ordered(self) -> MotionConfig:
        if self.place_offset_min_m > self.place_offset_max_m:
            raise ValueError("place_offset_min_m must be <= place_offset_max_m")
        return self


class NoiseConfig(_Frozen):
    """Correlated (AR(1)) command noise; ``ctrl_noise_std`` is the sampled std."""

    tau_sec: FiniteFloat = _Pos
    joint_scale: FiniteFloat = _NonNeg  # joint-target noise std = ctrl_noise_std * scale (rad)
    gripper_scale: FiniteFloat = _NonNeg  # grasp-strength noise std = ctrl_noise_std * scale


class OutcomeThresholds(_Frozen):
    """Documented ground-truth thresholds (see ``outcomes.py`` for the definitions)."""

    monitor_period_sec: FiniteFloat = _Pos
    contact_force_min_n: FiniteFloat = _NonNeg  # a finger-object contact counts above this
    grasp_confirm_sec: FiniteFloat = _Pos  # both fingers in contact this long => grasp
    contact_loss_sec: FiniteFloat = _Pos  # no finger contact this long => grasp over
    lifted_height_m: FiniteFloat = _Pos  # object centre above its rest height
    slip_displacement_m: FiniteFloat = _Pos  # object moved relative to the tool site
    drop_min_height_m: FiniteFloat = _Pos  # airborne above rest by more than this ...
    drop_fall_speed_mps: FiniteFloat = _Pos  # ... and falling faster than this
    place_tol_m: FiniteFloat = _Pos
    rest_height_tol_m: FiniteFloat = _Pos
    rest_speed_mps: FiniteFloat = _Pos
    hold_min_height_m: FiniteFloat = _Pos  # lift_hold success: still this high at the end
    collision_force_n: FiniteFloat = _Pos  # unexpected-contact normal force threshold
    collision_duration_sec: FiniteFloat = _Pos  # cumulative time above the threshold
    collision_peak_force_n: FiniteFloat = _Pos  # a single sample above this is a collision
    top_contact_normal_z: FiniteFloat = Field(gt=0, le=1)  # |n_z| above this = pressing on top
    divergence_penetration_m: FiniteFloat = _Pos


class ControllerConfig(_Frozen):
    """One embodiment's controller configuration."""

    robot_model: StrictStr
    description: StrictStr
    tool_down_rotation: tuple[FiniteFloat, ...] = Field(min_length=9, max_length=9)
    ik: IkConfig
    motion: MotionConfig
    noise: NoiseConfig
    outcome: OutcomeThresholds


def load_controller_config(filename: str, directory: Path | None = None) -> ControllerConfig:
    """Load and validate ``<directory or CONTROLLER_CONFIG_DIR>/<filename>``."""
    base = CONTROLLER_CONFIG_DIR if directory is None else directory
    path = base / filename
    if not path.is_file():
        raise FileNotFoundError(f"no controller config: {path.name}")
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ControllerConfig.model_validate(raw)
