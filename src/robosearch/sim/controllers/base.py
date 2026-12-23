"""Backend-agnostic controller contract (CLAUDE.md 4.2 Pass 1 steps 3 and 6).

A :class:`Controller` is driven once per physics step by *some* stepping loop (the Pass 1
worker loop, :func:`robosearch.sim.controllers.runner.rollout`, or a future MJX / Warp backend).
It only reads ``model`` / ``data`` fields that every backend exposes (``qpos``, ``qvel``,
``time``, kinematics arrays, ``contact``) and writes ``data.ctrl`` (and ``data.xfrc_applied``
for disturbances); it never calls ``mj_step`` and never owns the loop, a clock or a global RNG.

The ``model`` / ``data`` arguments are typed ``Any`` on purpose: ``mujoco.MjModel`` /
``mujoco.MjData`` today, an MJX-compatible view later (CLAUDE.md invariant: untyped third-party
APIs stay behind thin boundaries).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERPlanExec, plan_exec_sha256
from robosearch.sim.robot_descriptor import ObjectShape

__all__ = [
    "NON_CONTROLLER_KEYS",
    "Controller",
    "ControllerParams",
    "MjData",
    "MjModel",
    "Outcome",
]

type MjModel = Any
"""``mujoco.MjModel`` (or an MJX-compatible model)."""
type MjData = Any
"""``mujoco.MjData`` (or an MJX-compatible state)."""

NON_CONTROLLER_KEYS: Final[frozenset[str]] = frozenset(
    {
        # scenario identity, consumed by the registry / builder
        "robot_model",
        "task_type",
        "lighting_preset",
        # physical parameters applied to the compiled model by the MJCF builder
        "object_mass_kg",
        "surface_friction",
        "gravity_mps2",
        "joint_damping_scale",
        "controller_kp_scale",
        "controller_kd_scale",
    }
)
"""Sampled keys that are legitimately present in the sampler dict but not controller inputs."""


class ControllerParams(BaseModel):
    """Validated controller inputs, built from the sampled parameter dict.

    Unknown keys raise (a typo must not silently fall back to a default); the keys in
    :data:`NON_CONTROLLER_KEYS` are accepted and dropped by :meth:`from_sampled`. Missing keys
    take the defaults below, so tests can specify only what they vary.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    waypoint_jitter_m: FiniteFloat = Field(default=0.0, ge=0.0, le=0.1)
    ctrl_noise_std: FiniteFloat = Field(default=0.0, ge=0.0, le=0.1)
    disturbance_force_n: FiniteFloat = Field(default=0.0, ge=0.0, le=200.0)
    duration_sec: FiniteFloat = Field(default=10.0, ge=4.0, le=30.0)
    # box / cylinder: the template bodies; sphere / capsule / ellipsoid only in scenario scenes
    # (ADR-0021 D-1, D-3). The dumped value is what the catalog records, so the widening does not
    # change any legacy episode.
    target_object: ObjectShape = "cylinder"
    grasp_strength: FiniteFloat = Field(default=1.0, ge=0.0, le=1.0)  # 1 = fully closed command
    lift_speed_mps: FiniteFloat = Field(default=0.2, ge=0.02, le=1.0)
    approach_speed_mps: FiniteFloat = Field(default=0.3, ge=0.05, le=1.0)
    ik_gain_per_sec: FiniteFloat = Field(default=6.0, ge=1.0, le=30.0)
    disturbance_time_frac: FiniteFloat = Field(default=0.5, ge=0.0, le=1.0)
    disturbance_duration_sec: FiniteFloat = Field(default=0.15, ge=0.01, le=1.0)
    # ER-planned rollouts (ADR-0023 A-22): the executable projection of a plan (``ERPlanExec`` as a
    # JSON object) and its sha256 (``plan_exec_sha256``). Both ``None`` for every scripted
    # controller, and then absent from the dump (below), so legacy ``controller_params`` stay
    # byte-identical.
    er_plan: dict[str, JsonValue] | None = None
    er_plan_sha256: str | None = None

    @model_validator(mode="after")
    def _check_er_plan(self) -> ControllerParams:
        if (self.er_plan is None) != (self.er_plan_sha256 is None):
            raise ValueError("er_plan and er_plan_sha256 come together")
        if self.er_plan is None or self.er_plan_sha256 is None:
            return self
        plan = ERPlanExec.model_validate(self.er_plan)  # ValueError: not a valid er-plan-exec-v1
        if plan_exec_sha256(plan) != self.er_plan_sha256:
            raise ValueError("er_plan_sha256 does not equal plan_exec_sha256(er_plan)")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_er_plan(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Drop ``er_plan`` / ``er_plan_sha256`` while ``None`` (legacy dumps stay unchanged)."""
        dumped: dict[str, object] = handler(self)
        for key in ("er_plan", "er_plan_sha256"):
            if dumped.get(key, ...) is None:
                del dumped[key]
        return dumped

    @classmethod
    def from_sampled(cls, sampled: Mapping[str, object]) -> ControllerParams:
        """Build from a sampler parameter dict (physical / identity keys are ignored).

        Raises ``ValueError`` for an unknown key, a ``ctrl_mode`` other than ``position``
        (torque / impedance controllers are backlog B-10) or an out-of-range value.
        """
        mode = sampled.get("ctrl_mode", "position")
        if str(mode) != "position":
            raise ValueError(f"only ctrl_mode='position' is supported, got {mode!r}")
        own = {
            k: v for k, v in sampled.items() if k not in NON_CONTROLLER_KEYS and k != "ctrl_mode"
        }
        unknown = sorted(set(own) - set(cls.model_fields))
        if unknown:
            raise ValueError(f"unknown controller parameter(s): {unknown}")
        return cls.model_validate(own)


@dataclass(frozen=True)
class Outcome:
    """Ground-truth episode outcome derived from simulator state only.

    ``failure_mode`` is ``none`` iff ``task_success``. ``metrics`` carries the measured facts
    (heights, displacements, force / time accumulators, event onset times) for debugging and
    for the catalog's ``physics_stability_score`` inputs.
    """

    task_success: bool
    failure_mode: FailureMode
    metrics: Mapping[str, float] = field(default_factory=lambda: {})

    def __post_init__(self) -> None:
        if self.task_success != (self.failure_mode is FailureMode.none):
            raise ValueError("task_success must be True exactly when failure_mode is 'none'")


@runtime_checkable
class Controller(Protocol):
    """Stepping-loop-agnostic scripted controller."""

    @property
    def controller_id(self) -> str:
        """Stable identifier stored in ``Episode.controller_id``."""
        ...

    @property
    def duration_sec(self) -> float:
        """Recommended episode length in sim seconds (a param, 8-12 s by default DR)."""
        ...

    @property
    def phase(self) -> str:
        """Name of the current finite-state-machine phase (``done`` / ``failed`` at the end)."""
        ...

    @property
    def done(self) -> bool:
        """True once the program finished or aborted; the controller then holds still."""
        ...

    def reset(self, model: MjModel, data: MjData, rng: np.random.Generator) -> None:
        """Bind to a model / initial state and draw every random quantity from ``rng``."""
        ...

    def control(self, model: MjModel, data: MjData) -> None:
        """Write ``data.ctrl`` (and ``data.xfrc_applied``); call once before each physics step."""
        ...

    def outcome(self) -> Outcome:
        """Ground-truth outcome so far (final once the episode ended)."""
        ...

    def controller_params(self) -> dict[str, JsonValue]:
        """Resolved parameters for ``Episode.controller_params`` (JSON, finite numbers only)."""
        ...
