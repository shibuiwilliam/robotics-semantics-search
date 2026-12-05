"""Typed loader for the robot descriptor YAML files in ``configs/sim/robots/`` (task P1-00 data).

L2 (``sim``): imports ``schemas`` only. This module is the shared contract between the MJCF
builder (P1-05), the controllers (P1-07a/b) and Pass 1 (P1-08): everything they need to know
about an embodiment (joint / actuator / site names, torque limits, home pose, asset
directories) comes from here, never from string literals in the callers.

Paths inside a descriptor are repo-root relative; :meth:`RobotDescriptor.resolve` turns them
into absolute local paths. Names are the names in the *compiled* scene.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictStr, model_validator

__all__ = [
    "DESCRIPTOR_DIR",
    "OBJECT_SHAPES",
    "ObjectShape",
    "ObjectSpec",
    "RobotDescriptor",
    "SourceModel",
    "TorqueLimits",
    "list_robot_models",
    "load_robot_descriptor",
    "repo_root",
]

_NAME = r"^[A-Za-z_][A-Za-z0-9_]*$"

type ObjectShape = Literal["box", "cylinder", "sphere", "capsule", "ellipsoid"]
"""Target-object shapes (ADR-0021 D-3). The descriptor YAMLs list only the two template bodies
(``box``, ``cylinder``); the other shapes exist only as in-memory :class:`ObjectSpec` values built
for a scenario layout (``sim._mjcf.scenario_parts.scenario_descriptor``)."""

OBJECT_SHAPES: Final[tuple[str, ...]] = ("box", "cylinder", "sphere", "capsule", "ellipsoid")
"""The values of :data:`ObjectShape`, in library order."""


def repo_root() -> Path:
    """Nearest ancestor of this file holding ``pyproject.toml`` (the repository root)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above robot_descriptor.py")


DESCRIPTOR_DIR: Final[Path] = repo_root() / "configs" / "sim" / "robots"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceModel(_Frozen):
    dir: StrictStr
    files: tuple[StrictStr, ...]
    license: StrictStr
    derived_file: StrictStr | None = None


class TorqueLimits(_Frozen):
    source: Literal["actuator_forcerange"]
    arm_nm: tuple[FiniteFloat, ...]
    gripper_n: tuple[FiniteFloat, ...]


class ObjectSpec(_Frozen):
    body: StrictStr = Field(pattern=_NAME)
    joint: StrictStr = Field(pattern=_NAME)
    geom: StrictStr = Field(pattern=_NAME)
    shape: ObjectShape
    home_pos_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class RobotDescriptor(_Frozen):
    """One embodiment. ``robot_model`` is the value stored in ``Episode.robot_model``."""

    robot_model: StrictStr = Field(pattern=_NAME)
    description: StrictStr
    scene_file: StrictStr
    robot_file: StrictStr
    timestep_sec: FiniteFloat = Field(gt=0)
    menagerie_root: StrictStr
    menagerie_commit: StrictStr = Field(pattern=r"^[0-9a-f]{40}$")
    source_models: tuple[SourceModel, ...]
    asset_dirs: tuple[StrictStr, ...]
    arm_joints: tuple[StrictStr, ...]
    arm_actuators: tuple[StrictStr, ...]
    arm_ctrl_mode: Literal["position", "velocity", "torque"]
    gripper_joints: tuple[StrictStr, ...]
    gripper_actuators: tuple[StrictStr, ...]
    gripper_open_ctrl: FiniteFloat
    gripper_closed_ctrl: FiniteFloat
    gripper_force_scale: FiniteFloat = Field(default=1.0, gt=0)
    gripper_note: StrictStr
    torque_limits: TorqueLimits
    base_body: StrictStr
    robot_mount_body: StrictStr
    ee_body: StrictStr
    ee_site: StrictStr
    hand_body: StrictStr
    wrist_cam_mount: StrictStr
    wrist_cam_mount_body: StrictStr
    third_person_cam_mount: StrictStr
    flange_site: StrictStr
    lights: tuple[StrictStr, ...]
    floor_geom: StrictStr
    table_geom: StrictStr
    table_top_z_m: FiniteFloat
    objects: dict[ObjectShape, ObjectSpec]
    home_keyframe: StrictStr
    home_arm_qpos: tuple[FiniteFloat, ...]

    @model_validator(mode="after")
    def _consistent(self) -> RobotDescriptor:
        n = len(self.arm_joints)
        if not (
            len(self.arm_actuators)
            == n
            == len(self.home_arm_qpos)
            == len(self.torque_limits.arm_nm)
        ):
            raise ValueError(
                "arm_joints, arm_actuators, home_arm_qpos, torque_limits.arm_nm: equal length"
            )
        if any(x <= 0 for x in self.torque_limits.arm_nm):
            raise ValueError("torque limits must be positive")
        if len(self.torque_limits.gripper_n) != len(self.gripper_actuators):
            raise ValueError("torque_limits.gripper_n must match gripper_actuators")
        return self

    def resolve(self, relative: str) -> Path:
        """Absolute local path of a repo-root-relative path from this descriptor."""
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"descriptor paths must be repo-relative, got {relative!r}")
        return repo_root() / path


def load_robot_descriptor(robot_model: str, directory: Path | None = None) -> RobotDescriptor:
    """Load ``<directory or DESCRIPTOR_DIR>/<robot_model>.yaml`` and validate it."""
    base = DESCRIPTOR_DIR if directory is None else directory
    path = base / f"{robot_model}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"no robot descriptor for {robot_model!r}: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    desc = RobotDescriptor.model_validate(raw)
    if desc.robot_model != robot_model:
        raise ValueError(
            f"{path.name}: robot_model {desc.robot_model!r} != file name {robot_model!r}"
        )
    return desc


def list_robot_models(directory: Path | None = None) -> tuple[str, ...]:
    """Sorted robot models that have a descriptor."""
    base = DESCRIPTOR_DIR if directory is None else directory
    return tuple(sorted(p.stem for p in base.glob("*.yaml")))
