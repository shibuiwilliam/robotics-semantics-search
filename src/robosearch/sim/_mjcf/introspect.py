"""Nominal facts of a flattened base scene that are needed to edit the XML (compiled once).

The values come from compiling the scene BEFORE any parameter is applied; they feed the damping
baseline, the velocity-servo gains and the keyframe surgery, nothing else. Results are memoized
per process by ``(robot_model, sha256(base xml), checkout path)``; the memo only saves compile
time, it never changes the produced text.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from robosearch.sim import import_mujoco
from robosearch.sim.robot_descriptor import RobotDescriptor

from .loading import compile_xml

__all__ = ["BaseInfo", "introspect_base"]


@dataclass(frozen=True)
class BaseInfo:
    """Compiled-model facts of the base (parameter-free) scene."""

    nq: int
    nu: int
    object_qpos_adr: dict[str, int]  # shape -> first qpos index of its free joint (7 entries)
    arm_joint_damping: tuple[float, ...]  # nominal dof damping per arm joint [N m s / rad]
    arm_actuator_ids: tuple[int, ...]
    arm_actuator_kv: tuple[float, ...]  # -biasprm[2] of the Menagerie position servo


_MEMO: dict[tuple[str, str, str], BaseInfo] = {}


def introspect_base(desc: RobotDescriptor, base_xml: str, menagerie_root: Path) -> BaseInfo:
    memo_key = (
        desc.robot_model,
        hashlib.sha256(base_xml.encode("utf-8")).hexdigest(),
        str(menagerie_root),
    )
    cached = _MEMO.get(memo_key)
    if cached is not None:
        return cached
    mj = import_mujoco()
    model = compile_xml(base_xml, menagerie_root)

    def ident(kind: str, name: str) -> int:
        found = int(mj.mj_name2id(model, getattr(mj.mjtObj, f"mjOBJ_{kind}"), name))
        if found < 0:
            raise ValueError(f"{desc.robot_model}: {kind.lower()} {name!r} missing in base scene")
        return found

    act_ids = tuple(ident("ACTUATOR", a) for a in desc.arm_actuators)
    info = BaseInfo(
        nq=int(model.nq),
        nu=int(model.nu),
        object_qpos_adr={
            shape: int(model.jnt_qposadr[ident("JOINT", spec.joint)])
            for shape, spec in desc.objects.items()
        },
        arm_joint_damping=tuple(
            float(model.dof_damping[int(model.jnt_dofadr[ident("JOINT", j)])])
            for j in desc.arm_joints
        ),
        arm_actuator_ids=act_ids,
        arm_actuator_kv=tuple(-float(model.actuator_biasprm[i][2]) for i in act_ids),
    )
    _MEMO[memo_key] = info
    return info
