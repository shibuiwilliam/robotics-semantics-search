"""Test / tuning support: apply sampled physical parameters to a compiled scene at runtime.

The MJCF builder (P1-05) injects these parameters at build time; until Pass 1 (P1-08) runs the
controllers on builder-produced models, the controller tests and ``scripts/sim_rates.py`` load
the descriptor's scene XML and apply the same quantities directly to the compiled model:

* object mass (inertia scaled with it), friction on table / object / finger-pad geoms,
* world gravity, arm servo gain / damping scales (actuator ``gainprm`` / ``biasprm``),
* the gripper force scale ``RobotDescriptor.gripper_force_scale`` (``gainprm[0]``,
  ``biasprm[1:3]``, ``forcerange`` of the gripper actuators; the rule of the MJCF builder).

:class:`Scene` snapshots the nominal values once, so :meth:`Scene.apply` can be called for
every episode on the same compiled model. Deliberately NOT a shared ``src`` module.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from robosearch.sim import import_mujoco
from robosearch.sim.controllers.base import MjData, MjModel
from robosearch.sim.robot_descriptor import RobotDescriptor, load_robot_descriptor

mj = import_mujoco()

__all__ = ["PhysicsParams", "Scene", "physics_from_sampled"]

type Arr = NDArray[np.float64]


class PhysicsParams:
    """Physical episode parameters (defaults = the scene's nominal values)."""

    def __init__(
        self,
        object_mass_kg: float = 0.15,
        surface_friction: float = 1.0,
        gravity_mps2: float = 9.81,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
        gripper_scale: float | None = None,
    ) -> None:
        """``gripper_scale=None`` (default) uses the descriptor's ``gripper_force_scale``.

        An explicit value overrides it (tuning / tests). The rule is the MJCF builder's:
        ``gainprm[0]``, ``biasprm[1:3]`` and ``forcerange`` of the gripper actuators times k.
        """
        self.gripper_scale = gripper_scale
        self.object_mass_kg = object_mass_kg
        self.surface_friction = surface_friction
        self.gravity_mps2 = gravity_mps2
        self.kp_scale = kp_scale
        self.kd_scale = kd_scale


def physics_from_sampled(sampled: Mapping[str, object]) -> PhysicsParams:
    """Pick the physical keys out of a sampler dict (missing keys keep nominal values)."""

    def num(key: str, default: float) -> float:
        value = sampled.get(key, default)
        assert isinstance(value, int | float)
        return float(value)

    return PhysicsParams(
        object_mass_kg=num("object_mass_kg", 0.15),
        surface_friction=num("surface_friction", 1.0),
        gravity_mps2=num("gravity_mps2", 9.81),
        kp_scale=num("controller_kp_scale", 1.0),
        kd_scale=num("controller_kd_scale", 1.0),
    )


def _is_descendant(model: MjModel, body: int, ancestor: int) -> bool:
    node = body
    while node != 0:
        if node == ancestor:
            return True
        node = int(model.body_parentid[node])
    return False


class Scene:
    """A compiled scene plus its nominal parameter snapshot."""

    def __init__(self, robot_model: str) -> None:
        self.desc: RobotDescriptor = load_robot_descriptor(robot_model)
        self.model: MjModel = mj.MjModel.from_xml_path(str(self.desc.resolve(self.desc.scene_file)))
        self.data: MjData = mj.MjData(self.model)
        m = self.model
        self._mass: Arr = np.array(m.body_mass, copy=True)
        self._inertia: Arr = np.array(m.body_inertia, copy=True)
        self._friction: Arr = np.array(m.geom_friction, copy=True)
        self._gain: Arr = np.array(m.actuator_gainprm, copy=True)
        self._bias: Arr = np.array(m.actuator_biasprm, copy=True)
        self._frc: Arr = np.array(m.actuator_forcerange, copy=True)
        hand = int(m.body(self.desc.hand_body).id)
        self._pad_geoms = [
            g
            for g in range(int(m.ngeom))
            if _is_descendant(m, int(m.geom_bodyid[g]), hand)
            and (m.geom_contype[g] or m.geom_conaffinity[g])
        ]

    def apply(self, target_object: str, phys: PhysicsParams) -> None:
        """Reset to nominal, then apply ``phys`` (idempotent; call once per episode)."""
        m, desc = self.model, self.desc
        m.body_mass[:] = self._mass
        m.body_inertia[:] = self._inertia
        m.geom_friction[:] = self._friction
        m.actuator_gainprm[:] = self._gain
        m.actuator_biasprm[:] = self._bias
        m.actuator_forcerange[:] = self._frc

        spec = desc.objects[target_object]  # type: ignore[index]
        body = int(m.body(spec.body).id)
        scale = phys.object_mass_kg / float(self._mass[body])
        m.body_mass[body] = phys.object_mass_kg
        m.body_inertia[body] = self._inertia[body] * scale
        geoms = [int(m.geom(spec.geom).id), int(m.geom(desc.table_geom).id), *self._pad_geoms]
        for g in geoms:
            m.geom_friction[g, 0] = phys.surface_friction
        m.opt.gravity[:] = (0.0, 0.0, -phys.gravity_mps2)
        for name in desc.arm_actuators:
            a = int(m.actuator(name).id)
            m.actuator_gainprm[a, 0] *= phys.kp_scale
            m.actuator_biasprm[a, 1] *= phys.kp_scale
            m.actuator_biasprm[a, 2] *= phys.kd_scale
        k = desc.gripper_force_scale if phys.gripper_scale is None else phys.gripper_scale
        for name in desc.gripper_actuators:
            a = int(m.actuator(name).id)
            m.actuator_gainprm[a, 0] *= k
            m.actuator_biasprm[a, 1:3] *= k
            m.actuator_forcerange[a] *= k
        # mass / inertia feed derived constants (body_invweight0, subtree mass): refresh them,
        # otherwise the contact solver regularisation is stale and heavy objects explode.
        mj.mj_setConst(m, self.data)
