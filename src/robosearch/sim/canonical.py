"""Canonical 16-channel physics representation and contact summary (CLAUDE.md 4.1, 4.3).

L2 (``sim``): imports ``schemas``, ``storage.zarr_store`` (block-mean helper) and numpy/numba;
``mujoco`` is only obtained through :func:`robosearch.sim.import_mujoco` and only to look up ids at
construction, never in the per-step path.

:class:`CanonicalRecorder` is fed once per physics step by Pass 1 *after* ``mj_step``::

    rec = CanonicalRecorder(model, descriptor, n_steps)
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        rec.record(data)
    result = rec.finalize()      # canonical (T,16), contact_summary (T,8), canonical_50hz

Row ``i`` of every output belongs to the same ``mj_step`` as row ``i`` of ``qpos`` / ``time`` that
Pass 1 stores after that step.

Time alignment (documented, deliberate). ``mj_step`` evaluates forces, contacts and kinematics at
the state *before* integrating, so every quantity read from derived ``mjData`` arrays (``cvel``,
``site_xpos``, ``xipos``, ``contact``, ``efc_force``, ``efc_vel``, ``actuator_force``) describes the
start of the step, i.e. the state stored one row earlier. The recorder keeps that convention for
all of them (one timestep = 2 ms lag at 500 Hz, negligible against the 50 Hz canonical grid).
Joint velocities for the power channel are the stored post-step ``qvel``.

Frames: ``world`` unless stated. Channels (units per ``schemas.raw.CANONICAL_CHANNELS``):

* 0..5  linear / angular velocity of ``descriptor.ee_site`` (``world`` axes), taken from the
  com-based body velocity ``cvel`` of the site's body transported to the site position
  (identical to ``mj_objectVelocity(flg_local=0)``).
* 6..8  velocity of the centre of mass of the robot: mass-weighted body CoM velocities over the
  ``descriptor.base_body`` subtree (arm + hand; objects excluded), identical to ``subtree_linvel``
  of the base body but computed without ``mj_subtreeVel`` (which ``mj_step`` does not run
  unless a sensor needs it).
* 9..11 sums / maxima over *active* contacts (``exclude == 0``) of the constraint forces and
  velocities in the contact frame: ``efc_force`` row 0 is the normal force, rows 1..2 the friction
  force; ``efc_vel`` rows 1..2 the tangential relative velocity. This is exact for elliptic
  friction cones (``opt.cone == elliptic``, required, the project scenes set it) and equals
  ``mj_contactForce`` without a per-contact call. Frictionless contacts (``dim == 1``) add no
  tangential force or slip.
* 12..13 ``|actuator_force| / bound`` over the arm actuators (grippers excluded). ``bound`` is
  ``max(|forcerange|)`` when the actuator is force-limited, else
  ``descriptor.torque_limits.arm_nm / gear``.
* 14 ``sum |actuator_force * gear * qvel_dof|`` over the arm joints (W).
* 15 EE jerk norm: second central difference of the float64 ee linear velocity over the model
  timestep, computed in :meth:`CanonicalRecorder.finalize` (see :func:`ee_jerk_norm`); the first
  and last sample are padded with 0.

``contact_summary`` columns follow ``schemas.raw.CONTACT_SUMMARY_COLUMNS``. ``n_contacts`` counts
active contacts, ``max_penetration_m = max(0, max(-dist))``. Geoms are classified once at
construction by :func:`robosearch.sim._collision.classify_geoms` (the same classifier the outcome
monitor uses for ``failure_mode == collision``): arm links, hand, fingers, the target object,
other objects, table, floor.

``ee_contact_flag`` = 1.0 if any active contact pairs a gripper geom (hand or finger) with an
object geom. ``unexpected_collision_flag`` = 1.0 on the steps where an *unexpected* contact by the
shared policy of :mod:`robosearch.sim._collision` carries a normal force above the controller's
``collision_force_n`` (arm / hand vs object, table or floor; finger vs table, floor or the other
object; arm self-collision beyond parent/child links; a finger pressing the target from above),
provided the episode contains enough such steps to be a collision at all
(:func:`~robosearch.sim._collision.collision_flags`: ``collision_duration_sec`` worth of monitor
samples, or one step above ``collision_peak_force_n``). Fingers pinching the target, the gripper
resting lightly on a surface and isolated millisecond blips are *not* flagged. Every step that
contributes to a ``failure_mode == collision`` label has the flag raised, so the column is
episode-level and only final after :meth:`CanonicalRecorder.finalize`. Thresholds come from the
embodiment's controller config (``controller_config_for``), or ``DEFAULT_COLLISION_POLICY`` for a
robot without a registered controller, unless a ``collision`` policy is passed. Zero contacts give
all-zero rows (never NaN); a NaN state propagates into the affected channels but neither
``record`` nor ``finalize`` raises.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, Final, cast

import numba
import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS, CONTACT_SUMMARY_COLUMNS
from robosearch.sim import import_mujoco
from robosearch.sim._collision import (
    CLS_FINGER,
    CLS_HAND,
    CLS_OTHER_OBJECT,
    CLS_TARGET,
    DEFAULT_COLLISION_POLICY,
    CollisionPolicy,
    classify_geoms,
    collision_flags,
    unexpected_contact_force,
)
from robosearch.sim.controllers.registry import controller_config_for
from robosearch.sim.robot_descriptor import RobotDescriptor
from robosearch.storage.zarr_store import block_mean_downsample

__all__ = ["CanonicalRecorder", "CanonicalResult", "ee_jerk_norm"]

type F32 = NDArray[np.float32]
type F64 = NDArray[np.float64]

_CH: Final[dict[str, int]] = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
_N_SUMMARY: Final[int] = len(CONTACT_SUMMARY_COLUMNS)
_COLLISION_COLUMN: Final[int] = CONTACT_SUMMARY_COLUMNS.index("unexpected_collision_flag")

# MuJoCo enums used at construction (mujoco is untyped; named here once)
_TRN_JOINT: Final[int] = 0
_JNT_SLIDE: Final[int] = 2
_JNT_HINGE: Final[int] = 3
_CONE_ELLIPTIC: Final[int] = 1

_njit = cast("Callable[..., Callable[..., Any]]", numba.njit)  # pyright: ignore[reportUnknownMemberType]


@dataclass(frozen=True)
class CanonicalResult:
    """Output of :meth:`CanonicalRecorder.finalize`; every array owns its memory."""

    canonical: F32  # shape: (T, 16)
    contact_summary: F32  # shape: (T, 8)
    canonical_50hz: F32  # shape: (T // 10, 16)


def ee_jerk_norm(ee_lin_vel_mps: NDArray[np.floating[Any]], timestep_sec: float) -> F64:
    """EE jerk norm (m/s^3) from the EE linear velocity ``(T, 3)`` in the ``world`` frame.

    ``jerk[k] = |v[k+1] - 2 v[k] + v[k-1]| / dt^2`` (second central difference of velocity =
    d(acceleration)/dt, time-aligned with ``v[k]``). The first and last sample, and every sample
    of a series shorter than 3, are 0. Vectorized; non-finite input propagates locally.
    """
    if not timestep_sec > 0.0:
        raise ValueError(f"timestep_sec must be > 0, got {timestep_sec!r}")
    vel = np.asarray(ee_lin_vel_mps, dtype=np.float64)
    out = np.zeros(vel.shape[0], dtype=np.float64)
    if vel.shape[0] >= 3:
        second = vel[2:] - 2.0 * vel[1:-1] + vel[:-2]
        out[1:-1] = np.sqrt(np.einsum("ij,ij->i", second, second)) / (timestep_sec**2)
    return out


@_njit(cache=True, nogil=True)
def _record_kernel(
    row: int,
    canon: Any,
    summary: Any,
    coll_force: Any,
    ee_vel: Any,
    cvel: Any,
    site_xpos: Any,
    xipos: Any,
    subtree_com: Any,
    qvel: Any,
    actuator_force: Any,
    ncon: int,
    geom: Any,
    dist: Any,
    efc_addr: Any,
    dim: Any,
    exclude: Any,
    efc_force: Any,
    efc_vel: Any,
    ee_site: int,
    ee_body: int,
    ee_root: int,
    com_bodies: Any,
    com_weight: Any,
    com_root: Any,
    act_ids: Any,
    act_ratio_scale: Any,
    act_torque_scale: Any,
    act_dofs: Any,
    geom_class: Any,
    geom_body: Any,
    adjacent: Any,
    frame: Any,
    unexpected_pairs: Any,
    top_normal_z: float,
) -> None:
    # --- EE twist at the site, world axes: v = lin + w x (x_site - c_ref)
    wx = cvel[ee_body, 0]
    wy = cvel[ee_body, 1]
    wz = cvel[ee_body, 2]
    dx = site_xpos[ee_site, 0] - subtree_com[ee_root, 0]
    dy = site_xpos[ee_site, 1] - subtree_com[ee_root, 1]
    dz = site_xpos[ee_site, 2] - subtree_com[ee_root, 2]
    vx = cvel[ee_body, 3] + wy * dz - wz * dy
    vy = cvel[ee_body, 4] + wz * dx - wx * dz
    vz = cvel[ee_body, 5] + wx * dy - wy * dx
    ee_vel[row, 0] = vx
    ee_vel[row, 1] = vy
    ee_vel[row, 2] = vz
    canon[row, 0] = vx
    canon[row, 1] = vy
    canon[row, 2] = vz
    canon[row, 3] = wx
    canon[row, 4] = wy
    canon[row, 5] = wz

    # --- CoM velocity of the robot subtree
    cx = 0.0
    cy = 0.0
    cz = 0.0
    for k in range(com_bodies.shape[0]):
        b = com_bodies[k]
        r = com_root[k]
        ax = cvel[b, 0]
        ay = cvel[b, 1]
        az = cvel[b, 2]
        rx = xipos[b, 0] - subtree_com[r, 0]
        ry = xipos[b, 1] - subtree_com[r, 1]
        rz = xipos[b, 2] - subtree_com[r, 2]
        w = com_weight[k]
        cx += w * (cvel[b, 3] + ay * rz - az * ry)
        cy += w * (cvel[b, 4] + az * rx - ax * rz)
        cz += w * (cvel[b, 5] + ax * ry - ay * rx)
    canon[row, 6] = cx
    canon[row, 7] = cy
    canon[row, 8] = cz

    # --- actuation (arm only)
    max_ratio = 0.0
    sum_ratio = 0.0
    power = 0.0
    for k in range(act_ids.shape[0]):
        f = actuator_force[act_ids[k]]
        ratio = abs(f) * act_ratio_scale[k]
        if ratio > max_ratio or ratio != ratio:
            max_ratio = ratio
        sum_ratio += ratio
        power += abs(f * act_torque_scale[k] * qvel[act_dofs[k]])
    n_act = act_ids.shape[0]
    canon[row, 12] = max_ratio
    canon[row, 13] = sum_ratio / n_act if n_act > 0 else 0.0
    canon[row, 14] = power

    # --- contacts
    n_active = 0
    sum_n = 0.0
    max_n = 0.0
    sum_t = 0.0
    max_slip = 0.0
    max_pen = 0.0
    ee_flag = 0.0
    unexpected = 0.0  # largest unexpected-contact normal force of this step (N)
    nefc = efc_force.shape[0]
    for c in range(ncon):
        if exclude[c] != 0:
            continue
        n_active += 1
        pen = -dist[c]
        if pen > max_pen:
            max_pen = pen
        g1 = geom[c, 0]
        g2 = geom[c, 1]
        ca = geom_class[g1]
        cb = geom_class[g2]
        a = efc_addr[c]
        has_force = a >= 0 and a < nefc
        fn = efc_force[a] if has_force else 0.0
        gripper_a = ca in (CLS_HAND, CLS_FINGER)
        gripper_b = cb in (CLS_HAND, CLS_FINGER)
        object_a = ca in (CLS_TARGET, CLS_OTHER_OBJECT)
        object_b = cb in (CLS_TARGET, CLS_OTHER_OBJECT)
        if (gripper_a and object_b) or (object_a and gripper_b):
            ee_flag = 1.0
        coll = unexpected_contact_force(
            ca,
            cb,
            geom_body[g1],
            geom_body[g2],
            fn,
            frame[c, 2],
            unexpected_pairs,
            adjacent,
            top_normal_z,
        )
        if coll > unexpected:
            unexpected = coll
        if not has_force:
            continue
        sum_n += fn
        if fn > max_n:
            max_n = fn
        if dim[c] >= 3 and a + 2 < nefc:
            sum_t += np.sqrt(efc_force[a + 1] ** 2 + efc_force[a + 2] ** 2)
            slip = np.sqrt(efc_vel[a + 1] ** 2 + efc_vel[a + 2] ** 2)
            if slip > max_slip:
                max_slip = slip
    canon[row, 9] = sum_n
    canon[row, 10] = sum_t
    canon[row, 11] = max_slip
    summary[row, 0] = n_active
    summary[row, 1] = sum_n
    summary[row, 2] = max_n
    summary[row, 3] = sum_t
    summary[row, 4] = max_slip
    summary[row, 5] = max_pen
    summary[row, 6] = ee_flag
    coll_force[row] = unexpected  # column 7 is derived in finalize (collision_flags)


class CanonicalRecorder:
    """Per-step recorder of the canonical channels and the contact summary (see module docs).

    Args:
        model: compiled ``mujoco.MjModel`` of the scene (``opt.cone`` must be elliptic).
        descriptor: embodiment names (``ee_site``, ``base_body``, ``hand_body``, arm joints and
            actuators, table/floor geoms, objects).
        n_steps: capacity in physics steps (``> 0``). Fewer rows may be recorded (a diverged
            rollout aborts early); :meth:`finalize` returns the recorded prefix.
        target_object: key of ``descriptor.objects`` that is the manipulated object (fingers may
            pinch it); ``None`` treats every listed object as the target.
        collision: thresholds of the shared collision classifier; default = the embodiment's
            controller config (``outcome.collision_force_n`` / ``top_contact_normal_z``).
        other_object_bodies: further bodies whose subtree geoms are ``OTHER_OBJECT`` (the
            environment parts of a scenario scene, ``ScenarioLayout.part_bodies``; ADR-0021
            D-2); passed to ``classify_geoms``. The default ``()`` is the legacy classification.

    Raises:
        ValueError: ``n_steps < 1``, a non-elliptic cone, a name missing from the model, or an arm
            actuator that does not drive the arm joint at the same index; ``gripper_joints`` /
            ``table_geom`` / ``floor_geom`` missing from the model.
        KeyError: ``target_object`` not in ``descriptor.objects``.
    """

    def __init__(
        self,
        model: Any,
        descriptor: RobotDescriptor,
        n_steps: int,
        *,
        target_object: str | None = None,
        collision: CollisionPolicy | None = None,
        other_object_bodies: Collection[str] = (),
    ) -> None:
        if isinstance(n_steps, bool) or n_steps < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"n_steps must be >= 1, got {n_steps!r}")
        mj: Any = import_mujoco()
        if int(model.opt.cone) != _CONE_ELLIPTIC:
            raise ValueError(
                "CanonicalRecorder requires opt.cone == elliptic (contact-frame efc rows); "
                'set cone="elliptic" in the scene <option>'
            )

        def ident(kind: Any, name: str) -> int:
            found = int(mj.mj_name2id(model, kind, name))
            if found < 0:
                raise ValueError(f"{name!r} not found in the model ({kind})")
            return found

        obj = mj.mjtObj
        base = ident(obj.mjOBJ_BODY, descriptor.base_body)
        self._ee_site = ident(obj.mjOBJ_SITE, descriptor.ee_site)
        self._ee_body = int(model.site_bodyid[self._ee_site])
        self._ee_root = int(model.body_rootid[self._ee_body])
        for geom_name in (descriptor.floor_geom, descriptor.table_geom):
            ident(obj.mjOBJ_GEOM, geom_name)
        for spec in descriptor.objects.values():
            ident(obj.mjOBJ_BODY, spec.body)

        nbody = int(model.nbody)
        parent = np.asarray(model.body_parentid, dtype=np.int64)

        def in_subtree(body: int, root: int) -> bool:
            while True:
                if body == root:
                    return True
                if body == 0:
                    return False
                body = int(parent[body])

        classes = (
            classify_geoms(
                model, descriptor, target_object, other_object_bodies=other_object_bodies
            )
            if other_object_bodies
            else classify_geoms(model, descriptor, target_object)
        )
        self._geom_class = classes.geom_class
        self._geom_body = classes.geom_body
        self._adjacent = classes.adjacent
        self._unexpected_pairs = classes.unexpected
        if collision is None:
            cfg = controller_config_for(descriptor.robot_model)
            collision = (
                DEFAULT_COLLISION_POLICY
                if cfg is None
                else CollisionPolicy.from_thresholds(cfg.outcome)
            )
        self._collision = collision
        in_base = np.array([in_subtree(b, base) for b in range(nbody)], dtype=bool)

        # CoM of the robot subtree (arm + hand), mass-weighted
        com_bodies = np.flatnonzero(in_base).astype(np.int64)
        mass = np.asarray(model.body_mass, dtype=np.float64)[com_bodies]
        total = float(mass.sum())
        self._com_bodies = com_bodies
        self._com_weight = mass / total if total > 0.0 else np.zeros_like(mass)
        self._com_root = np.asarray(model.body_rootid, dtype=np.int64)[com_bodies]

        # arm actuation: actuator i must drive joint i of the descriptor
        arm_joint_ids = [ident(obj.mjOBJ_JOINT, name) for name in descriptor.arm_joints]
        act_ids = [ident(obj.mjOBJ_ACTUATOR, name) for name in descriptor.arm_actuators]
        ratio_scale = np.zeros(len(act_ids), dtype=np.float64)
        torque_scale = np.zeros(len(act_ids), dtype=np.float64)
        dofs = np.zeros(len(act_ids), dtype=np.int64)
        for i, (act, jnt) in enumerate(zip(act_ids, arm_joint_ids, strict=True)):
            if (
                int(model.actuator_trntype[act]) != _TRN_JOINT
                or int(model.actuator_trnid[act][0]) != jnt
            ):
                raise ValueError(
                    f"arm actuator {descriptor.arm_actuators[i]!r} does not drive arm joint "
                    f"{descriptor.arm_joints[i]!r} (actuator/joint order mismatch)"
                )
            if int(model.jnt_type[jnt]) not in (_JNT_HINGE, _JNT_SLIDE):
                raise ValueError(f"arm joint {descriptor.arm_joints[i]!r} must be hinge or slide")
            gear = float(model.actuator_gear[act][0])
            bound = float(np.max(np.abs(np.asarray(model.actuator_forcerange[act]))))
            if int(model.actuator_forcelimited[act]) and bound > 0.0:
                ratio_scale[i] = 1.0 / bound
            else:
                ratio_scale[i] = abs(gear) / descriptor.torque_limits.arm_nm[i]
            torque_scale[i] = gear
            dofs[i] = int(model.jnt_dofadr[jnt])
        self._act_ids = np.asarray(act_ids, dtype=np.int64)
        self._act_ratio_scale = ratio_scale
        self._act_torque_scale = torque_scale
        self._act_dofs = dofs

        self._timestep_sec = float(model.opt.timestep)
        self._capacity = n_steps
        self._n = 0
        self._canon: F32 = np.zeros((n_steps, C_CANON), dtype=np.float32)
        self._summary: F32 = np.zeros((n_steps, _N_SUMMARY), dtype=np.float32)
        self._coll_force: F64 = np.zeros(n_steps, dtype=np.float64)
        self._ee_vel: F64 = np.zeros((n_steps, 3), dtype=np.float64)

    @property
    def n_recorded(self) -> int:
        """Number of rows recorded so far."""
        return self._n

    def record(self, data: Any) -> None:
        """Record one physics step; call right after ``mj_step``. Copies everything it keeps.

        Raises:
            IndexError: more than ``n_steps`` calls.
        """
        i = self._n
        if i >= self._capacity:
            raise IndexError(f"recorder is full: n_steps={self._capacity} rows already recorded")
        contact = data.contact
        _record_kernel(
            i,
            self._canon,
            self._summary,
            self._coll_force,
            self._ee_vel,
            data.cvel,
            data.site_xpos,
            data.xipos,
            data.subtree_com,
            data.qvel,
            data.actuator_force,
            int(data.ncon),
            contact.geom,
            contact.dist,
            contact.efc_address,
            contact.dim,
            contact.exclude,
            data.efc_force,
            data.efc_vel,
            self._ee_site,
            self._ee_body,
            self._ee_root,
            self._com_bodies,
            self._com_weight,
            self._com_root,
            self._act_ids,
            self._act_ratio_scale,
            self._act_torque_scale,
            self._act_dofs,
            self._geom_class,
            self._geom_body,
            self._adjacent,
            contact.frame,
            self._unexpected_pairs,
            self._collision.top_normal_z,
        )
        self._n = i + 1

    def finalize(self) -> CanonicalResult:
        """Recorded prefix as owned arrays; fills the jerk channel and the 50 Hz block mean."""
        n = self._n
        canonical: F32 = self._canon[:n].copy()
        summary: F32 = self._summary[:n].copy()
        summary[:, _COLLISION_COLUMN] = collision_flags(
            self._coll_force[:n], self._collision, self._timestep_sec
        )
        canonical[:, _CH["ee_jerk_norm_mps3"]] = ee_jerk_norm(
            self._ee_vel[:n], self._timestep_sec
        ).astype(np.float32)
        return CanonicalResult(
            canonical=canonical,
            contact_summary=summary,
            canonical_50hz=block_mean_downsample(canonical),
        )
