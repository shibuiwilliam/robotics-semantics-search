"""Ground-truth success detection and failure-mode classification (CLAUDE.md 4.1 outcomes).

Everything here is derived from *simulator state* (object pose / velocity, contacts, contact
forces), never from controller intent. The only controller input is the optional phase-budget
``timeout`` flag, which the spec defines as "a phase did not complete in its budget".

The monitor is shared by every Pass 1 backend (ADR-0018), so it reads only host-view fields
(:data:`robosearch.sim.base.CONSUMED_VIEW_FIELDS`) and calls no MuJoCo function on ``data``: the
normal force of contact ``i`` is the constraint row ``efc_force[contact.efc_address[i]]`` (0 for a
contact without rows). With elliptic cones and no contact adhesion this is exactly
``mj_contactForce``'s normal component; both conditions are checked at construction.

Definitions (thresholds in ``configs/sim/controllers/<robot>.yaml``, section ``outcome``)::

    touching   >= 1 finger-object contact with normal force > contact_force_min_n
    grasp      touching for >= grasp_confirm_sec; stores the object pose in the tool-site frame
    slip       while the grasp is held, the object's tool-frame pose moved > slip_displacement_m
               (the pads slide along it / it creeps out of the pads; also covers lifting a
               too-heavy or too-slippery object that never leaves the table)
    drop       a lifted object (> lifted_height_m above rest while touching) is airborne
               (> drop_min_height_m above rest, no finger contact) and falls faster than
               drop_fall_speed_mps  => it left the grasp in free fall
    collision  unexpected contact (the shared classifier of :mod:`robosearch.sim._collision`,
               which also drives ``contact_summary`` column 7): arm / hand geom vs object, table
               or floor; finger vs table, floor or the other object; arm self-collision beyond
               parent/child links; or a finger pressing the target from above
               (|normal_z| > top_contact_normal_z), with normal force > collision_force_n for a
               cumulative collision_duration_sec, or a single sample > collision_peak_force_n
    timeout    a phase exceeded its budget (reported by the controller) or the episode ended
               with the goal unmet and no other failure event
    divergence reserved for Pass 1 (NaN or penetration > divergence_penetration_m):
               see :func:`diverged`

Classification: success => ``none``. Otherwise the failure whose onset is earliest among
{collision, grasp loss (slip / drop), timeout}; within grasp loss, ``drop`` wins over ``slip``
when a free fall was observed (the object ended up airborne, not merely displaced).

Frames: ``world`` for object / contact quantities; the grasp reference is in the ``ee`` (tool
site) frame. Units SI.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.episode import FailureMode
from robosearch.sim._collision import (
    CLS_FINGER,
    CLS_TARGET,
    CollisionPolicy,
    classify_geoms,
    unexpected_contact_force,
)
from robosearch.sim.controllers.base import MjData, MjModel, Outcome
from robosearch.sim.controllers.config import OutcomeThresholds
from robosearch.sim.robot_descriptor import RobotDescriptor

__all__ = [
    "HoldGoal",
    "OutcomeMonitor",
    "PlaceGoal",
    "diverged",
]

type Vec = NDArray[np.float64]

_FINITE_FIELDS = ("qpos", "qvel", "qacc", "act", "ctrl", "actuator_force", "cvel")
_CONE_ELLIPTIC = 1  # mjCONE_ELLIPTIC


@dataclass(frozen=True)
class PlaceGoal:
    """pick_and_place: the object rests on the table within a tolerance of ``target_xy_m``."""

    target_xy_m: tuple[float, float]


@dataclass(frozen=True)
class HoldGoal:
    """lift_and_hold: the object is still lifted and grasped when the episode ends."""


type Goal = PlaceGoal | HoldGoal


def diverged(data: MjData, max_penetration_m: float) -> bool:
    """Non-finite state / command / force, or penetration deeper than ``max_penetration_m``.

    Finite-checks ``qpos``, ``qvel``, ``qacc``, ``act``, ``ctrl``, ``actuator_force`` and the body
    velocities ``cvel`` (the input of the canonical channels), all vectorized; NaN and inf both
    count. A non-finite ``ctrl`` therefore ends the rollout as ``divergence`` (Pass 1 rule).
    """
    for name in _FINITE_FIELDS:
        if not np.isfinite(np.asarray(getattr(data, name))).all():
            return True
    n = int(data.ncon)
    return bool(n > 0 and float(np.min(np.asarray(data.contact.dist)[:n])) < -max_penetration_m)


class OutcomeMonitor:
    """Observes ``data`` once per control step and classifies the episode from physical facts."""

    def __init__(
        self,
        model: MjModel,
        desc: RobotDescriptor,
        target_object: str,
        goal: Goal,
        thr: OutcomeThresholds,
    ) -> None:
        if int(model.opt.cone) != _CONE_ELLIPTIC:
            raise ValueError(
                "OutcomeMonitor requires opt.cone == elliptic (the normal force is read from the "
                "contact's first constraint row)"
            )
        if np.any(np.asarray(model.geom_adhesion)) or np.any(np.asarray(model.pair_adhesion)):
            raise ValueError(
                "OutcomeMonitor does not support contact adhesion: the contact normal force "
                "would not be the constraint row alone"
            )
        self._thr = thr
        self._goal = goal
        spec = desc.objects[target_object]  # type: ignore[index]  # Literal key, validated upstream
        self._obj_body = int(model.body(spec.body).id)
        joint_id = int(model.joint(spec.joint).id)
        self._obj_dof = int(model.jnt_dofadr[joint_id])
        self._ee_site = int(model.site(desc.ee_site).id)
        self._cls = classify_geoms(model, desc, target_object)
        self._policy = CollisionPolicy.from_thresholds(thr)
        self._period = thr.monitor_period_sec
        self.reset_state()

    def reset_state(self) -> None:
        """Forget all observations (call before each episode)."""
        self._next_t = 0.0
        self._rest_z = float("nan")
        self._ref_rel: Vec = np.zeros(3)
        self._state = "idle"  # idle -> held -> released
        self._touch_sec = 0.0
        self._no_touch_sec = 0.0
        self._ever_lifted = False
        self.collision_onset: float | None = None
        self.slip_onset: float | None = None
        self.drop_onset: float | None = None
        self.timeout_onset: float | None = None
        self._coll_sec = 0.0
        self._coll_peak = 0.0
        self._max_disp = 0.0
        self._max_height = 0.0
        self._grasp_t: float | None = None
        self._last_t = 0.0

    def reset(self, data: MjData) -> None:
        """Bind to the initial state: the object's resting height defines ``rest``."""
        self.reset_state()
        self._rest_z = float(data.xpos[self._obj_body][2])

    # ------------------------------------------------------------------ per-step observation
    def note_timeout(self, t_sec: float) -> None:
        """The controller reports that a phase exceeded its budget at ``t_sec``."""
        if self.timeout_onset is None:
            self.timeout_onset = float(t_sec)

    def observe(self, model: MjModel, data: MjData) -> None:
        """Update the event state from ``data`` (sub-sampled to ``monitor_period_sec``).

        ``model`` is accepted for the controller interface; only ``data`` is read here.
        """
        t = float(data.time)
        self._last_t = t
        if t + 1e-9 < self._next_t:
            return
        self._next_t = t + self._period
        thr = self._thr
        dt = self._period

        obj = np.asarray(data.xpos[self._obj_body], dtype=np.float64)
        vel = np.asarray(data.qvel[self._obj_dof : self._obj_dof + 3], dtype=np.float64)
        height = float(obj[2]) - self._rest_z
        self._max_height = max(self._max_height, height)

        touching, coll_force = self._scan_contacts(data)

        # --- collision accumulators
        if coll_force > thr.collision_force_n:
            self._coll_sec += dt
            self._coll_peak = max(self._coll_peak, coll_force)
            if self.collision_onset is None and (
                self._coll_sec >= thr.collision_duration_sec
                or self._coll_peak > thr.collision_peak_force_n
            ):
                self.collision_onset = t

        # --- grasp state machine
        if self._state == "idle":
            self._touch_sec = self._touch_sec + dt if touching else 0.0
            if self._touch_sec >= thr.grasp_confirm_sec:
                self._state = "held"
                self._grasp_t = t
                self._ref_rel = self._tool_frame_offset(data, obj)
                self._no_touch_sec = 0.0
        if self._state == "held":
            disp = float(np.linalg.norm(self._tool_frame_offset(data, obj) - self._ref_rel))
            self._max_disp = max(self._max_disp, disp)
            if disp > thr.slip_displacement_m and self.slip_onset is None:
                self.slip_onset = t
            if touching and height > thr.lifted_height_m:
                self._ever_lifted = True
            if (
                self._ever_lifted
                and not touching
                and height > thr.drop_min_height_m
                and float(vel[2]) < -thr.drop_fall_speed_mps
                and self.drop_onset is None
            ):
                self.drop_onset = t
            self._no_touch_sec = 0.0 if touching else self._no_touch_sec + dt
            if self._no_touch_sec >= thr.contact_loss_sec:
                self._state = "released"

    def _tool_frame_offset(self, data: MjData, obj: Vec) -> Vec:
        ee_pos = np.asarray(data.site_xpos[self._ee_site], dtype=np.float64)
        rot = np.asarray(data.site_xmat[self._ee_site], dtype=np.float64).reshape(3, 3)
        return rot.T @ (obj - ee_pos)

    def _scan_contacts(self, data: MjData) -> tuple[bool, float]:
        """(touching, max unexpected normal force) from the active contacts."""
        n = int(data.ncon)
        if n == 0:
            return False, 0.0
        con = data.contact
        g1 = np.asarray(con.geom1[:n], dtype=np.intp)
        g2 = np.asarray(con.geom2[:n], dtype=np.intp)
        c1 = self._cls.geom_class[g1]
        c2 = self._cls.geom_class[g2]
        ft = ((c1 == CLS_FINGER) & (c2 == CLS_TARGET)) | ((c1 == CLS_TARGET) & (c2 == CLS_FINGER))
        coll_force = 0.0
        touching = False
        thr = self._thr
        address = np.asarray(con.efc_address[:n], dtype=np.intp)
        efc_force = data.efc_force
        for i in np.flatnonzero(self._cls.unexpected[c1, c2] | ft):
            row = int(address[i])
            f = float(efc_force[row]) if row >= 0 else 0.0
            coll_force = max(
                coll_force,
                float(
                    unexpected_contact_force(
                        int(c1[i]),
                        int(c2[i]),
                        int(self._cls.geom_body[g1[i]]),
                        int(self._cls.geom_body[g2[i]]),
                        f,
                        float(con.frame[i][2]),
                        self._cls.unexpected,
                        self._cls.adjacent,
                        self._policy.top_normal_z,
                    )
                ),
            )
            if ft[i]:
                touching = touching or f > thr.contact_force_min_n
        return touching, coll_force

    # ------------------------------------------------------------------ verdict
    def _goal_met(self, data: MjData) -> bool:
        thr = self._thr
        obj = np.asarray(data.xpos[self._obj_body], dtype=np.float64)
        vel = np.asarray(data.qvel[self._obj_dof : self._obj_dof + 3], dtype=np.float64)
        height = float(obj[2]) - self._rest_z
        if isinstance(self._goal, HoldGoal):
            return self._state == "held" and self._ever_lifted and height > thr.hold_min_height_m
        gx, gy = self._goal.target_xy_m
        xy_err = float(np.hypot(obj[0] - gx, obj[1] - gy))
        return (
            self._ever_lifted
            and xy_err <= thr.place_tol_m
            and abs(height) <= thr.rest_height_tol_m
            and float(np.linalg.norm(vel)) <= thr.rest_speed_mps
            and self._state == "released"
        )

    def result(self, data: MjData) -> Outcome:
        """Classify the episode from the facts observed so far (final at the episode end)."""
        t_end = float(data.time)
        metrics: dict[str, float] = {
            "max_object_height_m": self._max_height,
            "max_grasp_displacement_m": self._max_disp,
            "collision_sec": self._coll_sec,
            "collision_peak_force_n": self._coll_peak,
            "grasp_established": float(self._grasp_t is not None),
        }
        for key, val in (
            ("collision_onset_sec", self.collision_onset),
            ("slip_onset_sec", self.slip_onset),
            ("drop_onset_sec", self.drop_onset),
            ("timeout_onset_sec", self.timeout_onset),
        ):
            if val is not None:
                metrics[key] = val

        no_events = (
            self.collision_onset is None
            and self.slip_onset is None
            and self.drop_onset is None
            and self.timeout_onset is None
        )
        if no_events and self._goal_met(data):
            return Outcome(True, FailureMode.none, metrics)
        return Outcome(False, self._classify(t_end), metrics)

    def _classify(self, t_end: float) -> FailureMode:
        loss = [x for x in (self.slip_onset, self.drop_onset) if x is not None]
        cands: list[tuple[float, int, FailureMode]] = []
        if self.collision_onset is not None:
            cands.append((self.collision_onset, 0, FailureMode.collision))
        if loss:
            mode = FailureMode.drop if self.drop_onset is not None else FailureMode.slip
            cands.append((min(loss), 1, mode))
        timeout_t = self.timeout_onset if self.timeout_onset is not None else t_end
        cands.append((timeout_t, 2, FailureMode.timeout))
        return min(cands, key=lambda c: (c[0], c[1]))[2]

    @property
    def events(self) -> Mapping[str, float | None]:
        """Event onset times in sim seconds (``None`` = did not occur)."""
        return {
            "collision": self.collision_onset,
            "slip": self.slip_onset,
            "drop": self.drop_onset,
            "timeout": self.timeout_onset,
        }
