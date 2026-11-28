"""Damped-least-squares differential IK on a tool site (resolved-rate, closed loop).

World frame throughout. Each call turns a desired site pose / velocity into a new joint-target
vector ``q_cmd``: the actuators are position servos (``ctrl`` = target joint angle), so the
caller writes ``q_cmd`` straight to ``data.ctrl``.

Per step::

    twist = [v_ff + Kp (x_des - x),  Kr * rot_err(R_des, R)]          # 6-vector, measured pose
    dq    = J^T (J J^T + lambda^2 I)^-1 twist                          # DLS, 6 x n Jacobian
    dq   += (I - J^+ J) Kn (q_home - q)                                # nullspace (exact J^+)
    q_cmd = clip(q_cmd + dq dt, joint limits, |q_cmd - q| <= max_lead) # limits + anti-windup

The error is taken on the *measured* pose, so the servo's steady-state (gravity) sag is
integrated away. Deterministic: no clock, no randomness; the only loops are over the tiny fixed
joint set inside NumPy calls.

``mj_jacSite`` reads the kinematics left by the previous ``mj_step`` (one 2 ms step old), which
is the standard resolved-rate convention; :meth:`DifferentialIK.reset` runs ``mj_forward``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from robosearch.sim import import_mujoco
from robosearch.sim.controllers.base import MjData, MjModel
from robosearch.sim.controllers.config import IkConfig

mj = import_mujoco()

__all__ = ["DifferentialIK", "rotation_error"]

type Vec = NDArray[np.float64]


def rotation_error(r_cur: Vec, r_des: Vec) -> Vec:
    """Small-angle world-frame rotation vector taking ``r_cur`` towards ``r_des``.

    ``0.5 * sum_i (r_cur[:, i] x r_des[:, i])`` (columns are the frame axes); exact to first
    order, and well behaved up to ~90 degrees.
    """
    # shape: r_cur (3, 3), r_des (3, 3) -> (3,)
    return 0.5 * np.cross(r_cur.T, r_des.T).sum(axis=0)


class DifferentialIK:
    """Joint-limit aware DLS IK with a nullspace posture term for one serial arm."""

    def __init__(
        self,
        model: MjModel,
        site_id: int,
        joint_ids: NDArray[np.intp],
        cfg: IkConfig,
        q_posture: Vec,
    ) -> None:
        self._site_id = int(site_id)
        self._qadr: NDArray[np.intp] = np.asarray(model.jnt_qposadr, dtype=np.intp)[joint_ids]
        self._dofadr: NDArray[np.intp] = np.asarray(model.jnt_dofadr, dtype=np.intp)[joint_ids]
        rng_lim = np.asarray(model.jnt_range, dtype=np.float64)[joint_ids]
        self._lo: Vec = rng_lim[:, 0] + cfg.joint_limit_margin_rad
        self._hi: Vec = rng_lim[:, 1] - cfg.joint_limit_margin_rad
        self._cfg = cfg
        self._q_posture: Vec = np.asarray(q_posture, dtype=np.float64).copy()
        self._n = int(joint_ids.size)
        self._jacp: Vec = np.zeros((3, int(model.nv)))
        self._jacr: Vec = np.zeros((3, int(model.nv)))
        self._eye6: Vec = np.eye(6)

    @property
    def n_joints(self) -> int:
        return self._n

    def joint_positions(self, data: MjData) -> Vec:
        """Measured arm joint angles (copy), rad."""
        return np.asarray(data.qpos, dtype=np.float64)[self._qadr].copy()

    def joint_speed_max(self, data: MjData) -> float:
        """Largest absolute measured arm joint velocity, rad/s."""
        return float(np.abs(np.asarray(data.qvel, dtype=np.float64)[self._dofadr]).max())

    def reset(self, model: MjModel, data: MjData) -> None:
        """Refresh kinematics so the first control step sees a consistent pose."""
        mj.mj_forward(model, data)

    def site_pose(self, data: MjData) -> tuple[Vec, Vec]:
        """Tool-site position ``(3,)`` and rotation ``(3, 3)`` in the world frame (copies)."""
        pos = np.asarray(data.site_xpos[self._site_id], dtype=np.float64).copy()
        rot = np.asarray(data.site_xmat[self._site_id], dtype=np.float64).reshape(3, 3).copy()
        return pos, rot

    def step(
        self,
        model: MjModel,
        data: MjData,
        q_cmd: Vec,
        x_des: Vec,
        r_des: Vec,
        v_ff: Vec,
        dt: float,
        pos_gain_per_sec: float,
    ) -> tuple[Vec, Vec]:
        """Advance the joint-target vector one control step.

        Returns ``(q_cmd_new, dq)``: the new ``(n,)`` target vector and the joint velocity
        (rad/s) that produced it (the caller may add a servo-lag lead ``dq * kd / kp``).
        """
        cfg = self._cfg
        x, r = self.site_pose(data)
        mj.mj_jacSite(model, data, self._jacp, self._jacr, self._site_id)
        jac = np.vstack((self._jacp[:, self._dofadr], self._jacr[:, self._dofadr]))  # (6, n)
        twist = np.concatenate(
            (v_ff + pos_gain_per_sec * (x_des - x), cfg.rot_gain_per_sec * rotation_error(r, r_des))
        )
        jjt = jac @ jac.T + (cfg.damping**2) * self._eye6
        dq = jac.T @ np.linalg.solve(jjt, twist)

        q = self.joint_positions(data)
        # exact (undamped, rank-truncated) nullspace projector: a damped one would leak the
        # posture term into the task space and leave a steady-state tool error
        posture = cfg.nullspace_gain_per_sec * (self._q_posture - q)
        dq = dq + posture - np.linalg.pinv(jac, rcond=1e-2) @ (jac @ posture)

        dq = np.clip(dq, -cfg.max_joint_speed_radps, cfg.max_joint_speed_radps)
        q_new = np.clip(q_cmd + dq * dt, self._lo, self._hi)
        q_new = np.clip(q_new, q - cfg.max_lead_rad, q + cfg.max_lead_rad)
        return q_new, (q_new - q_cmd) / dt
