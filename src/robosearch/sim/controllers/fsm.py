"""Finite-state-machine engine shared by every scripted pick-style controller.

A task is a *program*: an ordered list of steps (:class:`MoveStep`, :class:`GripperStep`,
:class:`HoldStep`) built at :meth:`ProgramController.reset` from the object pose, the sampled
:class:`~robosearch.sim.controllers.base.ControllerParams` and the episode ``rng``. The engine
executes one step at a time:

* ``MoveStep``  minimum-jerk Cartesian segment from the previous waypoint to ``target`` at the
  commanded speed, followed by a settle check (tool-site error and joint speed below the
  tolerances). Exceeding the phase budget (``timeout_factor * nominal + settle_timeout_sec``)
  aborts the program with phase ``failed`` (reported to the outcome monitor as a timeout).
* ``GripperStep`` sets the grasp strength (0 = open, 1 = fully closed command) and dwells.
* ``HoldStep``  keeps the pose for a fixed time.

Any step may carry a :class:`Pulse` (a disturbance force on the target object applied through
``data.xfrc_applied``). Embodiment specifics (names, gains, geometry, thresholds) come from the
robot descriptor and :class:`~robosearch.sim.controllers.config.ControllerConfig`.

Scenario episodes (ADR-0021 D-2) pass a :class:`~robosearch.sim.controllers.tasks.SceneTask`
(``scene=``): its environment part bodies are classified ``OTHER_OBJECT`` by the outcome monitor
and the scene-place / push programs read their place target and thresholds from it. ``scene=None``
(every legacy episode) is the unchanged code path.

Randomness: every random quantity is drawn from the ``rng`` passed to ``reset`` (never a global
generator): program jitter first, then one ``standard_normal`` draw per control step for the
command-noise AR(1) filters, so a trajectory is a pure function of ``(params, seed)``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from robosearch.sim import import_mujoco
from robosearch.sim.controllers.base import ControllerParams, MjData, MjModel, Outcome
from robosearch.sim.controllers.config import ControllerConfig
from robosearch.sim.controllers.ik import DifferentialIK, rotation_error
from robosearch.sim.controllers.outcomes import Goal, OutcomeMonitor
from robosearch.sim.controllers.tasks import SceneTask
from robosearch.sim.robot_descriptor import RobotDescriptor

mj = import_mujoco()

__all__ = [
    "GripperStep",
    "HoldStep",
    "MoveStep",
    "ProgramContext",
    "ProgramController",
    "Pulse",
    "Step",
]

type Vec = NDArray[np.float64]


@dataclass(frozen=True)
class Pulse:
    """Disturbance force on the target object (world frame), applied inside one step.

    ``start_frac`` is the fraction of the step's nominal duration at which the pulse starts.
    """

    start_frac: float
    duration_sec: float
    force_n: tuple[float, float, float]


@dataclass(frozen=True)
class MoveStep:
    name: str
    target_m: tuple[float, float, float]  # world frame
    speed_mps: float
    pulse: Pulse | None = None
    fine: bool = False  # settle to ``fine_tol_m`` instead of ``pos_tol_m`` (precise centring)


@dataclass(frozen=True)
class GripperStep:
    name: str
    strength: float  # 0 = open command, 1 = fully closed command
    dwell_sec: float


@dataclass(frozen=True)
class HoldStep:
    name: str
    duration_sec: float
    pulse: Pulse | None = None


type Step = MoveStep | GripperStep | HoldStep


@dataclass(frozen=True)
class ProgramContext:
    """Inputs a task passes to its program builder."""

    obj_pos_m: Vec  # world frame, object centre at reset
    ee_pos_m: Vec  # world frame, tool site at reset
    rng: np.random.Generator


def _min_jerk(tau: float) -> tuple[float, float]:
    """Minimum-jerk position fraction and its derivative w.r.t. ``tau`` in [0, 1]."""
    s = tau * tau * tau * (10.0 + tau * (-15.0 + 6.0 * tau))
    ds = 30.0 * tau * tau * (1.0 - tau) ** 2
    return s, ds


class ProgramController(ABC):
    """Base class: IK + program execution + outcome monitoring. Subclasses build the program."""

    task_type: str = ""

    def __init__(
        self,
        desc: RobotDescriptor,
        cfg: ControllerConfig,
        params: ControllerParams,
        rng: np.random.Generator | None = None,
        *,
        scene: SceneTask | None = None,
    ) -> None:
        self._desc = desc
        self._cfg = cfg
        self._params = params
        self._rng = rng
        self._scene = scene
        self._bound = False
        self._phase = "init"
        self._resolved: dict[str, JsonValue] = {}
        self._summary: dict[str, JsonValue] = {}

    # ------------------------------------------------------------------ Controller protocol
    @property
    def config(self) -> ControllerConfig:
        return self._cfg

    @property
    def params(self) -> ControllerParams:
        return self._params

    @property
    def descriptor(self) -> RobotDescriptor:
        return self._desc

    @property
    def scene(self) -> SceneTask | None:
        """Scene facts of a scenario episode (``None`` for a legacy episode)."""
        return self._scene

    def require_scene(self) -> SceneTask:
        """:attr:`scene`, or ``ValueError`` for a program that needs one."""
        if self._scene is None:
            raise ValueError(f"{self.task_type} needs scene facts (make_controller(..., scene=))")
        return self._scene

    @property
    def controller_id(self) -> str:
        return f"scripted_ik_{self.task_type}_{self._desc.robot_model}_v1"

    @property
    def duration_sec(self) -> float:
        return self._params.duration_sec

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def done(self) -> bool:
        return self._phase in ("done", "failed")

    @property
    def program(self) -> tuple[Step, ...]:
        """The step list built by the last :meth:`reset` (read-only; empty before it)."""
        return tuple(getattr(self, "_program", ()))

    def outcome(self) -> Outcome:
        if not self._bound:
            raise RuntimeError("outcome() called before reset()")
        return self._monitor.result(self._data)

    def controller_params(self) -> dict[str, JsonValue]:
        out: dict[str, JsonValue] = {
            "controller_id": self.controller_id,
            "robot_model": self._desc.robot_model,
            "task_type": self.task_type,
        }
        for key, value in self._params.model_dump().items():
            out[key] = value
        out.update(self._resolved)
        return out

    # ------------------------------------------------------------------ subclass hooks
    @abstractmethod
    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        """Return the step list and the success goal for this episode."""

    def tool_rotation(self, tool_down: Vec) -> Vec:
        """Desired world <- tool-site rotation for the whole episode (default: tool down)."""
        return tool_down

    def program_summary(self) -> dict[str, JsonValue]:
        """Resolved random quantities recorded in ``controller_params``.

        ``build_program`` fills ``self._summary`` (JSON-friendly values); override to extend.
        """
        return dict(self._summary)

    # ------------------------------------------------------------------ reset
    def reset(self, model: MjModel, data: MjData, rng: np.random.Generator | None = None) -> None:
        gen = rng if rng is not None else self._rng
        if gen is None:
            raise ValueError("no rng: pass one to make_controller(...) or reset(...)")
        self._rng = gen
        desc, cfg = self._desc, self._cfg
        self._data = data
        self._dt = float(model.opt.timestep)

        joint_ids = np.array([int(model.joint(j).id) for j in desc.arm_joints], dtype=np.intp)
        self._arm_ctrl = np.array(
            [int(model.actuator(a).id) for a in desc.arm_actuators], dtype=np.intp
        )
        self._grip_ctrl = np.array(
            [int(model.actuator(a).id) for a in desc.gripper_actuators], dtype=np.intp
        )
        self._ee_site = int(model.site(desc.ee_site).id)
        self._ik = DifferentialIK(
            model,
            self._ee_site,
            joint_ids,
            cfg.ik,
            np.asarray(desc.home_arm_qpos, dtype=np.float64),
        )
        self._r_des: Vec = self.tool_rotation(
            np.asarray(cfg.tool_down_rotation, dtype=np.float64).reshape(3, 3)
        )
        obj_spec = desc.objects[self._params.target_object]
        self._obj_body = int(model.body(obj_spec.body).id)

        self._ik.reset(model, data)
        ee_pos, _ = self._ik.site_pose(data)
        obj_pos = np.asarray(data.xpos[self._obj_body], dtype=np.float64).copy()

        self._program, goal = self.build_program(ProgramContext(obj_pos, ee_pos, gen))
        parts = () if self._scene is None else self._scene.part_bodies
        self._monitor = OutcomeMonitor(
            model, desc, self._params.target_object, goal, cfg.outcome, other_object_bodies=parts
        )
        self._monitor.reset(data)

        self._q_cmd: Vec = self._ik.joint_positions(data)
        self._dq_cmd: Vec = np.zeros_like(self._q_cmd)
        # servo-lag lead: a PD position servo lags a moving target by kd / kp seconds
        kp = -np.asarray(model.actuator_biasprm, dtype=np.float64)[self._arm_ctrl, 1]
        kd = -np.asarray(model.actuator_biasprm, dtype=np.float64)[self._arm_ctrl, 2]
        self._lead: Vec = cfg.ik.servo_lead_gain * np.clip(kd / np.maximum(kp, 1e-9), 0.0, 0.3)
        self._x_des: Vec = ee_pos.copy()
        self._v_ff: Vec = np.zeros(3)
        self._strength = 0.0
        self._idx = -1
        self._phase = "init"
        self._t0 = 0.0
        self._p0: Vec = ee_pos.copy()
        self._p1: Vec = ee_pos.copy()
        self._move_T = 1.0
        self._budget = 1.0
        self._pulse_force: Vec = np.zeros(3)
        self._pulse_window = (math.inf, math.inf)
        self._phase_failed = ""
        self._program_fine = False

        n_noise = int(self._ik.n_joints) + 1
        self._noise: Vec = np.zeros(n_noise)
        a = math.exp(-self._dt / cfg.noise.tau_sec)
        self._noise_a = a
        self._noise_b = math.sqrt(1.0 - a * a)
        scale = np.full(n_noise, cfg.noise.joint_scale)
        scale[-1] = cfg.noise.gripper_scale
        self._noise_std: Vec = scale * self._params.ctrl_noise_std

        self._resolved = self.program_summary()
        self._bound = True
        self._enter_next(float(data.time))

    # ------------------------------------------------------------------ stepping
    def control(self, model: MjModel, data: MjData) -> None:
        if not self._bound:
            raise RuntimeError("control() called before reset()")
        t = float(data.time)
        self._monitor.observe(model, data)
        x_meas, r_meas = self._ik.site_pose(data)

        self._v_ff = np.zeros(3)
        pulse_on = False
        if self._phase not in ("done", "failed"):
            step = self._program[self._idx]
            if isinstance(step, MoveStep):
                self._run_move(t, x_meas, r_meas, data)
            elif isinstance(step, GripperStep):
                if t - self._t0 >= step.dwell_sec:
                    self._enter_next(t)
            else:
                if t - self._t0 >= step.duration_sec:
                    self._enter_next(t)
            pulse_on = self._pulse_active(t)

        if self._phase_failed:
            self._phase = "failed"

        self._q_cmd, self._dq_cmd = self._ik.step(
            model,
            data,
            self._q_cmd,
            self._x_des,
            self._r_des,
            self._v_ff,
            self._dt,
            self._params.ik_gain_per_sec,
        )
        self._noise = self._noise_a * self._noise + self._noise_b * self._noise_std * (
            self._require_rng().standard_normal(self._noise.size)
        )
        self._write_ctrl(data)
        data.xfrc_applied[self._obj_body, :3] = self._pulse_force if pulse_on else 0.0

    # ------------------------------------------------------------------ internals
    def _require_rng(self) -> np.random.Generator:
        assert self._rng is not None
        return self._rng

    def _write_ctrl(self, data: MjData) -> None:
        desc = self._desc
        data.ctrl[self._arm_ctrl] = self._q_cmd + self._lead * self._dq_cmd + self._noise[:-1]
        strength = float(np.clip(self._strength + self._noise[-1], 0.0, 1.0))
        data.ctrl[self._grip_ctrl] = desc.gripper_open_ctrl + strength * (
            desc.gripper_closed_ctrl - desc.gripper_open_ctrl
        )

    def _pulse_active(self, t: float) -> bool:
        return self._pulse_window[0] <= t < self._pulse_window[1]

    def _set_pulse(self, pulse: Pulse | None, t0: float, nominal_sec: float) -> None:
        if pulse is None:
            self._pulse_window = (math.inf, math.inf)
            self._pulse_force = np.zeros(3)
            return
        start = t0 + pulse.start_frac * nominal_sec
        self._pulse_window = (start, start + pulse.duration_sec)
        self._pulse_force = np.asarray(pulse.force_n, dtype=np.float64)

    def _enter_next(self, t: float) -> None:
        """Advance to the next program step (or ``done``)."""
        self._idx += 1
        if self._idx >= len(self._program):
            self._phase = "done"
            self._set_pulse(None, t, 1.0)
            return
        step = self._program[self._idx]
        self._phase = step.name
        self._t0 = t
        if isinstance(step, MoveStep):
            self._p0 = self._x_des.copy()
            self._p1 = np.asarray(step.target_m, dtype=np.float64)
            dist = float(np.linalg.norm(self._p1 - self._p0))
            self._move_T = max(dist / step.speed_mps, self._cfg.motion.min_move_sec)
            self._budget = (
                self._cfg.motion.timeout_factor * self._move_T + self._cfg.motion.settle_timeout_sec
            )
            self._program_fine = step.fine
            self._set_pulse(step.pulse, t, self._move_T)
        elif isinstance(step, GripperStep):
            self._strength = step.strength
            self._set_pulse(None, t, 1.0)
        else:
            self._set_pulse(step.pulse, t, step.duration_sec)

    def _run_move(self, t: float, x_meas: Vec, r_meas: Vec, data: MjData) -> None:
        m = self._cfg.motion
        el = t - self._t0
        tau = el / self._move_T
        if tau < 1.0:
            s, ds = _min_jerk(tau)
            delta = self._p1 - self._p0
            self._x_des = self._p0 + s * delta
            self._v_ff = delta * (ds / self._move_T)
            return
        self._x_des = self._p1.copy()
        err = float(np.linalg.norm(self._p1 - x_meas))
        rot_err = float(np.linalg.norm(rotation_error(r_meas, self._r_des)))
        settled = (
            err <= (m.fine_tol_m if self._program_fine else m.pos_tol_m)
            and rot_err <= m.rot_tol_rad
            and self._ik.joint_speed_max(data) <= m.settle_joint_speed_radps
        )
        if settled:
            self._enter_next(t)
        elif el > self._budget:
            self._phase_failed = self._phase
            self._monitor.note_timeout(t)
