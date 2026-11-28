"""``lift_and_hold_with_disturbance`` task program.

approach -> descend -> close gripper -> lift -> hold, with a horizontal disturbance force pulse
of ``disturbance_force_n`` on the object at ``disturbance_time_frac`` of the hold. The hold lasts
until shortly before the sampled episode duration; success = the object is still lifted and
still grasped at the end.
"""

from __future__ import annotations

import numpy as np

from robosearch.sim.controllers.fsm import (
    GripperStep,
    HoldStep,
    MoveStep,
    ProgramContext,
    ProgramController,
    Pulse,
    Step,
)
from robosearch.sim.controllers.outcomes import Goal, HoldGoal
from robosearch.sim.controllers.pick_place import (
    _bounded_normal,  # pyright: ignore[reportPrivateUsage]
    disturbance_direction,
    grasp_prefix,
)

__all__ = ["LiftHoldController"]


def _nominal_sec(
    steps: list[Step], start: np.ndarray, min_move_sec: float, settle_sec: float
) -> float:
    """Nominal program time: move times (distance / speed, floored) + dwells + settle slack."""
    pos = start.copy()
    total = 0.0
    for step in steps:
        if isinstance(step, MoveStep):
            tgt = np.asarray(step.target_m, dtype=np.float64)
            total += max(float(np.linalg.norm(tgt - pos)) / step.speed_mps, min_move_sec)
            total += settle_sec
            pos = tgt
        elif isinstance(step, GripperStep):
            total += step.dwell_sec
        else:
            total += step.duration_sec
    return total


class LiftHoldController(ProgramController):
    """Scripted differential-IK lift-and-hold with a disturbance pulse."""

    task_type = "lift_and_hold_with_disturbance"

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        m, p = self.config.motion, self.params
        rng = ctx.rng
        sigma = p.waypoint_jitter_m
        gj = _bounded_normal(rng, sigma * m.grasp_jitter_fraction, 2)
        hover_dz = float(_bounded_normal(rng, sigma * m.transit_z_jitter_fraction, 1)[0])
        dvec = disturbance_direction(rng)
        force = (
            p.disturbance_force_n * dvec[0],
            p.disturbance_force_n * dvec[1],
            p.disturbance_force_n * dvec[2],
        )
        steps = grasp_prefix(m, p, ctx, gj, hover_dz)
        used = _nominal_sec(steps, ctx.ee_pos_m, m.min_move_sec, 0.2)
        hold_sec = max(m.hold_min_sec, p.duration_sec - used - m.tail_margin_sec)
        pulse = Pulse(p.disturbance_time_frac, p.disturbance_duration_sec, force)
        steps.append(HoldStep("hold", hold_sec, pulse))
        self._summary = {
            "grasp_offset_xy_m": [float(gj[0]), float(gj[1])],
            "hold_sec": float(hold_sec),
            "disturbance_dir_xyz": list(dvec),
        }
        return steps, HoldGoal()
