"""Scene-place programs of the Phase 6 scenarios (ADR-0021 D-2).

``cluttered_pick`` is :class:`~robosearch.sim.controllers.pick_place.PickPlaceController` with its
own ``task_type`` (same program; the distractors and obstacles reach the outcome monitor through
:attr:`SceneTask.part_bodies`). ``bin_place``, ``shelf_place`` and ``stack`` are built from the
pick-and-place state machine with the layout's scene place target::

    approach -> descend -> grasp -> lift (to the transit height) -> transport (above the place
    point) -> lower (to the support surface + clearance) -> release -> retreat (vertical)

* transit height (tool site) = ``max(grasp height + lift_height_m, lowered place pose +
  transit_hover_m)``, so the carried object clears the bin wall / shelf board / stack top
  (``shelf_place``: "max(lift height, shelf top + hover)");
* lowered place pose = support surface z + the object's resting offset + ``grasp_z_offset_m`` +
  ``place_drop_clearance_m`` + ``release_clearance_m`` (``tasks.yaml``): the pick-and-place lower
  move shifted from the table to the support surface (bin floor top, shelf board top, top base);
* the place point is the layout's (bin / shelf / stack centre) plus the same Gaussian place jitter
  as pick-and-place; the grasp jitter and transit-height jitter are pick-and-place's.

Random draws (episode ``rng``, fixed count and order): grasp jitter (2), hover jitter (1), place
jitter (2), disturbance direction (1). The disturbance pulse hits the carried object during
transport iff ``motion.pick_place_disturbance`` (as pick-and-place).
"""

from __future__ import annotations

from abc import abstractmethod

from robosearch.sim.controllers.fsm import (
    GripperStep,
    MoveStep,
    ProgramContext,
    ProgramController,
    Pulse,
    Step,
)
from robosearch.sim.controllers.outcomes import BinGoal, Goal, StackGoal, SurfaceGoal
from robosearch.sim.controllers.pick_place import (
    PickPlaceController,
    _bounded_normal,  # pyright: ignore[reportPrivateUsage]
    disturbance_direction,
    grasp_prefix,
)
from robosearch.sim.controllers.tasks import SceneTask

__all__ = [
    "BinPlaceController",
    "ClutteredPickController",
    "ScenePlaceController",
    "ShelfPlaceController",
    "StackController",
]


class ClutteredPickController(PickPlaceController):
    """``cluttered_pick``: the pick-and-place program among distractors and obstacles."""

    task_type = "cluttered_pick"


class ScenePlaceController(ProgramController):
    """Pick and place onto the layout's scene place target (see the module docstring)."""

    @abstractmethod
    def place_motion(self, scene: SceneTask) -> tuple[float, float]:
        """``(release_clearance_m, transit_hover_m)`` of this task (``tasks.yaml``)."""

    @abstractmethod
    def place_goal(
        self, scene: SceneTask, place_xy: tuple[float, float], rest_offset_m: float
    ) -> Goal:
        """Success goal; ``rest_offset_m`` = object centre above the support it rests on."""

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        m, p = self.config.motion, self.params
        scene = self.require_scene()
        place_xy, place_height = scene.require_place()
        release_clearance, transit_hover = self.place_motion(scene)
        rng = ctx.rng
        sigma = p.waypoint_jitter_m
        gj = _bounded_normal(rng, sigma * m.grasp_jitter_fraction, 2)
        hover_dz = float(_bounded_normal(rng, sigma * m.transit_z_jitter_fraction, 1)[0])
        tj = _bounded_normal(rng, sigma * m.place_jitter_fraction, 2)
        dvec = disturbance_direction(rng)
        force = (
            p.disturbance_force_n * dvec[0],
            p.disturbance_force_n * dvec[1],
            p.disturbance_force_n * dvec[2],
        )
        pulse = (
            Pulse(p.disturbance_time_frac, p.disturbance_duration_sec, force)
            if m.pick_place_disturbance
            else None
        )

        obj_z = float(ctx.obj_pos_m[2])
        rest_offset = obj_z - float(self.descriptor.table_top_z_m)
        zg = obj_z + m.grasp_z_offset_m
        z_place = (
            place_height + rest_offset + m.grasp_z_offset_m + m.place_drop_clearance_m
        ) + release_clearance
        z_transit = max(zg + m.lift_height_m, z_place + transit_hover)
        px = float(place_xy[0] + tj[0])
        py = float(place_xy[1] + tj[1])

        steps = grasp_prefix(m, p, ctx, gj, hover_dz)
        lift = steps[-1]
        assert isinstance(lift, MoveStep) and lift.name == "lift"
        steps[-1] = MoveStep(
            "lift", (lift.target_m[0], lift.target_m[1], z_transit), lift.speed_mps
        )
        steps += [
            MoveStep("transport", (px, py, z_transit), p.approach_speed_mps, pulse),
            MoveStep("lower", (px, py, z_place), 0.5 * p.approach_speed_mps),
            GripperStep("release", 0.0, m.release_dwell_sec),
            MoveStep("retreat", (px, py, z_place + m.retreat_height_m), p.approach_speed_mps),
        ]
        self._summary = {
            "grasp_offset_xy_m": [float(gj[0]), float(gj[1])],
            "place_xy_m": [float(place_xy[0]), float(place_xy[1])],
            "place_jitter_xy_m": [float(tj[0]), float(tj[1])],
            "transit_z_m": float(z_transit),
            "place_tool_z_m": float(z_place),
            "disturbance_dir_xyz": list(dvec),
        }
        return steps, self.place_goal(scene, place_xy, rest_offset)


class BinPlaceController(ScenePlaceController):
    """``bin_place``: lower into the bin to its floor + clearance, release, retreat."""

    task_type = "bin_place"

    def place_motion(self, scene: SceneTask) -> tuple[float, float]:
        t = scene.tasks.bin_place
        return t.release_clearance_m, t.transit_hover_m

    def place_goal(
        self, scene: SceneTask, place_xy: tuple[float, float], rest_offset_m: float
    ) -> Goal:
        if scene.bin_inner_half_m is None or scene.bin_wall_top_z_m is None:
            raise ValueError("bin_place needs the bin geometry (SceneTask.from_layout)")
        return BinGoal(
            centre_xy_m=place_xy,
            inner_half_m=scene.bin_inner_half_m,
            margin_m=scene.tasks.bin_place.footprint_margin_m,
            wall_top_z_m=scene.bin_wall_top_z_m,
        )


class ShelfPlaceController(ScenePlaceController):
    """``shelf_place``: transit above the board, lower onto it, release, retreat."""

    task_type = "shelf_place"

    def place_motion(self, scene: SceneTask) -> tuple[float, float]:
        t = scene.tasks.shelf_place
        return t.release_clearance_m, t.transit_hover_m

    def place_goal(
        self, scene: SceneTask, place_xy: tuple[float, float], rest_offset_m: float
    ) -> Goal:
        _, place_height = scene.require_place()
        t = scene.tasks.shelf_place
        return SurfaceGoal(
            target_xy_m=place_xy,
            rest_height_m=place_height - float(self.descriptor.table_top_z_m),
            place_tol_m=t.place_tol_m,
            rest_height_tol_m=t.rest_height_tol_m,
        )


class StackController(ScenePlaceController):
    """``stack``: place the target on the top base box."""

    task_type = "stack"

    def place_motion(self, scene: SceneTask) -> tuple[float, float]:
        t = scene.tasks.stack
        return t.release_clearance_m, t.transit_hover_m

    def place_goal(
        self, scene: SceneTask, place_xy: tuple[float, float], rest_offset_m: float
    ) -> Goal:
        if not scene.stack_base_bodies:
            raise ValueError("stack needs its base bodies (SceneTask.from_layout)")
        _, place_height = scene.require_place()
        t = scene.tasks.stack
        n = len(scene.stack_base_bodies)
        # equal base boxes stacked from the table: each is (place height - table) / n tall
        half = (place_height - float(self.descriptor.table_top_z_m)) / (2.0 * n)
        return StackGoal(
            base_bodies=scene.stack_base_bodies,
            top_offset_m=half,
            rest_offset_m=rest_offset_m,
            centre_tol_m=t.centre_tol_m,
            rest_height_tol_m=t.rest_height_tol_m,
            base_displacement_max_m=t.base_displacement_max_m,
            base_tilt_max_deg=t.base_tilt_max_deg,
        )
