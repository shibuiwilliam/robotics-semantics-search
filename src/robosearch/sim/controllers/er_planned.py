"""``er_planned``: the scripted programs with an ER plan's xy positions (ADR-0023 A-22).

ER decides **where**: the xy of the grasp, optional transit points and the place target. Heights,
grasp orientation, speeds and gains stay those of the scripted controller (hover, grasp offset,
lift and retreat heights of the per-robot controller YAML), so a plan fails the way an ER-planned
robot fails (a point a few centimetres off, the wrong object) and not through depth noise on a
surface height. The grasp orientation still comes from the controller's own object-pose logic
(the tool points down): a stated limitation of the E2 report.

The class reuses the existing ``ProgramController`` state machines unchanged. It builds the
scripted program of its task (``bin_place``, ``shelf_place``, ``stack``, ``cluttered_pick``) from
the TRUE scene, exactly as the scripted controller does (the same ``rng`` draws in the same order,
so the paired scripted episode of the same slot differs through the plan only), and then rewrites
the targets of that step list::

    approach / descend / lift   x, y := plan pick + the scripted grasp jitter
    (new) transit_<i>           after ``lift``, at the lift target's height, one per via point
    transport / lower / retreat x, y := plan place + the scripted place jitter  (not cluttered_pick)

``cluttered_pick`` has no place point: its place stays the scripted one. The success goal is the
scripted one too (the TRUE place target of the scene), so the outcome is the same physics outcome
as in every other corpus; nothing about "plan success" is judged here.

``controller_params`` carries ``er_plan`` (the ``ERPlanExec`` dict) and ``er_plan_sha256``
(:class:`~robosearch.sim.controllers.base.ControllerParams`); the reproducibility tuple of
CLAUDE.md 1.3 uses the policy id :func:`er_planned_policy_id` (``er_planned@sha256:<digest>``),
a derived string, while the stored ``controller_id`` stays ``er_planned``. The plan is validated
before the first step (:class:`PlanRejected`); a digest that does not match the plan is refused
(:class:`ERPlanDigestMismatchError`, ``er_plan_digest_mismatch``).

Units SI; frames world.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Final

import numpy as np
from pydantic import JsonValue

from robosearch.schemas.er import ERPlanExec, plan_exec_sha256
from robosearch.sim.controllers.base import ControllerParams
from robosearch.sim.controllers.config import ControllerConfig
from robosearch.sim.controllers.fsm import MoveStep, ProgramContext, ProgramController, Step
from robosearch.sim.controllers.outcomes import Goal
from robosearch.sim.controllers.scene_place import (
    BinPlaceController,
    ClutteredPickController,
    ShelfPlaceController,
    StackController,
)
from robosearch.sim.controllers.tasks import SceneTask
from robosearch.sim.controllers.workspace import robot_workspace
from robosearch.sim.robot_descriptor import RobotDescriptor

__all__ = [
    "ER_PLANNED_ID",
    "ER_PLANNED_TASKS",
    "ERPlanDigestMismatchError",
    "ERPlannedBinPlace",
    "ERPlannedClutteredPick",
    "ERPlannedController",
    "ERPlannedShelfPlace",
    "ERPlannedStack",
    "PlanRejected",
    "er_planned_policy_id",
    "verified_er_plan",
]

ER_PLANNED_ID: Final[str] = "er_planned"
"""The stored ``controller_id`` of every ER-planned episode."""

ER_PLANNED_TASKS: Final[tuple[str, ...]] = ("bin_place", "shelf_place", "stack", "cluttered_pick")
"""The task types with an ER plan (the four with an ``erb-traj-v1`` request)."""

_GRASP_STEPS: Final[frozenset[str]] = frozenset({"approach", "descend", "lift"})
_PLACE_STEPS: Final[frozenset[str]] = frozenset({"transport", "lower", "retreat"})


class PlanRejected(ValueError):
    """The plan violates the controller's own preconditions: a configuration error of the run.

    It cannot happen for a plan that passed the plan stage's checks (the same workspace box), and
    is not a failed episode.
    """


class ERPlanDigestMismatchError(ValueError):
    """``er_plan_sha256`` does not equal ``plan_exec_sha256`` of the plan: Pass 1 refuses to run."""

    code: Final[str] = "er_plan_digest_mismatch"

    def __init__(self, detail: str = "") -> None:
        suffix = f": {detail}" if detail else ""
        super().__init__(f"{self.code}{suffix}")


def er_planned_policy_id(er_plan_sha256: str) -> str:
    """``er_planned@sha256:<digest>``: the policy id of the reproducibility tuple."""
    return f"{ER_PLANNED_ID}@sha256:{er_plan_sha256}"


def verified_er_plan(er_plan: object, er_plan_sha256: str) -> ERPlanExec:
    """The :class:`ERPlanExec` of ``er_plan``, after recomputing and checking its digest.

    Raises:
        ERPlanDigestMismatchError: the recomputed ``plan_exec_sha256`` differs from
            ``er_plan_sha256`` (nothing may be stepped).
        ValueError: ``er_plan`` is not a valid ``er-plan-exec-v1`` object.
    """
    plan = ERPlanExec.model_validate(er_plan)
    if plan_exec_sha256(plan) != er_plan_sha256:
        raise ERPlanDigestMismatchError("er_plan_sha256 differs from the digest of er_plan")
    return plan


class ERPlannedController(ProgramController):
    """The scripted program of ``base_cls`` with the plan's pick, via and place xy (module docs)."""

    base_cls: type[ProgramController]

    def __init__(
        self,
        desc: RobotDescriptor,
        cfg: ControllerConfig,
        params: ControllerParams,
        rng: np.random.Generator | None = None,
        *,
        scene: SceneTask | None = None,
    ) -> None:
        super().__init__(desc, cfg, params, rng, scene=scene)
        if params.er_plan is None or params.er_plan_sha256 is None:
            raise ValueError("er_planned needs ControllerParams.er_plan and er_plan_sha256")
        self._plan = verified_er_plan(params.er_plan, params.er_plan_sha256)
        self._check_plan(self._plan)
        self._base: ProgramController = self.base_cls(desc, cfg, params, rng, scene=scene)

    # ------------------------------------------------------------------ Controller protocol
    @property
    def controller_id(self) -> str:
        return ER_PLANNED_ID

    @property
    def policy_id(self) -> str:
        return er_planned_policy_id(str(self._params.er_plan_sha256))

    def controller_params(self) -> dict[str, JsonValue]:
        out = super().controller_params()
        out["policy_id"] = self.policy_id
        out["base_controller_id"] = f"scripted_ik_{self.task_type}_{self._desc.robot_model}_v1"
        return out

    # ---------------------------------------------------------------------------- the plan
    def _check_plan(self, plan: ERPlanExec) -> None:
        """Before the first step: finite xy inside the workspace box, at most 4 via points."""
        box = robot_workspace(self._desc.robot_model)
        points: list[tuple[str, tuple[float, float]]] = [("pick", plan.pick_xy_m)]
        points += [(f"via_{i}", xy) for i, xy in enumerate(plan.via_xy_m)]
        if plan.place_xy_m is not None:
            points.append(("place", plan.place_xy_m))
        for name, (x, y) in points:
            if not (np.isfinite(x) and np.isfinite(y) and box.contains(x, y)):
                raise PlanRejected(
                    f"{name} point of the plan is outside the {self._desc.robot_model} workspace"
                )
        if len(plan.via_xy_m) > 4:
            raise PlanRejected("a plan has at most 4 via points")
        has_place = self.task_type != "cluttered_pick"
        if has_place and plan.place_xy_m is None:
            raise PlanRejected(f"a {self.task_type} plan needs a place point")
        if not has_place and plan.place_xy_m is not None:
            raise PlanRejected("a cluttered_pick plan has no place point")

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        steps, goal = self._base.build_program(ctx)
        summary = dict(self._base.program_summary())
        gj = _xy(summary, "grasp_offset_xy_m")
        tj = _xy(summary, "place_jitter_xy_m")
        plan = self._plan
        gx, gy = plan.pick_xy_m[0] + gj[0], plan.pick_xy_m[1] + gj[1]
        out: list[Step] = []
        for original in steps:
            if not isinstance(original, MoveStep):
                out.append(original)
                continue
            z = original.target_m[2]
            step = original
            if original.name in _GRASP_STEPS:
                step = replace(original, target_m=(gx, gy, z))
            elif original.name in _PLACE_STEPS and plan.place_xy_m is not None:
                step = replace(
                    original,
                    target_m=(plan.place_xy_m[0] + tj[0], plan.place_xy_m[1] + tj[1], z),
                )
            out.append(step)
            if step.name == "lift":  # transit points at the lift target's height
                out += [
                    MoveStep(f"transit_{i + 1}", (vx, vy, z), self._params.approach_speed_mps)
                    for i, (vx, vy) in enumerate(plan.via_xy_m)
                ]
        summary["er_plan_grasp_xy_m"] = [float(gx), float(gy)]
        summary["er_plan_place_xy_m"] = (
            None
            if plan.place_xy_m is None
            else [float(plan.place_xy_m[0] + tj[0]), float(plan.place_xy_m[1] + tj[1])]
        )
        self._summary = summary
        return out, goal


def _xy(summary: dict[str, JsonValue], key: str) -> tuple[float, float]:
    value = summary[key]
    assert isinstance(value, list) and len(value) == 2
    x, y = value
    assert isinstance(x, int | float) and isinstance(y, int | float)
    return float(x), float(y)


class ERPlannedBinPlace(ERPlannedController):
    task_type = "bin_place"
    base_cls = BinPlaceController


class ERPlannedShelfPlace(ERPlannedController):
    task_type = "shelf_place"
    base_cls = ShelfPlaceController


class ERPlannedStack(ERPlannedController):
    task_type = "stack"
    base_cls = StackController


class ERPlannedClutteredPick(ERPlannedController):
    task_type = "cluttered_pick"
    base_cls = ClutteredPickController
