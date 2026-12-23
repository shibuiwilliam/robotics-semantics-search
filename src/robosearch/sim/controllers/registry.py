"""Controller registry: ``make_controller(robot_model, task_type, params, rng)``.

Entries map ``(robot_model, task_type)`` to a controller class and a per-robot config file in
``configs/sim/controllers/``. A new embodiment (P1-07b) registers its entries; the state
machines themselves stay robot-agnostic.

Phase 6 scenarios (ADR-0021 D-2) register ``cluttered_pick``, ``bin_place``, ``shelf_place``,
``stack`` and ``push_slide`` for both arms with the same per-robot config files (their task
thresholds live in ``configs/sim/library/tasks.yaml``). A scenario episode passes its in-memory
descriptor (``desc=``, objects = the layout's target) and its scene facts (``scene=``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robosearch.sim.controllers.base import Controller, ControllerParams
from robosearch.sim.controllers.config import ControllerConfig, load_controller_config
from robosearch.sim.controllers.er_planned import (
    ERPlannedBinPlace,
    ERPlannedClutteredPick,
    ERPlannedShelfPlace,
    ERPlannedStack,
)
from robosearch.sim.controllers.fsm import ProgramController
from robosearch.sim.controllers.lift_hold import LiftHoldController
from robosearch.sim.controllers.pick_place import PickPlaceController
from robosearch.sim.controllers.push_slide import PushSlideController
from robosearch.sim.controllers.scene_place import (
    BinPlaceController,
    ClutteredPickController,
    ShelfPlaceController,
    StackController,
)
from robosearch.sim.controllers.tasks import SceneTask
from robosearch.sim.robot_descriptor import RobotDescriptor, load_robot_descriptor

__all__ = [
    "controller_config_for",
    "list_controllers",
    "list_er_planned_controllers",
    "make_controller",
    "register_controller",
]


@dataclass(frozen=True)
class _Entry:
    cls: type[ProgramController]
    config_file: str


_REGISTRY: dict[tuple[str, str], _Entry] = {}
_ER_PLANNED: dict[tuple[str, str], _Entry] = {}
"""``er_planned`` entries (ADR-0023 A-22): chosen instead of the scripted entry of the same
``(robot_model, task_type)`` iff the parameters carry an ER plan."""


def register_controller(
    robot_model: str, task_type: str, cls: type[ProgramController], config_file: str
) -> None:
    """Register ``cls`` for ``(robot_model, task_type)`` with ``configs/sim/controllers/<file>``."""
    key = (robot_model, task_type)
    if key in _REGISTRY:
        raise ValueError(f"controller already registered for {key}")
    _REGISTRY[key] = _Entry(cls, config_file)


def list_controllers() -> tuple[tuple[str, str], ...]:
    """Sorted registered ``(robot_model, task_type)`` pairs."""
    return tuple(sorted(_REGISTRY))


def list_er_planned_controllers() -> tuple[tuple[str, str], ...]:
    """Sorted ``(robot_model, task_type)`` pairs that have an ``er_planned`` controller."""
    return tuple(sorted(_ER_PLANNED))


def controller_config_for(
    robot_model: str, config_dir: Path | None = None
) -> ControllerConfig | None:
    """Controller config of ``robot_model`` (shared by its tasks), or ``None`` if unregistered."""
    for (robot, _task), entry in sorted(_REGISTRY.items()):
        if robot == robot_model:
            return load_controller_config(entry.config_file, config_dir)
    return None


def make_controller(
    robot_model: str,
    task_type: str,
    params: Mapping[str, object] | ControllerParams,
    rng: np.random.Generator | None = None,
    config_dir: Path | None = None,
    *,
    desc: RobotDescriptor | None = None,
    scene: SceneTask | None = None,
) -> Controller:
    """Build the registered controller for ``(robot_model, task_type)``.

    ``params`` is the sampler parameter dict (validated by
    :meth:`ControllerParams.from_sampled`; physical keys are ignored) or a ready
    :class:`ControllerParams`. ``rng`` may be bound here or passed to ``reset``. ``desc``
    replaces the descriptor loaded for ``robot_model`` (a scenario episode's in-memory
    descriptor, whose ``robot_model`` must match) and ``scene`` carries a scenario episode's scene
    facts (required by the scene-place and push programs).

    Raises:
        KeyError: no controller for the pair (message lists the registered pairs); with an ER plan
            in ``params`` the ``er_planned`` pairs.
        ValueError: invalid / unknown parameters.
    """
    # an ER plan in the parameters selects ``er_planned`` (A-22); the pair is checked before the
    # parameters are validated, as for every scripted controller
    planned = (
        params.er_plan is not None
        if isinstance(params, ControllerParams)
        else params.get("er_plan") is not None
    )
    entry = (_ER_PLANNED if planned else _REGISTRY).get((robot_model, task_type))
    if entry is None:
        pairs = list_er_planned_controllers() if planned else list_controllers()
        known = ", ".join(f"{r}/{t}" for r, t in pairs)
        kind = "er_planned controller" if planned else "controller"
        raise KeyError(f"no {kind} for {robot_model}/{task_type}; registered: {known}")
    parsed = (
        params if isinstance(params, ControllerParams) else ControllerParams.from_sampled(params)
    )
    if desc is None:
        desc = load_robot_descriptor(robot_model)
    elif desc.robot_model != robot_model:
        raise ValueError(f"descriptor is for {desc.robot_model!r}, not {robot_model!r}")
    cfg = load_controller_config(entry.config_file, config_dir)
    if scene is None:
        return entry.cls(desc, cfg, parsed, rng)
    return entry.cls(desc, cfg, parsed, rng, scene=scene)


register_controller("franka_panda", "pick_and_place", PickPlaceController, "franka.yaml")
register_controller(
    "franka_panda", "lift_and_hold_with_disturbance", LiftHoldController, "franka.yaml"
)
register_controller("ur5e_2f85", "pick_and_place", PickPlaceController, "ur5e_2f85.yaml")
register_controller(
    "ur5e_2f85", "lift_and_hold_with_disturbance", LiftHoldController, "ur5e_2f85.yaml"
)

_SCENARIO_CONTROLLERS: tuple[tuple[str, type[ProgramController]], ...] = (
    ("cluttered_pick", ClutteredPickController),
    ("bin_place", BinPlaceController),
    ("shelf_place", ShelfPlaceController),
    ("stack", StackController),
    ("push_slide", PushSlideController),
)
for _robot, _config in (("franka_panda", "franka.yaml"), ("ur5e_2f85", "ur5e_2f85.yaml")):
    for _task, _cls in _SCENARIO_CONTROLLERS:
        register_controller(_robot, _task, _cls, _config)

_ER_PLANNED_CONTROLLERS: tuple[tuple[str, type[ProgramController]], ...] = (
    ("bin_place", ERPlannedBinPlace),
    ("shelf_place", ERPlannedShelfPlace),
    ("stack", ERPlannedStack),
    ("cluttered_pick", ERPlannedClutteredPick),
)
for _robot, _config in (("franka_panda", "franka.yaml"), ("ur5e_2f85", "ur5e_2f85.yaml")):
    for _task, _cls in _ER_PLANNED_CONTROLLERS:
        _ER_PLANNED[(_robot, _task)] = _Entry(_cls, _config)
