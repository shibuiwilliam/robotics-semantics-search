"""Controller registry: ``make_controller(robot_model, task_type, params, rng)``.

Entries map ``(robot_model, task_type)`` to a controller class and a per-robot config file in
``configs/sim/controllers/``. A new embodiment (P1-07b) registers its entries; the state
machines themselves stay robot-agnostic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robosearch.sim.controllers.base import Controller, ControllerParams
from robosearch.sim.controllers.config import ControllerConfig, load_controller_config
from robosearch.sim.controllers.fsm import ProgramController
from robosearch.sim.controllers.lift_hold import LiftHoldController
from robosearch.sim.controllers.pick_place import PickPlaceController
from robosearch.sim.robot_descriptor import load_robot_descriptor

__all__ = [
    "controller_config_for",
    "list_controllers",
    "make_controller",
    "register_controller",
]


@dataclass(frozen=True)
class _Entry:
    cls: type[ProgramController]
    config_file: str


_REGISTRY: dict[tuple[str, str], _Entry] = {}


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
) -> Controller:
    """Build the registered controller for ``(robot_model, task_type)``.

    ``params`` is the sampler parameter dict (validated by
    :meth:`ControllerParams.from_sampled`; physical keys are ignored) or a ready
    :class:`ControllerParams`. ``rng`` may be bound here or passed to ``reset``.

    Raises:
        KeyError: no controller for the pair (message lists the registered pairs).
        ValueError: invalid / unknown parameters.
    """
    entry = _REGISTRY.get((robot_model, task_type))
    if entry is None:
        known = ", ".join(f"{r}/{t}" for r, t in list_controllers())
        raise KeyError(f"no controller for {robot_model}/{task_type}; registered: {known}")
    parsed = (
        params if isinstance(params, ControllerParams) else ControllerParams.from_sampled(params)
    )
    desc = load_robot_descriptor(robot_model)
    cfg = load_controller_config(entry.config_file, config_dir)
    return entry.cls(desc, cfg, parsed, rng)


register_controller("franka_panda", "pick_and_place", PickPlaceController, "franka.yaml")
register_controller(
    "franka_panda", "lift_and_hold_with_disturbance", LiftHoldController, "franka.yaml"
)
register_controller("ur5e_2f85", "pick_and_place", PickPlaceController, "ur5e_2f85.yaml")
register_controller(
    "ur5e_2f85", "lift_and_hold_with_disturbance", LiftHoldController, "ur5e_2f85.yaml"
)
