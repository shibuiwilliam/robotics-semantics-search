"""Scripted, parameterized controllers (CLAUDE.md 4.2 Pass 1 step 3).

Public surface: :func:`make_controller` (registry), the :class:`Controller` protocol,
:class:`ControllerParams`, :class:`Outcome`, :func:`rollout` (test / tuning loop) and
:func:`diverged`. Importing this package imports ``mujoco`` through
:func:`robosearch.sim.import_mujoco` (GL backend configured first).
"""

from __future__ import annotations

from robosearch.sim.controllers.base import (
    NON_CONTROLLER_KEYS,
    Controller,
    ControllerParams,
    Outcome,
)
from robosearch.sim.controllers.config import ControllerConfig, load_controller_config
from robosearch.sim.controllers.outcomes import diverged
from robosearch.sim.controllers.registry import (
    list_controllers,
    make_controller,
    register_controller,
)
from robosearch.sim.controllers.runner import rollout

__all__ = [
    "NON_CONTROLLER_KEYS",
    "Controller",
    "ControllerConfig",
    "ControllerParams",
    "Outcome",
    "diverged",
    "list_controllers",
    "load_controller_config",
    "make_controller",
    "register_controller",
    "rollout",
]
