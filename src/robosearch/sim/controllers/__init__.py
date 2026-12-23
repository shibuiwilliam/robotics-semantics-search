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
from robosearch.sim.controllers.er_planned import (
    ER_PLANNED_ID,
    ERPlanDigestMismatchError,
    PlanRejected,
    er_planned_policy_id,
    verified_er_plan,
)
from robosearch.sim.controllers.outcomes import diverged
from robosearch.sim.controllers.registry import (
    list_controllers,
    list_er_planned_controllers,
    make_controller,
    register_controller,
)
from robosearch.sim.controllers.runner import rollout

__all__ = [
    "ER_PLANNED_ID",
    "NON_CONTROLLER_KEYS",
    "Controller",
    "ControllerConfig",
    "ControllerParams",
    "ERPlanDigestMismatchError",
    "Outcome",
    "PlanRejected",
    "diverged",
    "er_planned_policy_id",
    "list_controllers",
    "list_er_planned_controllers",
    "load_controller_config",
    "make_controller",
    "register_controller",
    "rollout",
    "verified_er_plan",
]
