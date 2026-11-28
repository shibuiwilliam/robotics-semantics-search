"""Minimal rollout helper for tests and tuning (Pass 1 owns the production loop).

A plain ``mj_step`` loop (the one permitted Python loop over physics steps, CLAUDE.md 9.1)
that resets a controller, calls ``controller.control`` before every step and hands a callback
the live ``data``. The callback must ``.copy()`` anything it buffers (invariant 3): ``data``
fields are views that the next step overwrites.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from robosearch.sim import import_mujoco
from robosearch.sim.controllers.base import Controller, MjData, MjModel
from robosearch.sim.controllers.outcomes import diverged

mj = import_mujoco()

__all__ = ["rollout"]


def rollout(
    model: MjModel,
    data: MjData,
    controller: Controller,
    rng: np.random.Generator,
    duration_sec: float,
    on_step: Callable[[int, MjData], None] | None = None,
    max_penetration_m: float = 0.1,
) -> int:
    """Run ``controller`` for ``duration_sec`` of sim time; returns the number of steps taken.

    Resets ``data`` to the ``home`` keyframe when the model has one, then ``controller.reset``.
    Stops early (returning the steps done) when the state diverges (NaN or penetration deeper
    than ``max_penetration_m``); the caller can detect this with
    :func:`~robosearch.sim.controllers.outcomes.diverged`. ``on_step(i, data)`` runs after each
    ``mj_step``; copy any array you keep.
    """
    if duration_sec <= 0.0:
        raise ValueError(f"duration_sec must be > 0, got {duration_sec}")
    key = mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, "home")
    if key >= 0:
        mj.mj_resetDataKeyframe(model, data, key)
    else:
        mj.mj_resetData(model, data)
    mj.mj_forward(model, data)
    controller.reset(model, data, rng)
    n_steps = round(duration_sec / float(model.opt.timestep))
    done = 0
    for i in range(n_steps):
        controller.control(model, data)
        mj.mj_step(model, data)
        done = i + 1
        if on_step is not None:
            on_step(i, data)
        if diverged(data, max_penetration_m):
            break
    return done
