"""Scene build and the whole scripted controller of one attempt (worker side; imports ``mujoco``).

The scene is built exactly as Pass 1 builds a scenario episode (``compile_job_scene`` on a one-entry
scenario corpus), the controller is the scenario's own scripted controller with the four knobs of
the attempt written over the scene's values, and the loop is the production loop of
``_pass1.episode._step_loop`` (reference MuJoCo engine, keyframe reset, ``controller.reset`` from
``np.random.default_rng(episode_seed)``, divergence and engine-reset checks). Everything the knobs
do not touch (control noise, waypoint jitter, the disturbance, the layout, the servo scales) comes
from the scene and its seed, so an attempt is a pure function of ``(scene, knobs)``.

Every row of ``mjData`` is copied into preallocated buffers (invariant 3); rows are the state at
``data.time`` (the sync key, invariant 2), row 0 being the initial state. A row that is not finite
is never stored, so every frame is rendered from a finite state.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAttemptOutcome
from robosearch.sim import import_mujoco
from robosearch.sim._attempt.spec import KNOB_ORDER, AttemptInputError, AttemptScene
from robosearch.sim._engine.reference import MujocoEngine
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim._pass1.episode import EpisodeJob, compile_job_scene
from robosearch.sim.camera import TelemetryState
from robosearch.sim.controllers import ControllerParams, Outcome, diverged, make_controller
from robosearch.sim.scenario import ScenarioMixEntry

__all__ = ["InitialScene", "Rollout", "initial_scene", "run_rollout", "scene_config"]

mj: Any = import_mujoco()

_ENGINE_WARNINGS: Final[tuple[str, ...]] = ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC")
_SCENARIO_SPEC: Final[str] = "configs/sim/scenarios/{task_type}.yaml"
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Rollout:
    """One finished attempt: the stored rows, the compiled model and the sealed-to-be outcome.

    ``outcome`` goes to the sealed file only; nothing derived from it may reach a frame file or a
    message to the parent.
    """

    model: Any  # compiled mujoco.MjModel (the renderer needs it)
    state: TelemetryState
    outcome: ERAttemptOutcome
    mjcf_sha256: str


@dataclass(frozen=True)
class InitialScene:
    """A scene before any motion: the compiled model and its one stored row (``t = 0``)."""

    model: Any  # compiled mujoco.MjModel
    state: TelemetryState  # one row: the keyframe-reset state, identical to row 0 of any attempt
    mjcf_sha256: str


def scene_config(scene: AttemptScene) -> Pass1Config:
    """The one-entry scenario corpus whose Pass 1 scene is ``scene`` (``n_episodes = 1``).

    Raises:
        AttemptInputError: the scene is not a scenario of this checkout or the robot is unknown.
    """
    try:
        return Pass1Config(
            robot_models=(scene.robot_model,),
            scenario_mix=(
                ScenarioMixEntry(
                    spec=Path(_SCENARIO_SPEC.format(task_type=scene.task_type)), n_episodes=1
                ),
            ),
            n_episodes=1,
            run_seed=0,
        )
    except ValueError as exc:
        raise AttemptInputError(f"invalid scene: {type(exc).__name__}") from None


def _engine_reset(data: Any, warning_ids: tuple[int, ...], previous_time: float) -> bool:
    """MuJoCo reset the state after NaN / huge values (see ``_pass1.episode``)."""
    if not float(data.time) > previous_time:
        return True
    return any(int(data.warning[w].number) > 0 for w in warning_ids)


def _knob_dict(knobs: tuple[float, float, float, float] | None) -> dict[str, float]:
    if knobs is None:
        return {}
    given = {name: float(value) for name, value in zip(KNOB_ORDER, knobs, strict=True)}
    try:  # the single source of the bounds is the controller's own model
        ControllerParams.model_validate(given)
    except ValueError as exc:
        raise AttemptInputError(f"invalid knobs: {type(exc).__name__}") from None
    return given


def _compile(scene: AttemptScene, config: Pass1Config) -> Any:
    """The compiled scene exactly as Pass 1 builds it (``compile_job_scene``)."""
    job = EpisodeJob(
        index=0, episode_id="attempt", seed=scene.episode_seed, params=dict(scene.params)
    )
    try:
        return compile_job_scene(job, config)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise AttemptInputError(f"invalid scene: {type(exc).__name__}") from None


def initial_scene(scene: AttemptScene) -> InitialScene:
    """Build ``scene`` as an attempt does and return its state at ``t = 0``: no controller, no
    step, no rollout. The row is the one :func:`run_rollout` stores as row 0 (engine reset to the
    home keyframe), copied (invariant 3).

    Raises:
        AttemptInputError: the scene cannot be resolved or built, or its state is not finite.
    """
    config = scene_config(scene)
    compiled = _compile(scene, config)
    model, desc = compiled.model, compiled.desc
    nmocap = int(model.nmocap)
    with MujocoEngine().open_episode(model) as episode:
        key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, desc.home_keyframe))
        episode.reset(key if key >= 0 else None)
        data = episode.view
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            raise AttemptInputError("invalid scene: non-finite initial state")
        state = TelemetryState.from_arrays(
            np.array([float(data.time)], dtype=np.float64),
            qpos=np.array(data.qpos, dtype=np.float64, copy=True)[None, :],
            qvel=np.array(data.qvel, dtype=np.float64, copy=True)[None, :],
            ctrl=np.array(data.ctrl, dtype=np.float64, copy=True)[None, :],
            act=np.array(data.act, dtype=np.float64, copy=True)[None, :],
            mocap_pos=np.array(data.mocap_pos, dtype=np.float64, copy=True)[None]
            if nmocap
            else None,
            mocap_quat=(
                np.array(data.mocap_quat, dtype=np.float64, copy=True)[None] if nmocap else None
            ),
            timestep_sec=float(model.opt.timestep),
        )
    return InitialScene(model=model, state=state, mjcf_sha256=compiled.built.mjcf_sha256)


def run_rollout(scene: AttemptScene, knobs: tuple[float, float, float, float] | None) -> Rollout:
    """Run the whole scripted controller of ``scene`` with ``knobs`` (``None``: the scene's own).

    Deterministic: the same ``(scene, knobs)`` gives identical rows and outcome on one platform.
    Physics only; no renderer is created here.

    Raises:
        AttemptInputError: invalid knobs (outside the ``ControllerParams`` bounds), a scene that
            cannot be resolved or built, or one without a registered controller.
    """
    overrides = _knob_dict(knobs)
    config = scene_config(scene)
    compiled = _compile(scene, config)
    scenario = compiled.scenario
    if scenario is None:  # unreachable: scene_config always builds a scenario corpus
        raise AttemptInputError("invalid scene: not a scenario")
    model, desc = compiled.model, compiled.desc
    params: dict[str, Any] = {**scenario.resolved.params, **overrides}
    try:
        controller = make_controller(
            scene.robot_model,
            scene.task_type,
            params,
            desc=desc,
            scene=scenario.scene_task(),
        )
    except (ValueError, KeyError) as exc:
        raise AttemptInputError(f"invalid scene: {type(exc).__name__}") from None

    dt = float(model.opt.timestep)
    n_steps = max(1, round(controller.duration_sec / dt))
    n_rows = n_steps + 1
    nmocap = int(model.nmocap)
    time_sec: F64 = np.zeros(n_rows, dtype=np.float64)
    qpos: F64 = np.zeros((n_rows, int(model.nq)), dtype=np.float64)
    qvel: F64 = np.zeros((n_rows, int(model.nv)), dtype=np.float64)
    ctrl: F64 = np.zeros((n_rows, int(model.nu)), dtype=np.float64)
    act: F64 = np.zeros((n_rows, int(model.na)), dtype=np.float64)
    mocap_pos: F64 | None = np.zeros((n_rows, nmocap, 3), dtype=np.float64) if nmocap else None
    mocap_quat: F64 | None = np.zeros((n_rows, nmocap, 4), dtype=np.float64) if nmocap else None

    def store(i: int, data: Any) -> bool:
        """Copy row ``i`` (invariant 3); ``False`` (nothing stored) when it is not finite."""
        if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
            return False
        time_sec[i] = data.time
        qpos[i] = data.qpos
        qvel[i] = data.qvel
        ctrl[i] = data.ctrl
        act[i] = data.act
        if mocap_pos is not None and mocap_quat is not None:
            mocap_pos[i] = data.mocap_pos
            mocap_quat[i] = data.mocap_quat
        return True

    rng = np.random.default_rng(scene.episode_seed)
    warning_ids = tuple(int(getattr(mj.mjtWarning, name)) for name in _ENGINE_WARNINGS)
    rows = 1
    did_diverge = False
    with MujocoEngine().open_episode(model) as episode:
        key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, desc.home_keyframe))
        episode.reset(key if key >= 0 else None)
        data = episode.view
        store(0, data)  # row 0: the initial state, before any control or step
        controller.reset(model, data, rng)
        previous_time = 0.0
        for i in range(n_steps):  # the single permitted Python loop over physics steps
            controller.control(model, data)
            episode.step()
            reset = _engine_reset(data, warning_ids, previous_time)
            if reset and i > 0:
                did_diverge = True
                break
            if not store(i + 1, data):
                did_diverge = True
                break
            rows = i + 2
            previous_time = float(data.time)
            if reset or diverged(data, config.max_penetration_m):
                did_diverge = True
                break
        verdict: Outcome | None = None if did_diverge else controller.outcome()

    duration = max(float(time_sec[rows - 1]), dt)
    outcome = ERAttemptOutcome(
        task_success=verdict is not None and verdict.task_success,
        failure_mode=FailureMode.divergence if verdict is None else verdict.failure_mode,
        duration_sec=duration,
    )
    state = TelemetryState.from_arrays(
        time_sec[:rows].copy(),
        qpos=qpos[:rows].copy(),
        qvel=qvel[:rows].copy(),
        ctrl=ctrl[:rows].copy(),
        act=act[:rows].copy(),
        mocap_pos=None if mocap_pos is None else mocap_pos[:rows].copy(),
        mocap_quat=None if mocap_quat is None else mocap_quat[:rows].copy(),
        timestep_sec=dt,
    )
    return Rollout(
        model=model, state=state, outcome=outcome, mjcf_sha256=compiled.built.mjcf_sha256
    )
