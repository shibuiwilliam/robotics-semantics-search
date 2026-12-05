"""One MJX episode: engine state in ``mjx.Data``, host view in ``mujoco.MjData`` (ADR-0018).

float32, one episode at a time. The engine owns the state: of the view only the
:data:`~robosearch.sim.base.ENGINE_INPUT_FIELDS` are read back before a step. The clock is a
host float64 accumulated by one timestep per step, exactly as ``mj_step`` accumulates it (the
float32 ``mjx.Data.time`` drifts and is never used). Row 0 is ``mjx.forward`` of the initial
state. L2 (``sim``).
"""

from __future__ import annotations

from types import TracebackType
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from robosearch.sim import import_mujoco
from robosearch.sim._mjx.runtime import MjxRuntime
from robosearch.sim._mjx.view import HostArrays, HostViewWriter
from robosearch.sim.base import ENGINE_INPUT_FIELDS

__all__ = ["MjxEpisodeEngine", "fetch_arrays"]

mj: Any = import_mujoco()

_PUBLIC: tuple[str, ...] = (
    "qpos",
    "qvel",
    "qacc",
    "act",
    "ctrl",
    "xfrc_applied",
    "mocap_pos",
    "mocap_quat",
    "actuator_force",
    "sensordata",
    "xpos",
    "xipos",
    "xmat",
    "geom_xpos",
    "geom_xmat",
    "site_xpos",
    "site_xmat",
    "subtree_com",
    "cvel",
    "cdof",
)
_CONTACT: tuple[str, ...] = (
    "dist",
    "pos",
    "frame",
    "includemargin",
    "friction",
    "solref",
    "solreffriction",
    "solimp",
    "dim",
    "geom",
    "efc_address",
)
_EFC: tuple[str, ...] = ("J", "force", "type", "pos", "margin", "D", "aref", "frictionloss")


def fetch_arrays(runtime: MjxRuntime, data: Any) -> HostArrays:
    """Host copies of everything the view is written from (one device transfer)."""
    impl = data._impl
    tree = (
        {name: getattr(data, name) for name in _PUBLIC},
        {name: getattr(impl.contact, name) for name in _CONTACT},
        {name: getattr(impl, f"efc_{name}") for name in _EFC},
        impl.solver_niter,
    )
    state, contact, efc, niter = runtime.jax.device_get(tree)
    return HostArrays(
        state={k: np.asarray(v) for k, v in state.items()},
        contact={k: np.asarray(v) for k, v in contact.items()},
        efc={k: np.asarray(v) for k, v in efc.items()},
        n_rows=(int(impl.ne), int(impl.nf), int(impl.nl)),
        solver_niter=int(np.asarray(niter)),
    )


class MjxEpisodeEngine:
    """The state of one episode on MJX. Not thread-safe. Context-managed."""

    def __init__(
        self, runtime: MjxRuntime, model: Any, mjx_model: Any, rangefinder: str | None
    ) -> None:
        self._runtime = runtime
        self._model: Any = model
        self._mjx_model: Any = mjx_model
        self._view: Any = mj.MjData(model)
        self._writer = HostViewWriter(model, self._view, rangefinder)
        self._data: Any = None  # mjx.Data once reset
        self._time_sec = 0.0
        self._closed = False

    @property
    def view(self) -> Any:
        """The host ``MjData`` view (the same object for the whole episode)."""
        return self._view

    @property
    def state(self) -> Any:
        """The current ``mjx.Data`` (immutable); ``None`` before :meth:`reset`."""
        return self._data

    def reset(self, keyframe_id: int | None) -> None:
        """Initial state from the keyframe (or the model default), then ``mjx.forward``."""
        self._require_open()
        model, view = self._model, self._view
        if keyframe_id is None:
            mj.mj_resetData(model, view)
        else:
            mj.mj_resetDataKeyframe(model, view, keyframe_id)
        self.set_state(view)

    def set_state(self, source: Any) -> None:
        """Take the state of the ``MjData`` ``source`` and evaluate it with ``mjx.forward``.

        :meth:`reset` uses it for the initial state; the differential tests use it to compare
        both engines at one state. Writes the view like a step does.
        """
        self._require_open()
        runtime = self._runtime
        data = runtime.mjx.put_data(self._model, source)
        self._time_sec = float(source.time)
        qvel = np.array(data.qvel, dtype=np.float64)  # the velocity the engine evaluates at
        self._data = runtime.forward(self._mjx_model, data)
        self._refresh(qvel)

    def step(self) -> None:
        """One timestep from the view's inputs; rewrites the view."""
        self._require_open()
        if self._data is None:
            raise RuntimeError("step() called before reset()")
        runtime = self._runtime
        inputs: dict[str, Any] = {}
        for name in ENGINE_INPUT_FIELDS:
            # an explicit float32 copy: nothing keeps a view of the host arrays
            value: NDArray[np.float32] = np.array(getattr(self._view, name), dtype=np.float32)
            inputs[name] = runtime.jnp.asarray(value)
        before = self._data.replace(**inputs)
        qpos = np.array(before.qpos, dtype=np.float64)  # the state the step starts from
        qvel = np.array(before.qvel, dtype=np.float64)  # the derived quantities' velocity
        self._data = runtime.step(self._mjx_model, before)
        self._time_sec += float(self._model.opt.timestep)
        self._refresh(qvel, qpos_before=qpos)

    def _refresh(
        self,
        qvel_before: NDArray[np.float64],
        *,
        qpos_before: NDArray[np.float64] | None = None,
    ) -> None:
        self._writer.write(
            fetch_arrays(self._runtime, self._data),
            time_sec=self._time_sec,
            qvel_before=qvel_before,
            qpos_before=qpos_before,
        )

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("the episode engine is closed")

    def close(self) -> None:
        """Drop the device state; the view stays readable. Idempotent."""
        self._closed = True
        self._data = None
        self._mjx_model = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
