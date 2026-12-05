"""The MJX host view: a real ``mujoco.MjData`` written explicitly from MJX arrays (ADR-0018).

The shared Pass 1 code reads :data:`robosearch.sim.base.CONSUMED_VIEW_FIELDS`; every one of them
is copied from the MJX result or computed by a host rule here. ``mjx.get_data_into`` is not used:
it leaves ``efc_vel`` and ``contact.exclude`` unset, and also ``contact.adhesion``, which
MuJoCo 4.0.1 ``mj_contactForce`` subtracts from the normal force.

Host rules:

* **contacts**: the MJX contact buffer is padded and static; the view keeps the contacts with
  ``dist <= 0`` (and any with a NaN distance, so that NaN is never dropped), ``exclude = 0``.
  Margin and gap are refused by ``support``, so these are the contacts that have constraint rows.
  Contact fields MJX has no value for are set to MuJoCo's neutral values.
* **constraint rows**: the active rows only (non-contact rows with a non-zero Jacobian, and all
  rows of the kept contacts), in MJX order; ``contact.efc_address`` is remapped onto them.
* ``efc_vel = efc_J @ qvel`` with the ``qvel`` at the START of the step (host computed).
* ``time``: the caller's float64 clock (host computed).
* the rangefinder sensor: ``mj_ray`` from the view poses, excluding the site's body (host
  computed; ``mjx.ray`` hits another geom).
* ``nisland = 0``, ``solver_niter[0]`` = MJX's iteration count (MJX has no islands).
* warning counters (host computed): MJX has none and never resets a bad state, so after a step
  the writer raises what ``mj_step`` would have raised for it: ``BADQPOS``, else ``BADQVEL`` (the
  state at the start of the step), else ``BADQACC`` (the step's acceleration), when a value is
  bad by MuJoCo's definition (``mju_isBad``: NaN, or a magnitude above ``mjMAXVAL``). NaN counts
  because in float32 an absurd but finite force overflows to a NaN acceleration where the
  reference sees a huge one. Only the first check that fails is raised, because ``mj_step``
  resets the state there and the later ones then pass. The shared loop reads the counters as
  ``engine_reset`` at the same step as on the reference. All other counters, and all of them
  after a forward evaluation, are 0.

Every contact and constraint array that a re-allocation of the arena provides is written (from
MJX, or 0 / NaN where there is no value), so nothing of the new memory stays uninitialised. The
other arena arrays (islands, ``iefc_*``, solver matrices) are not allocated by that call and are
never touched. World frame throughout; SI units.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.sim import import_mujoco

__all__ = ["HostArrays", "HostViewWriter"]

mj: Any = import_mujoco()
# MjData has no public way to size its contact / constraint arena; mjx.get_data_into uses this.
_functions: Any = importlib.import_module("mujoco._functions")

type Array = NDArray[Any]

_UNSET_INDEX_FIELDS: Final[tuple[str, ...]] = ("flex", "elem", "vert")
"""``MjContact`` index fields whose neutral value for a geom-geom contact is -1."""
_EFC_FROM_MJX: Final[tuple[str, ...]] = ("type", "pos", "margin", "D", "aref", "frictionloss")
"""``efc_<name>`` arrays copied from the MJX rows (besides ``J``, ``force`` and ``vel``)."""
_EFC_UNSET_FLOAT: Final[tuple[str, ...]] = ("efc_diagA", "efc_KBIP", "efc_R", "efc_b")
_EFC_UNSET_INT: Final[tuple[str, ...]] = (
    "efc_id",
    "efc_state",
    "efc_J_rownnz",
    "efc_J_rowadr",
    "efc_J_rowsuper",
    "efc_J_colind",
)
_COPIED: Final[tuple[str, ...]] = (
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
    "geom_xpos",
    "site_xpos",
    "subtree_com",
    "cvel",
    "cdof",
)


@dataclass(frozen=True)
class HostArrays:
    """Host (numpy) copies of one MJX result. Names follow ``mjx.Data`` / ``Contact``."""

    state: dict[str, Array]  # every name of _COPIED plus xmat, geom_xmat, site_xmat (n, 3, 3)
    contact: dict[str, Array]  # padded: dist, pos, frame (n,3,3), includemargin, friction,
    #                            solref, solreffriction, solimp, dim, geom (n,2), efc_address
    efc: dict[str, Array]  # padded: J (nefc, nv), force, type, pos, margin, D, aref,
    #                        frictionloss
    n_rows: tuple[int, int, int]  # static (ne, nf, nl) of the MJX constraint layout
    solver_niter: int


class HostViewWriter:
    """Writes :class:`HostArrays` into one ``MjData`` of ``model``. Not thread-safe."""

    def __init__(self, model: Any, view: Any, rangefinder: str | None) -> None:
        """``rangefinder`` is the name of the host-computed rangefinder sensor, if the model
        has it."""
        self._model: Any = model
        self._view: Any = view
        self._ray: tuple[int, int, int] | None = None  # (sensordata address, site, body)
        if rangefinder is not None:
            sensor = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_SENSOR, rangefinder))
            if sensor >= 0:
                site = int(model.sensor_objid[sensor])
                self._ray = (int(model.sensor_adr[sensor]), site, int(model.site_bodyid[site]))
        self._contact_names = _array_attributes(view.contact)

    def write(
        self,
        arrays: HostArrays,
        *,
        time_sec: float,
        qvel_before: Array,
        qpos_before: Array | None = None,
    ) -> None:
        """Refresh the view: derived quantities of the step's start, state after the step.

        ``qvel_before`` (float64, ``(nv,)``) is the velocity the derived quantities were
        evaluated at; ``time_sec`` the float64 clock of the state. ``qpos_before`` (``(nq,)``)
        is the position at the start of the step, ``None`` for a forward evaluation (no step:
        like ``mj_forward``, nothing is checked).
        """
        view = self._view
        for name in _COPIED:
            getattr(view, name)[...] = arrays.state[name]
        for name in ("xmat", "geom_xmat", "site_xmat"):
            target = getattr(view, name)
            target[...] = arrays.state[name].reshape(target.shape)
        view.time = time_sec
        self._write_constraints(arrays, qvel_before)
        view.nisland = 0
        view.solver_niter[:] = 0
        view.solver_niter[0] = arrays.solver_niter
        for warning in range(int(mj.mjtWarning.mjNWARNING)):
            view.warning[warning].number = 0
            view.warning[warning].lastinfo = 0
        if qpos_before is not None:
            self._raise_bad_state_warning(qpos_before, qvel_before, view.qacc)
        self._write_rangefinder()

    def _raise_bad_state_warning(self, qpos: Array, qvel: Array, qacc: Array) -> None:
        """The counter ``mj_step`` would raise for this step (module docs), if any."""
        checks = (
            ("mjWARN_BADQPOS", qpos),
            ("mjWARN_BADQVEL", qvel),
            ("mjWARN_BADQACC", qacc),
        )
        for name, values in checks:
            bad = np.flatnonzero(~(np.abs(values) <= mj.mjMAXVAL))  # NaN is bad too
            if bad.size:
                warning = self._view.warning[int(getattr(mj.mjtWarning, name))]
                warning.number = 1
                warning.lastinfo = int(bad[0])
                break

    def _write_constraints(self, arrays: HostArrays, qvel_before: Array) -> None:
        view, contact, efc = self._view, arrays.contact, arrays.efc
        nv = int(self._model.nv)
        # --- which padded contacts and rows are active
        active = np.flatnonzero(~(contact["dist"] > 0.0))
        jacobian = efc["J"]  # shape: (nefc_padded, nv)
        ne, nf, nl = arrays.n_rows
        first_contact_row = ne + nf + nl
        keep = np.any(jacobian != 0.0, axis=1)
        keep[first_contact_row:] = False
        address = contact["efc_address"][active].astype(np.intp)
        dims = contact["dim"][active].astype(np.intp)
        for start, dim in zip(address.tolist(), dims.tolist(), strict=True):
            keep[start : start + dim] = True  # elliptic cone: dim rows per contact
        new_row = np.cumsum(keep) - 1
        ncon, nefc = int(active.size), int(np.count_nonzero(keep))

        if ncon != view.ncon or nefc != view.nefc or nefc * nv != view.nJ:
            _functions._realloc_con_efc(view, ncon=ncon, nefc=nefc, nJ=nefc * nv)

        # --- contacts: neutral values first (nothing of a new arena stays uninitialised)
        target = view.contact
        for name in self._contact_names:
            getattr(target, name)[...] = -1 if name in _UNSET_INDEX_FIELDS else 0
        for name in (
            "dist",
            "pos",
            "includemargin",
            "friction",
            "solref",
            "solreffriction",
            "solimp",
            "dim",
            "geom",
        ):
            getattr(target, name)[...] = contact[name][active]
        target.frame[...] = contact["frame"][active].reshape(ncon, 9)
        target.geom1[...] = contact["geom"][active, 0]
        target.geom2[...] = contact["geom"][active, 1]
        target.efc_address[...] = new_row[address]

        # --- constraint rows
        for name in _EFC_UNSET_FLOAT:
            getattr(view, name)[...] = np.nan
        for name in _EFC_UNSET_INT:
            getattr(view, name)[...] = 0
        view.ne = int(np.count_nonzero(keep[:ne]))
        view.nf = int(np.count_nonzero(keep[ne : ne + nf]))
        view.nl = int(np.count_nonzero(keep[ne + nf : first_contact_row]))
        rows = jacobian[keep].astype(np.float64)
        view.efc_J[...] = rows.reshape(-1)  # dense layout
        view.efc_force[...] = efc["force"][keep]
        view.efc_vel[...] = rows @ qvel_before
        for name in _EFC_FROM_MJX:
            getattr(view, f"efc_{name}")[...] = efc[name][keep]

    def _write_rangefinder(self) -> None:
        if self._ray is None:
            return
        view = self._view
        address, site, body = self._ray
        origin = np.array(view.site_xpos[site], dtype=np.float64)
        axis = np.array(view.site_xmat[site].reshape(3, 3)[:, 2], dtype=np.float64)
        if not (np.isfinite(origin).all() and np.isfinite(axis).all()):
            view.sensordata[address] = np.nan  # a diverged state has no range, not "no hit"
            return
        geom = np.zeros(1, dtype=np.int32)
        view.sensordata[address] = mj.mj_ray(self._model, view, origin, axis, None, 1, body, geom)


def _array_attributes(obj: Any) -> tuple[str, ...]:
    """Names of the public ndarray attributes of ``obj`` (so a new contact field is zeroed)."""
    return tuple(
        name
        for name in dir(obj)
        if not name.startswith("_") and isinstance(getattr(obj, name), np.ndarray)
    )
