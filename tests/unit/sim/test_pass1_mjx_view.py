"""Host rules of the MJX view that need no ``jax``: the warning counters (ADR-0018).

``mj_step`` flags a NaN or a magnitude above ``mjMAXVAL`` (``BADQPOS`` / ``BADQVEL`` /
``BADQACC``) and the shared Pass 1 loop declares divergence from those counters. MJX has none, so
the view writer raises them by rule. Each case here is compared with what CPU ``mj_step`` flags
for the same state; the writer is fed arrays built from CPU data (the real MJX path is in
``tests/sim_smoke/test_pass1_mjx.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from robosearch.sim import import_mujoco
from robosearch.sim._mjx.view import HostArrays, HostViewWriter
from robosearch.sim.mjcf_builder import SceneParams, build_scene, load_model
from robosearch.sim.pass1_mjx import HOST_COMPUTED
from robosearch.sim.robot_descriptor import load_robot_descriptor

mj: Any = import_mujoco()

pytestmark = pytest.mark.unit

DESC = load_robot_descriptor("franka_panda")
_STATE = (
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
_BAD = {
    int(mj.mjtWarning.mjWARN_BADQPOS): "qpos",
    int(mj.mjtWarning.mjWARN_BADQVEL): "qvel",
    int(mj.mjtWarning.mjWARN_BADQACC): "qacc",
}


@pytest.fixture(scope="module")
def model() -> Any:
    return load_model(build_scene("franka_panda", SceneParams(object_shape="box")))


def _home(model: Any) -> Any:
    data = mj.MjData(model)
    key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, DESC.home_keyframe))
    mj.mj_resetDataKeyframe(model, data, key)
    mj.mj_forward(model, data)
    assert data.ncon == 0  # the arrays below describe a state without contacts
    return data


def _arrays(model: Any, data: Any) -> HostArrays:
    """The MJX-shaped host arrays of a contact-free CPU state."""
    nv = int(model.nv)
    state = {name: np.array(getattr(data, name), dtype=np.float32) for name in _STATE}
    empty = np.zeros(0, dtype=np.float32)
    contact: dict[str, Any] = {
        name: np.zeros((0, width) if width else (0,), dtype=np.float32)
        for name, width in (
            ("dist", 0),
            ("pos", 3),
            ("frame", 9),
            ("includemargin", 0),
            ("friction", 5),
            ("solref", 2),
            ("solreffriction", 2),
            ("solimp", 5),
        )
    }
    contact.update(
        dim=np.zeros(0, np.int32),
        geom=np.zeros((0, 2), np.int32),
        efc_address=np.zeros(0, np.int32),
    )
    efc: dict[str, Any] = {
        name: empty for name in ("force", "type", "pos", "margin", "D", "aref", "frictionloss")
    }
    efc["J"] = np.zeros((0, nv), dtype=np.float32)
    return HostArrays(state=state, contact=contact, efc=efc, n_rows=(0, 0, 0), solver_niter=1)


def _flags(data: Any) -> set[str]:
    return {name for index, name in _BAD.items() if int(data.warning[index].number) > 0}


def _written(model: Any, mutate: Callable[[Any], None], *, stepped: bool = True) -> Any:
    """The view after writing the step that starts at the mutated home state."""
    start = _home(model)
    mutate(start)
    qpos, qvel = np.array(start.qpos), np.array(start.qvel)
    mj.mj_forward(model, start)  # the derived quantities of the step (qacc among them)
    view = mj.MjData(model)
    writer = HostViewWriter(model, view, None)
    writer.write(
        _arrays(model, start),
        time_sec=0.002,
        qvel_before=qvel,
        qpos_before=qpos if stepped else None,
    )
    return view


def _cpu(model: Any, mutate: Callable[[Any], None]) -> Any:
    data = _home(model)
    mutate(data)
    mj.mj_step(model, data)
    return data


def _box_dof(model: Any) -> int:
    return int(model.jnt_dofadr[model.joint(DESC.objects["box"].joint).id])


def _box_qpos(model: Any) -> int:
    return int(model.jnt_qposadr[model.joint(DESC.objects["box"].joint).id])


def _huge_qpos_and_qvel(model: Any, data: Any) -> None:
    data.qpos[_box_qpos(model)] = 1e11
    data.qvel[_box_dof(model)] = 1e11


CASES: dict[str, tuple[Callable[[Any, Any], None], set[str]]] = {
    "clean": (lambda m, d: None, set()),
    "huge-qvel": (lambda m, d: d.qvel.__setitem__(_box_dof(m), 1e11), {"qvel"}),
    "negative-qvel": (lambda m, d: d.qvel.__setitem__(_box_dof(m), -1e11), {"qvel"}),
    "infinite-qvel": (lambda m, d: d.qvel.__setitem__(_box_dof(m), np.inf), {"qvel"}),
    "at-the-limit": (lambda m, d: d.qvel.__setitem__(_box_dof(m), 1e10), set()),
    "huge-qpos": (lambda m, d: d.qpos.__setitem__(_box_qpos(m), 1e11), {"qpos"}),
    "qpos-and-qvel": (_huge_qpos_and_qvel, {"qpos"}),  # mj_step resets at the first failure
    "nan-qpos": (lambda m, d: d.qpos.__setitem__(_box_qpos(m), np.nan), {"qpos"}),
    "nan-qvel": (lambda m, d: d.qvel.__setitem__(_box_dof(m), np.nan), {"qvel"}),
    "nan-force": (
        lambda m, d: d.xfrc_applied.__setitem__(
            (int(m.body(DESC.objects["box"].body).id), 0), np.nan
        ),
        {"qacc"},
    ),
    "huge-force": (
        lambda m, d: d.xfrc_applied.__setitem__(
            (int(m.body(DESC.objects["box"].body).id), 0), 1e13
        ),
        {"qacc"},
    ),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_view_raises_the_warnings_mj_step_raises(model: Any, case: str) -> None:
    change, expected = CASES[case]

    def mutate(data: Any) -> None:
        change(model, data)

    cpu = _cpu(model, mutate)
    view = _written(model, mutate)
    assert _flags(cpu) == expected  # the premise: this is what the reference does
    assert _flags(view) == expected


def test_a_forward_evaluation_raises_no_warning(model: Any) -> None:
    """Row 0: ``mj_forward`` checks nothing, so neither does the view of a forward."""
    view = _written(model, lambda d: d.qvel.__setitem__(_box_dof(model), 1e11), stepped=False)
    assert _flags(view) == set()


def test_the_next_clean_step_clears_the_counters(model: Any) -> None:
    start = _home(model)
    view = mj.MjData(model)
    writer = HostViewWriter(model, view, None)
    arrays = _arrays(model, start)
    huge = np.array(start.qvel)
    huge[0] = 1e11
    writer.write(arrays, time_sec=0.002, qvel_before=huge, qpos_before=np.array(start.qpos))
    assert _flags(view) == {"qvel"}
    writer.write(
        arrays,
        time_sec=0.004,
        qvel_before=np.array(start.qvel),
        qpos_before=np.array(start.qpos),
    )
    assert _flags(view) == set()


def test_the_warning_rule_is_declared_in_the_provenance() -> None:
    assert "warning" in HOST_COMPUTED
