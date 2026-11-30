"""Every refusal rule of the MJX backend, one test that fails without it (ADR-0018).

No ``jax``: the rules read a compiled MuJoCo model. What they take from MJX (its known disable
bits, its collision table, ``put_model``) is a stand-in here; the real ones are exercised in
``tests/sim_smoke/test_pass1_mjx.py`` (marker ``mjx``). Models are synthetic MJCF so that every
field a rule looks at has at least one element.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from robosearch.schemas.errors import UnsupportedPhysicsError
from robosearch.sim import import_mujoco, pass1_mjx
from robosearch.sim._mjx import runtime as runtime_mod
from robosearch.sim._mjx import support
from robosearch.sim.base import UnsupportedFeature

mj: Any = import_mujoco()

pytestmark = pytest.mark.unit

OPTION = '<option integrator="implicitfast" cone="elliptic"/>'
RANGEFINDER = '<rangefinder name="wrist_range" site="tip"/>'
BASE = f"""
<mujoco>
  {OPTION}
  <worldbody>
    <camera name="cam" pos="0 0 2" resolution="1 1"/>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="arm" pos="0 0 0.5">
      <joint name="hinge" type="hinge"/>
      <geom name="link" type="sphere" size="0.05"/>
      <site name="tip" pos="0 0 -0.1"/>
    </body>
  </worldbody>
  <contact><pair geom1="floor" geom2="link"/></contact>
  <tendon><fixed name="t"><joint joint="hinge" coef="1"/></fixed></tendon>
  <actuator><motor name="motor" joint="hinge"/></actuator>
  <sensor>
    <accelerometer name="s_acc" site="tip"/>
    <gyro name="s_gyro" site="tip"/>
    <force name="s_force" site="tip"/>
    <torque name="s_torque" site="tip"/>
    <touch name="s_touch" site="tip"/>
    <jointpos name="s_q" joint="hinge"/>
    <jointvel name="s_qd" joint="hinge"/>
    <actuatorfrc name="s_frc" actuator="motor"/>
    <framepos name="s_pos" objtype="site" objname="tip"/>
    <framequat name="s_quat" objtype="site" objname="tip"/>
    {RANGEFINDER}
  </sensor>
</mujoco>
"""

ZERO_FIELDS = (
    "geom_margin",
    "geom_gap",
    "pair_margin",
    "pair_gap",
    "geom_adhesion",
    "pair_adhesion",
    "geom_surfacevel",
    "geom_fluid",
    "actuator_actearly",
    "actuator_delay",
    "actuator_history",
    "actuator_armature",
    "actuator_damping",
    "actuator_dampingpoly",
    "actuator_ctrlspec",
    "jnt_stiffnesspoly",
    "dof_dampingpoly",
    "tendon_stiffnesspoly",
    "tendon_dampingpoly",
    "jnt_springyield",
    "tendon_springyield",
    "sensor_delay",
    "sensor_history",
    "sensor_interval",
)
"""Written out on purpose: parametrizing over the table of the code under test would silently
lose a case together with its rule."""
CONSTANT_FIELDS = {
    "jnt_actuatorid": 0,
    "tendon_actuatorid": 0,
    "actuator_ctrlnum": 2,
    "actuator_outnum": 2,
}


def _model(xml: str = BASE) -> Any:
    return mj.MjModel.from_xml_string(xml)


def _edited(find: str, replace: str) -> Any:
    assert find in BASE
    return _model(BASE.replace(find, replace, 1))


def _runtime(
    *,
    known_disable_bits: Sequence[int] = (),
    pairs: Sequence[tuple[int, int, int]] = (),
    collision_supported: bool = True,
    **mjx: Any,
) -> Any:
    def geom_pairs(_model: Any) -> Iterator[tuple[int, int, int]]:
        return iter(pairs)

    def has_collision_fn(_type_a: int, _type_b: int) -> bool:
        return collision_supported

    driver = SimpleNamespace(geom_pairs=geom_pairs, has_collision_fn=has_collision_fn)
    return cast(
        "Any",
        SimpleNamespace(
            mjx_types=SimpleNamespace(DisableBit=tuple(known_disable_bits)),
            collision_driver=driver,
            mjx=SimpleNamespace(**mjx),
        ),
    )


def _reasons(model: Any, runtime: Any = None) -> list[UnsupportedFeature]:
    return support.static_features(_runtime() if runtime is None else runtime, model)


def _only(model: Any, code: str, needle: str, runtime: Any = None) -> None:
    """``model`` is refused for exactly one reason, the expected one."""
    found = _reasons(model, runtime)
    assert [f.code for f in found] == [code], [str(f) for f in found]
    assert needle in found[0].detail, str(found[0])


def test_the_synthetic_base_model_is_accepted_with_every_verified_sensor() -> None:
    model = _model()
    present = {
        str(mj.mjtSensor(int(kind)).name).removeprefix("mjSENS_").lower()
        for kind in model.sensor_type
    }
    assert present == {*support.VERIFIED_SENSOR_KINDS, "rangefinder"}
    assert len(support.VERIFIED_SENSOR_KINDS) == 10
    assert _reasons(model) == []


# ------------------------------------------------------------------------------ model fields
def test_every_field_rule_is_listed_here_so_that_each_refused_case_exists() -> None:
    zero = [name for name, _ in support._ZERO_FIELDS]  # pyright: ignore[reportPrivateUsage]
    constant = {n: v for n, v, _ in support._CONSTANT_FIELDS}  # pyright: ignore[reportPrivateUsage]
    assert sorted(zero) == sorted(ZERO_FIELDS)
    assert sorted(constant) == sorted(CONSTANT_FIELDS)
    for name, allowed in constant.items():
        assert allowed != CONSTANT_FIELDS[name]


@pytest.mark.parametrize("field", ZERO_FIELDS)
def test_a_nonzero_field_is_refused(field: str) -> None:
    model = _model()
    array = np.asarray(getattr(model, field))
    assert array.size > 0, "the synthetic model must have an element to set"
    getattr(model, field).flat[array.size - 1] = 1
    _only(model, "model", f"{field}:")


@pytest.mark.parametrize("field", sorted(CONSTANT_FIELDS))
def test_a_non_default_field_is_refused(field: str) -> None:
    model = _model()
    assert np.asarray(getattr(model, field)).size > 0
    getattr(model, field)[0] = CONSTANT_FIELDS[field]
    _only(model, "model", f"{field}:")


def test_a_flex_object_is_refused() -> None:
    flex = (
        '<flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" dim="2" '
        'pos="0 0 1" radius="0.01" mass="0.1"/>'
    )
    model = _edited('<geom name="floor"', flex + '<geom name="floor"')
    assert int(model.nflex) == 1
    assert "model: flex objects" in [str(f) for f in _reasons(model)]


def test_an_engine_plugin_is_refused() -> None:
    model = _model(
        '<mujoco><option integrator="implicitfast" cone="elliptic"/>'
        '<extension><plugin plugin="mujoco.pid"><instance name="p"/></plugin></extension>'
        '<worldbody><body><joint name="j"/><geom size="0.1"/></body></worldbody>'
        '<actuator><plugin joint="j" plugin="mujoco.pid" instance="p"/></actuator></mujoco>'
    )
    assert int(model.nplugin) == 1
    assert "model: engine plugins" in [str(f) for f in _reasons(model)]


# ----------------------------------------------------------------------------------- options
@pytest.mark.parametrize("integrator", ["Euler", "RK4", "implicit", "discrete"])
def test_an_unverified_integrator_is_refused(integrator: str) -> None:
    """Only ``implicitfast`` was compared with CPU MuJoCo. Under RK4 the engine's last Jacobian
    belongs to a substage, so the host-computed ``efc_vel`` (slip) would be wrong."""
    model = _edited(OPTION, f'<option integrator="{integrator}" cone="elliptic"/>')
    _only(model, "option", "integrator")


def test_a_pyramidal_cone_is_refused() -> None:
    model = _edited(OPTION, '<option integrator="implicitfast" cone="pyramidal"/>')
    _only(model, "option", "elliptic")


def test_noslip_iterations_are_refused() -> None:
    model = _model()
    model.opt.noslip_iterations = 3
    _only(model, "option", "noslip")


def test_enable_flags_are_refused() -> None:
    model = _model()
    model.opt.enableflags = int(mj.mjtEnableBit.mjENBL_ENERGY)
    _only(model, "option", "enable flags")


def test_a_disable_flag_unknown_to_mjx_is_refused_and_a_known_one_is_not() -> None:
    gravity = int(mj.mjtDisableBit.mjDSBL_GRAVITY)
    midphase = int(mj.mjtDisableBit.mjDSBL_MIDPHASE)
    runtime = _runtime(known_disable_bits=(gravity,))
    model = _model()
    model.opt.disableflags = gravity
    assert _reasons(model, runtime) == []
    model.opt.disableflags = gravity | midphase
    _only(model, "option", f"disable flags {midphase} ", runtime)


def test_a_disabled_actuator_group_is_refused() -> None:
    model = _edited(
        OPTION,
        '<option integrator="implicitfast" cone="elliptic" actuatorgroupdisable="2"/>',
    )
    assert int(model.opt.disableactuator) != 0
    _only(model, "option", "actuator groups")


# ----------------------------------------------------------------------------- contact limits
@pytest.mark.parametrize("name", ["max_contact_points", "max_geom_pairs"])
def test_a_contact_limit_numeric_is_refused_unless_it_is_unlimited(name: str) -> None:
    limited = _edited("</mujoco>", f'<custom><numeric name="{name}" data="4"/></custom></mujoco>')
    _only(limited, "contact_limit", f"{name}=4")
    unlimited = _edited(
        "</mujoco>", f'<custom><numeric name="{name}" data="-1"/></custom></mujoco>'
    )
    assert _reasons(unlimited) == []


# ----------------------------------------------------------------------------------- sensors
def test_an_unverified_sensor_kind_is_refused() -> None:
    model = _edited("<sensor>", '<sensor><velocimeter name="extra" site="tip"/>')
    _only(model, "sensor", "extra: velocimeter")


@pytest.mark.parametrize(
    ("sensor", "name"),
    [
        (f'{RANGEFINDER}<rangefinder name="second_range" site="tip"/>', "second_range"),
        ('<rangefinder name="front_range" site="tip"/>', "front_range"),
        ('<rangefinder name="wrist_range" camera="cam"/>', "wrist_range"),
        ('<rangefinder name="wrist_range" site="tip" data="depth"/>', "wrist_range"),
        ('<rangefinder name="wrist_range" site="tip" data="dist dir"/>', "wrist_range"),
        ('<rangefinder name="wrist_range" site="tip" cutoff="2"/>', "wrist_range"),
    ],
    ids=["second", "other-name", "on-a-camera", "depth", "more-data", "cutoff"],
)
def test_a_rangefinder_outside_the_host_rule_is_refused(sensor: str, name: str) -> None:
    _only(_edited(RANGEFINDER, sensor), "sensor", f"{name}: rangefinder outside the host rule")


# -------------------------------------------------------------------- collisions, put_model
def test_a_pair_without_a_collision_function_is_refused() -> None:
    model = _model()
    floor, link = int(model.geom("floor").id), int(model.geom("link").id)
    pairs = [(floor, link, -1)]
    assert _reasons(model, _runtime(pairs=pairs)) == []
    _only(
        model,
        "collision_pair",
        "plane-sphere: floor vs link",
        _runtime(pairs=pairs, collision_supported=False),
    )


@pytest.mark.parametrize("failing", ["put_model", "make_data"])
def test_what_mjx_itself_does_not_implement_is_refused(failing: str) -> None:
    def refuse(_arg: Any) -> Any:
        raise NotImplementedError("no such thing")

    def accept(_arg: Any) -> str:
        return "mjx-model"

    runtime = _runtime()
    for name in ("put_model", "make_data"):
        setattr(runtime.mjx, name, refuse if name == failing else accept)
    reasons, mjx_model = support.check_model(runtime, _model())
    assert [str(r) for r in reasons] == ["model: MJX: no such thing"] and mjx_model is None


def test_an_accepted_model_is_put_and_a_refused_one_never_reaches_mjx() -> None:
    handed: list[Any] = []

    def put_model(model: Any) -> str:
        handed.append(model)
        return "mjx-model"

    def make_data(_arg: Any) -> None:
        return None

    runtime = _runtime(put_model=put_model, make_data=make_data)
    assert support.check_model(runtime, _model()) == ([], "mjx-model")
    assert len(handed) == 1
    reasons, mjx_model = support.check_model(
        runtime, _edited(OPTION, '<option integrator="RK4" cone="elliptic"/>')
    )
    assert reasons and mjx_model is None and len(handed) == 1


# ----------------------------------------------------------------------- precision and device
def _fake_jax(*, x64: bool = False, backend: str = "cpu", platform: str = "") -> Any:
    device = SimpleNamespace(client=SimpleNamespace(platform_version=platform))
    return SimpleNamespace(
        jax=SimpleNamespace(
            __version__="0",
            config=SimpleNamespace(jax_enable_x64=x64),
            default_backend=lambda: backend,
            devices=lambda: [device],
        )
    )


@pytest.mark.parametrize(
    "jax",
    [
        {"x64": True},
        {"backend": "METAL"},
        {"backend": "tpu"},
        {"backend": "gpu", "platform": "rocm 6.0"},
    ],
    ids=["x64", "metal", "tpu", "rocm"],
)
def test_another_precision_or_device_is_refused(
    monkeypatch: pytest.MonkeyPatch, jax: dict[str, Any]
) -> None:
    monkeypatch.setattr(runtime_mod, "load", lambda: _fake_jax(**jax))
    with pytest.raises(UnsupportedPhysicsError):
        pass1_mjx.engine_identity()


@pytest.mark.parametrize(
    ("jax", "device"),
    [({}, "cpu"), ({"backend": "gpu", "platform": "cuda 12.4"}, "cuda")],
)
def test_cpu_and_cuda_are_the_recorded_devices(
    monkeypatch: pytest.MonkeyPatch, jax: dict[str, Any], device: str
) -> None:
    monkeypatch.setattr(runtime_mod, "load", lambda: _fake_jax(**jax))

    def version(_name: str) -> str:
        return "0"

    monkeypatch.setattr(runtime_mod.importlib.metadata, "version", version)
    identity = pass1_mjx.engine_identity()
    assert identity["device"] == device and identity["precision"] == "float32"
