"""Apply scenario parameters to a flattened MJCF tree (XML edits only, no compiled model).

Which elements change, exactly
------------------------------
* ``object_mass_kg``: ``mass`` of the active object's geom (the only geom of its body).
* ``surface_friction``: the sliding coefficient (first of the three ``friction`` numbers) of the
  active object's geom and of the ``table_top`` geom; torsional/rolling keep the scene values.
  The object geom also gets ``priority=OBJECT_CONTACT_PRIORITY``. MuJoCo normally mixes the two
  geoms of a contact with ``max`` per component, so a finger pad with friction 1.0 would mask a
  parameter below 1.0; with ``priority`` the contact takes the friction (and condim/solref/solimp)
  of the HIGHER-priority geom. The pads (Robotiq priority 1, Panda hand 0) are therefore never
  edited: every contact of the object, with the table and with any gripper geom, uses exactly
  ``surface_friction``.
* ``gravity_mps2``: ``<option gravity="0 0 -g">``.
* ``joint_damping_scale``: ``damping`` of the arm joints (``desc.arm_joints``) = nominal x scale.
  Nominal = the damping of the compiled base scene; a robot whose joints have none (the stock
  UR5e) uses ``FALLBACK_JOINT_DAMPING_NM_S_PER_RAD`` so the parameter always has an effect.
* ``object_shape``: the other object's body is removed (no wasted dynamics, one free joint) and
  the ``home`` keyframe loses its 7 ``qpos`` numbers.
* ``ctrl_mode``: arm actuators only (see :func:`apply_ctrl_mode`); the gripper actuator is never
  touched by it.
* ``desc.gripper_force_scale`` k (a robot property, not a sampled parameter; part of the identity
  because it changes the text): every ``<general>`` listed in ``desc.gripper_actuators`` is a
  position-servo-like actuator, ``force = gainprm[0] * ctrl + biasprm[1] * length +
  biasprm[2] * velocity``, so the new rule is ``gainprm[0] *= k``, ``biasprm[1] *= k``,
  ``biasprm[2] *= k`` (the same multiplication the controller tuning applied at runtime) and, when
  the actuator is force-limited (explicit ``forcerange``), ``forcerange`` (both bounds) ``*= k`` so
  the stock limit never silently caps the new force. ``ctrlrange``, the other ``gainprm`` /
  ``biasprm`` slots, the keyframe ``ctrl`` and every other actuator are untouched, in every
  ``ctrl_mode``. ``k == 1.0`` edits nothing (the XML is byte-identical to a build without the
  feature). A listed actuator that lacks an explicit ``gainprm`` or ``biasprm`` raises
  ``ValueError`` (a value inherited from a ``<default>`` class would be scaled wrongly).
* ``lighting_preset``: ``diffuse``/``specular`` of the descriptor's lights, the headlight.
* ``disturbance_force_n`` is NOT applied: it is a runtime force applied by the controller.

Scenario scenes (``layout`` given, ADR-0021 D-3) replace only the object step: the template body
of ``layout.target.slot`` is renamed ``object_<shape>`` (joint ``object_<shape>_joint``, geom
``object_<shape>_geom``, material ``object_<shape>_mat``), re-shaped to the library primitive and
moved to its resting start pose; the other template body is removed; mass, sliding friction and
priority are applied to the target geom and the table exactly as above; the environment parts are
appended to ``<worldbody>`` (after every existing body) and the ``home`` keyframe gets the target's
start pose in its slot and one free-joint ``qpos`` block per free part, in part order. Every other
step is identical. Without a layout the code path, and therefore the text, is the legacy one.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from typing import Final

from pydantic import BaseModel, ConfigDict

from robosearch.schemas.episode import CtrlMode
from robosearch.sim.robot_descriptor import RobotDescriptor

from .flatten import ensure_section
from .introspect import BaseInfo
from .lighting import LIGHTING_PRESETS
from .params import CameraConfig, SceneParams
from .scenario_parts import (
    ScenarioLayout,
    free_part_qpos,
    part_body_element,
    upright_geom_quat,
)
from .xmlutil import find_named, fmt_float, fmt_vec

__all__ = [
    "CTRL_MODE_TEXT_NAME",
    "FALLBACK_JOINT_DAMPING_NM_S_PER_RAD",
    "OBJECT_CONTACT_PRIORITY",
    "VELOCITY_CTRL_LIMIT_RADPS",
    "AppliedParams",
    "apply_params",
]

OBJECT_CONTACT_PRIORITY: Final[int] = 2
"""Above every other geom (Robotiq pads: 1, everything else: 0)."""

VELOCITY_CTRL_LIMIT_RADPS: Final[float] = 2.0
"""Arm velocity-servo command limit; below the Panda joint velocity limits (2.17 rad/s)."""

FALLBACK_JOINT_DAMPING_NM_S_PER_RAD: Final[float] = 1.0
"""Nominal arm-joint damping for models whose joints have none (equals the Panda default)."""

CTRL_MODE_TEXT_NAME: Final[str] = "robosearch_ctrl_mode"
"""``<custom><text>`` that records ``ctrl_mode`` in the stored XML."""

_QPOS_PER_FREE_JOINT: Final[int] = 7
_DEFAULT_TORSIONAL_ROLLING: Final[tuple[str, str]] = ("0.005", "0.0001")
_DEFAULT_OFFSCREEN_PX: Final[tuple[int, int]] = (640, 480)  # MuJoCo's offwidth/offheight default


class AppliedParams(BaseModel):
    """What the builder actually wrote into the XML (goes into run metadata)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    params: SceneParams
    gravity_vector_mps2: tuple[float, float, float]
    object_body: str
    object_geom: str
    removed_object_body: str
    friction_geoms: tuple[str, ...]
    object_geom_priority: int
    ctrl_mode: str
    arm_joint_damping_nm_s_per_rad: tuple[float, ...]
    offscreen_px: tuple[int, int]
    gripper_force_scale: float
    scaled_gripper_actuators: tuple[str, ...]  # empty when the scale is 1.0 (nothing edited)


def _tokens(value: str | None) -> list[str]:
    return [] if value is None else value.split()


def _set_sliding_friction(geom: ET.Element, mu: float) -> None:
    tokens = _tokens(geom.get("friction"))
    rest = [*tokens[1:3], *_DEFAULT_TORSIONAL_ROLLING[len(tokens[1:3]) :]]
    geom.set("friction", " ".join([fmt_float(mu), *rest]))


def _apply_objects(
    root: ET.Element, desc: RobotDescriptor, params: SceneParams, info: BaseInfo
) -> tuple[str, str, str]:
    active = desc.objects[params.object_shape]
    inactive_shape = "box" if params.object_shape == "cylinder" else "cylinder"
    inactive = desc.objects[inactive_shape]

    world = root.find("worldbody")
    if world is None:
        raise ValueError("scene has no <worldbody>")
    world.remove(find_named(root, "body", inactive.body))

    geom = find_named(root, "geom", active.geom)
    geom.set("mass", fmt_float(params.object_mass_kg))
    _set_sliding_friction(geom, params.surface_friction)
    geom.set("priority", str(OBJECT_CONTACT_PRIORITY))
    _set_sliding_friction(find_named(root, "geom", desc.table_geom), params.surface_friction)

    # keyframe: drop the removed object's free-joint qpos
    key = find_named(root, "key", desc.home_keyframe)
    qpos = _tokens(key.get("qpos"))
    if len(qpos) != info.nq:
        raise ValueError(
            f"keyframe {desc.home_keyframe!r} has {len(qpos)} qpos, model has {info.nq}"
        )
    adr = info.object_qpos_adr[inactive_shape]
    del qpos[adr : adr + _QPOS_PER_FREE_JOINT]
    key.set("qpos", " ".join(qpos))
    return active.body, active.geom, inactive.body


def _apply_scenario_objects(
    root: ET.Element,
    desc: RobotDescriptor,
    params: SceneParams,
    info: BaseInfo,
    layout: ScenarioLayout,
) -> tuple[str, str, str]:
    """Target surgery and environment parts of a scenario scene (module docstring)."""
    target = layout.target
    if params.object_shape != target.shape:
        raise ValueError(
            f"SceneParams.object_shape {params.object_shape!r} != layout target {target.shape!r}"
        )
    slot = desc.objects[target.slot]
    other_shape = "box" if target.slot == "cylinder" else "cylinder"
    other = desc.objects[other_shape]

    world = root.find("worldbody")
    if world is None:
        raise ValueError("scene has no <worldbody>")
    world.remove(find_named(root, "body", other.body))

    body = find_named(root, "body", slot.body)
    joint = find_named(body, "joint", slot.joint)
    geom = find_named(body, "geom", slot.geom)
    body.set("name", target.body)
    body.set("pos", fmt_vec(target.pos_m))
    joint.set("name", target.joint)
    geom.set("name", target.geom)
    geom.set("type", target.shape)
    geom.set("size", fmt_vec(target.size_m))
    for attr in ("quat", "euler", "axisangle", "xyaxes", "zaxis", "fromto", "pos"):
        if geom.get(attr) is not None:
            raise ValueError(
                f"template geom {slot.geom!r} has {attr}; expected a body-centred geom"
            )
    quat = upright_geom_quat(target.upright_axis)
    if quat is not None:
        geom.set("quat", fmt_vec(quat))
    geom.set("material", target.material)
    geom.set("mass", fmt_float(params.object_mass_kg))
    _set_sliding_friction(geom, params.surface_friction)
    geom.set("priority", str(OBJECT_CONTACT_PRIORITY))
    _set_sliding_friction(find_named(root, "geom", desc.table_geom), params.surface_friction)

    asset = ensure_section(root, "asset")
    mats = [m for m in asset.iter("material") if m.get("name") == target.material]
    mat = mats[0] if mats else ET.SubElement(asset, "material", {"name": target.material})
    mat.set("rgba", fmt_vec(target.rgba))

    for part in layout.parts:
        world.append(part_body_element(part))

    key = find_named(root, "key", desc.home_keyframe)
    for attr in ("qvel", "act", "mpos", "mquat"):
        if key.get(attr) is not None:
            raise ValueError(
                f"keyframe {desc.home_keyframe!r} has {attr}; scenario scenes need none"
            )
    qpos = _tokens(key.get("qpos"))
    if len(qpos) != info.nq:
        raise ValueError(
            f"keyframe {desc.home_keyframe!r} has {len(qpos)} qpos, model has {info.nq}"
        )
    other_adr = info.object_qpos_adr[other_shape]
    slot_adr = info.object_qpos_adr[target.slot]
    del qpos[other_adr : other_adr + _QPOS_PER_FREE_JOINT]
    if other_adr < slot_adr:
        slot_adr -= _QPOS_PER_FREE_JOINT
    qpos[slot_adr : slot_adr + _QPOS_PER_FREE_JOINT] = [
        fmt_float(v) for v in (*target.pos_m, 1.0, 0.0, 0.0, 0.0)
    ]
    for part in layout.free_parts:
        qpos.extend(free_part_qpos(part))
    key.set("qpos", " ".join(qpos))
    return target.body, target.geom, other.body


def _apply_damping(
    root: ET.Element, desc: RobotDescriptor, params: SceneParams, info: BaseInfo
) -> tuple[float, ...]:
    applied: list[float] = []
    for joint, nominal in zip(desc.arm_joints, info.arm_joint_damping, strict=True):
        base = nominal if nominal > 0.0 else FALLBACK_JOINT_DAMPING_NM_S_PER_RAD
        value = base * params.joint_damping_scale
        find_named(root, "joint", joint).set("damping", fmt_float(value))
        applied.append(value)
    return tuple(applied)


def apply_ctrl_mode(
    root: ET.Element, desc: RobotDescriptor, mode: CtrlMode, info: BaseInfo
) -> None:
    """Rewrite the ARM actuators for ``mode`` (the gripper actuator is untouched).

    * ``position``: the Menagerie PD servos, unchanged.
    * ``velocity``: velocity servos, ``force = kv (ctrl - qdot)`` with ``kv`` = the position
      servo's damping gain (``-biasprm[2]``), ``ctrl`` limited to +-``VELOCITY_CTRL_LIMIT_RADPS``;
      ``forcerange`` unchanged.
    * ``torque`` and ``impedance``: motors, ``force = ctrl`` (``gainprm=[1]``, ``biasprm=0``),
      ``ctrlrange`` and ``forcerange`` = the descriptor torque limits. ``impedance`` differs only
      on the controller side (it computes the torque from an impedance law, backlog B-10).
    Keyframe ``ctrl`` of the arm is zeroed for the non-position modes (zero velocity / torque).
    """
    # self-describing: `torque` and `impedance` compile to the same actuators; this tells them apart
    custom = ensure_section(root, "custom")
    ET.SubElement(custom, "text", {"name": CTRL_MODE_TEXT_NAME, "data": mode.value})
    if mode is CtrlMode.position:
        return
    for i, name in enumerate(desc.arm_actuators):
        el = find_named(root, "general", name)
        if mode is CtrlMode.velocity:
            kv = info.arm_actuator_kv[i]
            if kv <= 0.0:
                raise ValueError(f"{name}: position servo has no damping gain to reuse as kv")
            el.set("gaintype", "fixed")
            el.set("gainprm", fmt_float(kv))
            el.set("biastype", "affine")
            el.set("biasprm", fmt_vec((0.0, 0.0, -kv)))
            el.set("ctrlrange", fmt_vec((-VELOCITY_CTRL_LIMIT_RADPS, VELOCITY_CTRL_LIMIT_RADPS)))
        else:
            limit = desc.torque_limits.arm_nm[i]
            el.set("gaintype", "fixed")
            el.set("gainprm", "1.0")
            el.set("biastype", "none")
            el.set("biasprm", fmt_vec((0.0, 0.0, 0.0)))
            el.set("ctrlrange", fmt_vec((-limit, limit)))
            el.set("forcerange", fmt_vec((-limit, limit)))
    key = find_named(root, "key", desc.home_keyframe)
    ctrl = _tokens(key.get("ctrl"))
    if len(ctrl) != info.nu:
        raise ValueError(
            f"keyframe {desc.home_keyframe!r} has {len(ctrl)} ctrl, model has {info.nu}"
        )
    for idx in info.arm_actuator_ids:
        ctrl[idx] = "0.0"
    key.set("ctrl", " ".join(ctrl))


def _scaled_prm(el: ET.Element, attr: str, indices: tuple[int, ...], k: float, size: int) -> None:
    raw = el.get(attr)
    if raw is None:
        raise ValueError(
            f"gripper actuator {el.get('name')!r}: no explicit {attr}; cannot apply the force scale"
        )
    values = [float(t) for t in raw.split()]
    values += [0.0] * (size - len(values))  # MJCF zero-pads the *prm attributes
    for i in indices:
        values[i] *= k
    el.set(attr, fmt_vec(values))


def _apply_gripper_force_scale(
    root: ET.Element, desc: RobotDescriptor
) -> tuple[float, tuple[str, ...]]:
    """Multiply the gripper actuators' force by ``desc.gripper_force_scale`` (module docstring)."""
    k = float(desc.gripper_force_scale)
    if k == 1.0:
        return k, ()
    for name in desc.gripper_actuators:
        el = find_named(root, "general", name)
        _scaled_prm(el, "gainprm", (0,), k, 1)
        _scaled_prm(el, "biasprm", (1, 2), k, 3)
        if el.get("forcerange") is not None:
            _scaled_prm(el, "forcerange", (0, 1), k, 2)
    return k, tuple(desc.gripper_actuators)


def _apply_lighting(root: ET.Element, desc: RobotDescriptor, preset_name: str) -> None:
    preset = LIGHTING_PRESETS[preset_name]
    for name in desc.lights:
        light = find_named(root, "light", name)
        light.set("diffuse", fmt_vec(preset.light_diffuse))
        light.set("specular", fmt_vec(preset.light_specular))
    visual = ensure_section(root, "visual")
    head = visual.find("headlight")
    if head is None:
        head = ET.SubElement(visual, "headlight")
    head.set("diffuse", fmt_vec(preset.headlight_diffuse))
    head.set("ambient", fmt_vec(preset.headlight_ambient))
    head.set("specular", fmt_vec(preset.headlight_specular))


def _apply_offscreen(root: ET.Element, cameras: Sequence[CameraConfig]) -> tuple[int, int]:
    """Offscreen buffer large enough for the biggest requested render (never below the default)."""
    width = max([_DEFAULT_OFFSCREEN_PX[0], *(c.width_px for c in cameras)])
    height = max([_DEFAULT_OFFSCREEN_PX[1], *(c.height_px for c in cameras)])
    visual = ensure_section(root, "visual")
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", str(width))
    glob.set("offheight", str(height))
    return width, height


def apply_params(
    root: ET.Element,
    desc: RobotDescriptor,
    params: SceneParams,
    info: BaseInfo,
    cameras: Sequence[CameraConfig],
    layout: ScenarioLayout | None = None,
) -> AppliedParams:
    """Apply every builder parameter to ``root`` (in place); see the module docstring.

    ``layout=None`` is the legacy path (byte-identical text); a layout builds a scenario scene.
    """
    gravity = (0.0, 0.0, -params.gravity_mps2)
    ensure_section(root, "option").set("gravity", fmt_vec(gravity))
    if layout is None:
        body, geom, removed = _apply_objects(root, desc, params, info)
    else:
        body, geom, removed = _apply_scenario_objects(root, desc, params, info, layout)
    damping = _apply_damping(root, desc, params, info)
    apply_ctrl_mode(root, desc, params.ctrl_mode, info)
    gripper_scale, scaled_gripper = _apply_gripper_force_scale(root, desc)
    _apply_lighting(root, desc, params.lighting_preset)
    offscreen = _apply_offscreen(root, cameras)
    return AppliedParams(
        params=params,
        gravity_vector_mps2=(0.0, 0.0, -params.gravity_mps2),
        object_body=body,
        object_geom=geom,
        removed_object_body=removed,
        friction_geoms=(geom, desc.table_geom),
        object_geom_priority=OBJECT_CONTACT_PRIORITY,
        ctrl_mode=params.ctrl_mode.value,
        arm_joint_damping_nm_s_per_rad=damping,
        offscreen_px=offscreen,
        gripper_force_scale=gripper_scale,
        scaled_gripper_actuators=scaled_gripper,
    )
