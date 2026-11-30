"""What the MJX backend refuses (ADR-0018). Nothing here simulates.

MJX raises for some unsupported features and silently ignores others (MuJoCo 4.0.1 fields the
JAX implementation never reads: adhesion, surface velocity, actuator delay / damping /
armature / early activation, polynomial stiffness and damping, sensor delay, ...). Both kinds are
refused: an engine never drops, approximates away or zeroes a feature of the model.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from robosearch.sim import import_mujoco
from robosearch.sim._mjx.runtime import MjxRuntime
from robosearch.sim.base import UnsupportedFeature

__all__ = [
    "HOST_RANGEFINDER",
    "VERIFIED_SENSOR_KINDS",
    "check_model",
    "static_features",
]

mj: Any = import_mujoco()

VERIFIED_SENSOR_KINDS: Final[tuple[str, ...]] = (
    "accelerometer",
    "gyro",
    "force",
    "torque",
    "touch",
    "jointpos",
    "jointvel",
    "actuatorfrc",
    "framepos",
    "framequat",
)
"""Sensor kinds whose MJX values were compared with CPU MuJoCo (``test_pass1_mjx.py``)."""

HOST_RANGEFINDER: Final[str] = "wrist_range"
"""The one rangefinder computed on the host (``mj_ray``; MJX returns a wrong value for it).
Its name appears in the provenance, so any other rangefinder is refused."""

_ZERO_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    # (MjModel field that must be all zero, what it would change)
    ("geom_margin", "contact margin (the host view keeps contacts with dist <= 0 only)"),
    ("geom_gap", "contact gap (the host view keeps contacts with dist <= 0 only)"),
    ("pair_margin", "contact-pair margin"),
    ("pair_gap", "contact-pair gap"),
    ("geom_adhesion", "contact adhesion (ignored by MJX)"),
    ("pair_adhesion", "contact-pair adhesion (ignored by MJX)"),
    ("geom_surfacevel", "geom surface velocity (ignored by MJX)"),
    ("geom_fluid", "ellipsoid fluid forces (ignored by MJX)"),
    ("actuator_actearly", "early activation (ignored by MJX)"),
    ("actuator_delay", "actuator delay (ignored by MJX)"),
    ("actuator_history", "actuator history buffer (ignored by MJX)"),
    ("actuator_armature", "actuator armature (ignored by MJX)"),
    ("actuator_damping", "actuator damping (ignored by MJX)"),
    ("actuator_dampingpoly", "actuator polynomial damping (ignored by MJX)"),
    ("actuator_ctrlspec", "actuator control specification (ignored by MJX)"),
    ("jnt_stiffnesspoly", "polynomial joint stiffness (ignored by MJX)"),
    ("dof_dampingpoly", "polynomial joint damping (ignored by MJX)"),
    ("tendon_stiffnesspoly", "polynomial tendon stiffness (ignored by MJX)"),
    ("tendon_dampingpoly", "polynomial tendon damping (ignored by MJX)"),
    ("jnt_springyield", "joint spring yield (ignored by MJX)"),
    ("tendon_springyield", "tendon spring yield (ignored by MJX)"),
    ("sensor_delay", "sensor delay (ignored by MJX)"),
    ("sensor_history", "sensor history buffer (ignored by MJX)"),
    ("sensor_interval", "sensor sampling interval (ignored by MJX)"),
)
_CONSTANT_FIELDS: Final[tuple[tuple[str, int, str], ...]] = (
    ("jnt_actuatorid", -1, "joint-attached actuator (ignored by MJX)"),
    ("tendon_actuatorid", -1, "tendon-attached actuator (ignored by MJX)"),
    ("actuator_ctrlnum", 1, "multi-input actuator (ignored by MJX)"),
    ("actuator_outnum", 1, "multi-output actuator (ignored by MJX)"),
)
_CONTACT_LIMIT_NUMERICS: Final[tuple[str, ...]] = ("max_contact_points", "max_geom_pairs")


def _option_features(runtime: MjxRuntime, model: Any) -> list[UnsupportedFeature]:
    out: list[UnsupportedFeature] = []
    opt = model.opt
    if int(opt.cone) != int(mj.mjtCone.mjCONE_ELLIPTIC):
        out.append(UnsupportedFeature("option", "the friction cone must be elliptic"))
    if int(opt.integrator) != int(mj.mjtIntegrator.mjINT_IMPLICITFAST):
        # e.g. under RK4 the engine's last Jacobian belongs to a substage: efc_vel is wrong
        name = str(mj.mjtIntegrator(int(opt.integrator)).name).removeprefix("mjINT_").lower()
        out.append(
            UnsupportedFeature(
                "option", f"integrator {name} is not verified on MJX (only implicitfast is)"
            )
        )
    if int(opt.noslip_iterations) > 0:
        out.append(UnsupportedFeature("option", "noslip_iterations > 0 (ignored by MJX)"))
    if int(opt.enableflags) != 0:
        out.append(UnsupportedFeature("option", f"enable flags {int(opt.enableflags)} set"))
    known = 0
    for bit in runtime.mjx_types.DisableBit:
        known |= int(bit)
    unknown = int(opt.disableflags) & ~known
    if unknown:
        out.append(UnsupportedFeature("option", f"disable flags {unknown} unknown to MJX"))
    if int(opt.disableactuator) != 0:
        out.append(UnsupportedFeature("option", "disabled actuator groups (ignored by MJX)"))
    return out


def _model_features(model: Any) -> list[UnsupportedFeature]:
    out: list[UnsupportedFeature] = []
    if int(model.nflex) > 0:
        out.append(UnsupportedFeature("model", "flex objects"))
    if int(model.nplugin) > 0:
        out.append(UnsupportedFeature("model", "engine plugins"))
    for name, what in _ZERO_FIELDS:
        if np.any(np.asarray(getattr(model, name))):
            out.append(UnsupportedFeature("model", f"{name}: {what}"))
    for name, value, what in _CONSTANT_FIELDS:
        if np.any(np.asarray(getattr(model, name)) != value):
            out.append(UnsupportedFeature("model", f"{name}: {what}"))
    return out


def _contact_limits(model: Any) -> list[UnsupportedFeature]:
    out: list[UnsupportedFeature] = []
    for name in _CONTACT_LIMIT_NUMERICS:
        found = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, name))
        if found < 0:
            continue
        value = float(model.numeric_data[int(model.numeric_adr[found])])
        if value > -1:
            out.append(
                UnsupportedFeature(
                    "contact_limit", f"custom numeric {name}={value:g} truncates contacts"
                )
            )
    return out


def _sensor_features(model: Any) -> list[UnsupportedFeature]:
    out: list[UnsupportedFeature] = []
    verified = {int(getattr(mj.mjtSensor, f"mjSENS_{k.upper()}")) for k in VERIFIED_SENSOR_KINDS}
    rangefinder = int(mj.mjtSensor.mjSENS_RANGEFINDER)
    distance_only = 1 << int(mj.mjtRayDataField.mjRAYDATA_DIST)
    for i in range(int(model.nsensor)):
        kind = int(model.sensor_type[i])
        name = str(model.sensor(i).name) or f"#{i}"
        if kind in verified:
            continue
        label = str(mj.mjtSensor(kind).name).removeprefix("mjSENS_").lower()
        if kind != rangefinder:
            out.append(UnsupportedFeature("sensor", f"{name}: {label} is not verified on MJX"))
        elif not (
            name == HOST_RANGEFINDER
            and int(model.sensor_objtype[i]) == int(mj.mjtObj.mjOBJ_SITE)
            # on a site, distance only implies the one value the host rule writes
            and int(model.sensor_intprm[i][0]) == distance_only
            and float(model.sensor_cutoff[i]) == 0.0
        ):
            out.append(
                UnsupportedFeature(
                    "sensor",
                    f"{name}: rangefinder outside the host rule (only {HOST_RANGEFINDER!r}, on a "
                    "site, distance only, no cutoff)",
                )
            )
    return out


def _collision_features(runtime: MjxRuntime, model: Any) -> list[UnsupportedFeature]:
    driver = runtime.collision_driver
    found: dict[tuple[str, str, str, str], None] = {}
    for g1, g2, _pair in driver.geom_pairs(model):
        t1, t2 = int(model.geom_type[g1]), int(model.geom_type[g2])
        if driver.has_collision_fn(t1, t2):
            continue
        names: list[str] = []
        for geom in (int(g1), int(g2)):
            body = str(model.body(int(model.geom_bodyid[geom])).name)
            names.append(str(model.geom(geom).name) or f"geom {geom} of body {body}")
        kinds = [str(mj.mjtGeom(t).name).removeprefix("mjGEOM_").lower() for t in (t1, t2)]
        found[(kinds[0], kinds[1], names[0], names[1])] = None
    return [
        UnsupportedFeature("collision_pair", f"no MJX collision function for {a}-{b}: {n1} vs {n2}")
        for a, b, n1, n2 in found
    ]


def static_features(runtime: MjxRuntime, model: Any) -> list[UnsupportedFeature]:
    """Every refusal readable from the compiled model without handing it to MJX."""
    return [
        *_option_features(runtime, model),
        *_model_features(model),
        *_contact_limits(model),
        *_sensor_features(model),
        *_collision_features(runtime, model),
    ]


def check_model(runtime: MjxRuntime, model: Any) -> tuple[list[UnsupportedFeature], Any]:
    """``(reasons, mjx_model)``: the MJX model only when there is no reason.

    With no static reason the model is also handed to ``put_model`` / ``make_data`` (which place
    arrays on the device but compile and simulate nothing), and their ``NotImplementedError``
    becomes a reason.
    """
    reasons = static_features(runtime, model)
    if reasons:
        return reasons, None
    try:
        mjx_model = runtime.mjx.put_model(model)
        runtime.mjx.make_data(mjx_model)
    except NotImplementedError as exc:
        return [UnsupportedFeature("model", f"MJX: {exc}")], None
    return [], mjx_model
