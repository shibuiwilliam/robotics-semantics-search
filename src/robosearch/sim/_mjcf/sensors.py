"""Camera and ``<sensor>`` injection plus the ``sensordata`` layout (CLAUDE.md 4.2 Pass 1 step 2).

Sensors (all in ``sensordata`` order; the layout is a function of the robot model only, never of
the sampled parameters, the object choice or the camera configuration):

=============  ==========================================================  ===
kind           attached to                                                 dim
=============  ==========================================================  ===
accelerometer  ``ee_site``                                                 3
gyro           ``ee_site``                                                 3
force          ``ee_site`` (interaction force transmitted at the site)     3
torque         ``ee_site``                                                 3
touch          one site per finger/pad body (``TOUCH_SITES``)              1 each
jointpos       arm joints, then gripper joints                             1 each
jointvel       arm joints, then gripper joints                             1 each
actuatorfrc    arm actuators, then gripper actuators                       1 each
framepos       ``ee_site`` (world), active object body (world)             3 each
framequat      ``ee_site`` (world), active object body (world)             4 each
rangefinder    ``wrist_range_site`` (same pose as the wrist camera, +z     1
               pointing along the camera view axis; -1 = no hit)
=============  ==========================================================  ===

Cameras are placed at the descriptor's mount sites (the site frame IS the camera frame: view along
-z, +y up) as ``<camera>`` children of the site's parent body.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from pydantic import BaseModel, ConfigDict

from robosearch.sim.robot_descriptor import RobotDescriptor

from .flatten import ensure_section
from .params import CAMERA_NAMES, CameraConfig
from .xmlutil import find_named, fmt_float, fmt_vec, parent_map

__all__ = [
    "RANGE_SITE_NAME",
    "SENSOR_DIMS",
    "TOUCH_SITES",
    "CameraEntry",
    "SensorSlice",
    "TouchSite",
    "inject_cameras",
    "inject_sensors",
    "inject_touch_sites",
]

RANGE_SITE_NAME: Final[str] = "wrist_range_site"

SENSOR_DIMS: Final[dict[str, int]] = {
    "accelerometer": 3,
    "gyro": 3,
    "force": 3,
    "torque": 3,
    "touch": 1,
    "jointpos": 1,
    "jointvel": 1,
    "actuatorfrc": 1,
    "framepos": 3,
    "framequat": 4,
    "rangefinder": 1,
}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SensorSlice(_Frozen):
    """One sensor's slice of ``data.sensordata``: ``data.sensordata[adr:adr + dim]``."""

    name: str
    kind: str
    adr: int
    dim: int


class CameraEntry(_Frozen):
    """One injected camera (size/fovy as requested; ``mount_site`` is its pose reference)."""

    name: str
    width_px: int
    height_px: int
    fovy_deg: float
    mount_site: str
    body: str  # body the camera is attached to ("world" for a world-fixed camera)


@dataclass(frozen=True)
class TouchSite:
    """Touch volume (box, in the body frame) covering a finger pad's contact patch."""

    name: str
    body: str
    pos_m: tuple[float, float, float]
    half_size_m: tuple[float, float, float]


# Pad geometry comes from the Menagerie hand.xml / 2f85.xml (pad boxes, in the finger / pad body
# frame); the volumes are slightly larger than the pad collision boxes. Sub-model bodies carry the
# attach prefix of the robot file (`hand_`, `robotiq_`).
TOUCH_SITES: Final[dict[str, tuple[TouchSite, TouchSite]]] = {
    "franka_panda": (
        TouchSite("touch_left", "hand_left_finger", (0.0, 0.004, 0.045), (0.012, 0.012, 0.015)),
        TouchSite("touch_right", "hand_right_finger", (0.0, 0.004, 0.045), (0.012, 0.012, 0.015)),
    ),
    "ur5e_2f85": (
        TouchSite("touch_left", "robotiq_left_pad", (0.0, -0.0026, 0.0187), (0.013, 0.008, 0.0215)),
        TouchSite(
            "touch_right", "robotiq_right_pad", (0.0, -0.0026, 0.0187), (0.013, 0.008, 0.0215)
        ),
    ),
}


def inject_touch_sites(root: ET.Element, robot_model: str) -> tuple[TouchSite, ...]:
    """Add the touch volumes to the finger/pad bodies; returns them in sensor order."""
    try:
        sites = TOUCH_SITES[robot_model]
    except KeyError:
        raise ValueError(f"no touch-site table for robot_model {robot_model!r}") from None
    for site in sites:
        body = find_named(root, "body", site.body)
        ET.SubElement(
            body,
            "site",
            {
                "name": site.name,
                "type": "box",
                "pos": fmt_vec(site.pos_m),
                "size": fmt_vec(site.half_size_m),
                "group": "4",
                "rgba": "0.9 0.5 0.1 0.3",
            },
        )
    return sites


def _frame_attrs(site: ET.Element) -> dict[str, str]:
    attrs = {k: site.attrib[k] for k in ("pos", "xyaxes", "quat") if k in site.attrib}
    if "xyaxes" not in attrs:
        raise ValueError(f"mount site {site.get('name')!r} must define xyaxes")
    return attrs


def inject_cameras(
    root: ET.Element, desc: RobotDescriptor, cameras: Mapping[str, CameraConfig]
) -> tuple[CameraEntry, ...]:
    """``<camera>`` elements at the mount sites, plus the rangefinder site of the wrist camera."""
    pmap = parent_map(root)
    entries: list[CameraEntry] = []
    mounts = {"wrist_cam": desc.wrist_cam_mount, "third_person_cam": desc.third_person_cam_mount}
    for name in CAMERA_NAMES:
        cfg = cameras.get(name, CameraConfig())
        site = find_named(root, "site", mounts[name])
        parent = pmap[site]
        attrs = _frame_attrs(site)
        attrs.update(
            {
                "name": name,
                "fovy": fmt_float(cfg.fovy_deg),
                "resolution": f"{cfg.width_px} {cfg.height_px}",
            }
        )
        cam = ET.Element("camera", attrs)
        position = list(parent).index(site) + 1
        parent.insert(position, cam)
        if name == "wrist_cam":
            # rangefinder rays go along the site +z axis; the camera views along -z, so flip y
            # (and hence z) of the frame: same origin, +z = view direction
            xyaxes = [float(v) for v in site.attrib["xyaxes"].split()]
            flipped = [*xyaxes[:3], *(-v for v in xyaxes[3:])]
            range_attrs = {
                "name": RANGE_SITE_NAME,
                "xyaxes": fmt_vec(flipped),
                "size": "0.002",
                "group": "4",
                "rgba": "0.1 0.4 0.9 0.5",
            }
            if "pos" in attrs:
                range_attrs["pos"] = attrs["pos"]
            parent.insert(position + 1, ET.Element("site", range_attrs))
        body_name = "world" if parent.tag == "worldbody" else parent.get("name", "")
        entries.append(
            CameraEntry(
                name=name,
                width_px=cfg.width_px,
                height_px=cfg.height_px,
                fovy_deg=cfg.fovy_deg,
                mount_site=mounts[name],
                body=body_name,
            )
        )
    return tuple(entries)


def inject_sensors(
    root: ET.Element,
    desc: RobotDescriptor,
    touch_sites: tuple[TouchSite, ...],
    object_body: str,
) -> tuple[SensorSlice, ...]:
    """Append the ``<sensor>`` block; returns the ``sensordata`` layout in sensor order."""
    defs: list[tuple[str, str, dict[str, str]]] = []

    def add(kind: str, name: str, **attrs: str) -> None:
        defs.append((kind, name, attrs))

    for kind, name in (
        ("accelerometer", "ee_accel"),
        ("gyro", "ee_gyro"),
        ("force", "ee_force"),
        ("torque", "ee_torque"),
    ):
        add(kind, name, site=desc.ee_site)
    for site in touch_sites:
        add("touch", site.name, site=site.name)
    joints = (*desc.arm_joints, *desc.gripper_joints)
    for joint in joints:
        add("jointpos", f"jointpos_{joint}", joint=joint)
    for joint in joints:
        add("jointvel", f"jointvel_{joint}", joint=joint)
    for actuator in (*desc.arm_actuators, *desc.gripper_actuators):
        add("actuatorfrc", f"actuatorfrc_{actuator}", actuator=actuator)
    add("framepos", "ee_pos", objtype="site", objname=desc.ee_site)
    add("framequat", "ee_quat", objtype="site", objname=desc.ee_site)
    add("framepos", "object_pos", objtype="body", objname=object_body)
    add("framequat", "object_quat", objtype="body", objname=object_body)
    add("rangefinder", "wrist_range", site=RANGE_SITE_NAME)

    section = ensure_section(root, "sensor")
    layout: list[SensorSlice] = []
    adr = 0
    for kind, name, attrs in defs:
        ET.SubElement(section, kind, {"name": name, **attrs})
        dim = SENSOR_DIMS[kind]
        layout.append(SensorSlice(name=name, kind=kind, adr=adr, dim=dim))
        adr += dim
    return tuple(layout)
