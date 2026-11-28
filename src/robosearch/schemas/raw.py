"""Raw Stream layout constants: the single source of truth (CLAUDE.md 4.1 Tier 3, 4.3, 4.4).

Everything else (``sim/``, ``storage/``, ``pipeline/``, fixtures) imports these instead of
re-declaring channel names, array names or the SAX channel mapping.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

C_CANON: Final[int] = 16
"""Number of canonical channels (CLAUDE.md 4.3)."""

CANONICAL_CHANNELS: Final[tuple[str, ...]] = (
    "ee_lin_vel_x",  # 0  m/s world
    "ee_lin_vel_y",
    "ee_lin_vel_z",
    "ee_ang_vel_x",  # 3  rad/s world
    "ee_ang_vel_y",
    "ee_ang_vel_z",
    "com_lin_vel_x",  # 6  m/s world
    "com_lin_vel_y",
    "com_lin_vel_z",
    "total_normal_force_n",  # 9  N
    "total_tangent_force_n",  # 10 N
    "max_slip_vel_mps",  # 11 m/s
    "max_torque_load_ratio",  # 12 unitless, [0, inf)
    "mean_torque_load_ratio",  # 13 unitless
    "mechanical_power_w",  # 14 W
    "ee_jerk_norm_mps3",  # 15 m/s^3
)
"""The 16 canonical channels in column order of ``canonical (T, 16)``."""

DERIVED_CHANNELS: Final[tuple[str, ...]] = ("ee_lin_vel_norm",)
"""Channels computed on the fly from canonical columns (not stored as columns)."""

CONTACT_SUMMARY_COLUMNS: Final[tuple[str, ...]] = (
    "n_contacts",
    "total_normal_frc_n",
    "max_normal_frc_n",
    "total_tangent_frc_n",
    "max_slip_vel_mps",
    "max_penetration_m",
    "ee_contact_flag",
    "unexpected_collision_flag",
)
"""Column order of ``contact_summary (T, 8)``."""

ZARR_ARRAY_NAMES: Final[tuple[str, ...]] = (
    "time",
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "act",
    "actuator_force",
    "sensordata",
    "canonical",
    "canonical_50hz",
    "contact_summary",
)
"""Mandatory arrays of ``telemetry.zarr``."""

ZARR_OPTIONAL_ARRAY_NAMES: Final[tuple[str, ...]] = ("mocap_pos", "mocap_quat")
"""Arrays present only if the scene has mocap bodies (needed for exact replay)."""

ZARR_FRAME_TIMESTAMPS_GROUP: Final[str] = "frame_timestamps_sec"
"""Zarr group holding one ``float64 (F,)`` array per camera name."""

TIMESTEP_SEC_DEFAULT: Final[float] = 0.002
"""500 Hz physics step."""

CANONICAL_DOWNSAMPLE_FACTOR: Final[int] = 10
"""``canonical_50hz`` is the block-mean of ``canonical`` over this many steps."""


class SaxField(StrEnum):
    """The four SAX token fields of a segment (``sax_tokens_<value>``)."""

    force = "force"
    slip = "slip"
    torque = "torque"
    ee_vel = "ee_vel"


SAX_SOURCE_CHANNEL: Final[dict[SaxField, str]] = {
    SaxField.force: "total_normal_force_n",
    SaxField.slip: "max_slip_vel_mps",
    SaxField.torque: "max_torque_load_ratio",
    # Derived channel (see DERIVED_CHANNELS): the Euclidean norm of ee_lin_vel_{x,y,z}.
    SaxField.ee_vel: "ee_lin_vel_norm",
}
"""Canonical (or derived) channel each SAX field is computed from (CLAUDE.md 4.4 step 2)."""
