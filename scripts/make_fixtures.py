#!/usr/bin/env python3
"""Deterministic contract-fixture generator (PLAN P0-05).

    uv run --no-sync python scripts/make_fixtures.py --out tests/fixtures [--check]

Everything is derived from the constant ``SEED`` through explicit ``np.random.Generator`` objects
(CLAUDE.md invariant 9); nothing touches the network or the clock.

Generated tree (all paths relative to ``--out``)::

    MANIFEST.json                         sha256 of every other file, seed, generator version
    index_manifest.json                   IndexManifest for the mock provider at fixture dims
    catalog/episodes.json                 3 EpisodeRecord (JSON array)
    catalog/segments.json                 30 SegmentDocument (JSON array)
    plans/*.json                          3 ParsedSearchPlan examples
    plan_queries.json                     the natural-language query behind each plan (sidecar)
    payloads.json                         3 CandidatePayload (hydrated candidates incl. a TsMatch)
    logs/query_log.json                   1 QueryLogRecord (hybrid JA query, replayable)
    logs/query_vectors.json               the query vectors that ``query_vectors_ref`` points at
    logs/feature_logs.json                3 FeatureLog rows for those candidates
    episodes/<ULID>/telemetry.zarr        Tier-3 raw stream (CLAUDE.md 4.1 layout), episode 1 only
    episodes/<ULID>/ground_truth.json     planted behaviour of that Zarr (times, motif, phases)

Planted behaviour of the real Zarr episode (documented again in ``ground_truth.json``):

* contact starts at t = 1.00 s and ends at t = 3.00 s (``CONTACT_START`` / ``CONTACT_END``),
* a Z force spike (peak 46 N, gaussian sigma 20 ms) on ``total_normal_force_n`` (canonical
  idx 9) centred at t = 1.50 s (``FORCE_SPIKE_Z``),
* tangential slip (``max_slip_vel_mps``, idx 11, 0.08 m/s > 0.02 m/s threshold) for
  1.60 s <= t < 1.90 s (``TANGENTIAL_SLIP``),
* a distinctive 0.8 s damped sinusoid (6 Hz, tau = 0.25 s, amplitude 15 W) on
  ``mechanical_power_w`` (idx 14) starting at t = 2.20 s, for DTW / query-by-waveform tests.

Only episode 1 has a Zarr on disk. Episodes 2 and 3 exist as catalog rows plus segment documents
(their signals are synthesized in memory only to derive statistics and SAX tokens), which keeps
the fixture set far below the 2 MB budget.

URIs are stored with the placeholder root ``file:///fixture-lake`` (``file://`` must be absolute
and the repo location differs per machine); ``tests/fixture_support.py`` rewrites them
(``rebase_uris`` / ``materialize_fixture_lake``).

Hashing (``MANIFEST.json``): the raw bytes of every generated file are hashed, including every
file inside the ``.zarr`` directory, and ``--check`` (CLI only) fails on any drift. Byte hashes
are only reproducible with the same numpy/zarr/numcodecs/libm build (CLAUDE.md 1.3 allows
bit-exactness per platform only), so unit tests do NOT compare them against the committed
manifest; they compare decoded arrays with tolerances. The manifest also records
``zarr_array_content_sha256`` (sha256 of each decoded array) as a drift diagnostic: if bytes
differ but content hashes match, the codec build changed, not the signal.
README.md (hand-written) is not part of the manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import zarr
from numpy.typing import NDArray
from pydantic import JsonValue
from zarr.codecs import BloscCodec
from zarr.storage import LocalStore

from robosearch.schemas import (
    C_CANON,
    CANONICAL_CHANNELS,
    CANONICAL_DOWNSAMPLE_FACTOR,
    CONTACT_SUMMARY_COLUMNS,
    SAX_SOURCE_CHANNEL,
    TIMESTEP_SEC_DEFAULT,
    ZARR_ARRAY_NAMES,
    ZARR_FRAME_TIMESTAMPS_GROUP,
    CandidatePayload,
    CtrlMode,
    EpisodeRecord,
    EventQuery,
    FailureMode,
    FeatureLog,
    IndexManifest,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryLogRecord,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    SaxField,
    SegmentDocument,
    SoftBoost,
    TimedPhysicsEvent,
    TsMatch,
    VectorQuery,
    feature_names,
    feature_spec_hash,
    query_hash_of,
    render_event_sequence,
)
from robosearch.schemas.index import SCHEMA_VERSION
from robosearch.schemas.ltr import ITEM_STATIC_FEATURE_SOURCES

GENERATOR_VERSION: Final[str] = "2.0.0"
SEED: Final[int] = 20261127

PLACEHOLDER_ROOT: Final[str] = "file:///fixture-lake"
"""Placeholder storage root baked into every persisted URI of the fixtures."""

TIMESTEP_SEC: Final[float] = TIMESTEP_SEC_DEFAULT
IDX_FORCE: Final[int] = CANONICAL_CHANNELS.index("total_normal_force_n")
IDX_TANGENT: Final[int] = CANONICAL_CHANNELS.index("total_tangent_force_n")
IDX_SLIP: Final[int] = CANONICAL_CHANNELS.index("max_slip_vel_mps")
IDX_TORQUE_MAX: Final[int] = CANONICAL_CHANNELS.index("max_torque_load_ratio")
IDX_TORQUE_MEAN: Final[int] = CANONICAL_CHANNELS.index("mean_torque_load_ratio")
IDX_POWER: Final[int] = CANONICAL_CHANNELS.index("mechanical_power_w")
IDX_JERK: Final[int] = CANONICAL_CHANNELS.index("ee_jerk_norm_mps3")
EE_LIN_VEL_SLICE: Final[slice] = slice(0, 3)  # ee_lin_vel_{x,y,z}; source of ee_lin_vel_norm
assert IDX_FORCE == 9 and IDX_SLIP == 11 and IDX_POWER == 14  # documented in ground_truth.json

NQ: Final[int] = 9
NV: Final[int] = 9
NU: Final[int] = 8
NA: Final[int] = 0
NS: Final[int] = 12
FPS: Final[int] = 30
SLIP_THRESHOLD_MPS: Final[float] = 0.02
CAMERAS: Final[tuple[str, ...]] = ("wrist_cam", "third_person_cam")

# Fixture vector dimensions (provider mock; real dims come from configs/providers.yaml).
DIM_TEXT: Final[int] = 16
DIM_VIDEO: Final[int] = 8
DIM_MOTION: Final[int] = 8

# Motif (damped sinusoid) parameters.
MOTIF_START_SEC: Final[float] = 2.2
MOTIF_DURATION_SEC: Final[float] = 0.8
MOTIF_FREQ_HZ: Final[float] = 6.0
MOTIF_TAU_SEC: Final[float] = 0.25
MOTIF_AMPLITUDE_W: Final[float] = 15.0

# Gaussian breakpoints for A = 8 symbols (norm.ppf(k / 8), k = 1..7).
SAX_BREAKPOINTS: Final[tuple[float, ...]] = (
    -1.1503493803760079,
    -0.6744897501960817,
    -0.31863936396437514,
    0.0,
    0.31863936396437514,
    0.6744897501960817,
    1.1503493803760079,
)
SAX_ALPHABET: Final[str] = "abcdefgh"
SAX_W: Final[int] = 16

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]


# ------------------------------------------------------------------------------------------
# Episode plans
# ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EventSpec:
    """A planted event: time, token and (fixed) magnitude; measured ones are filled later."""

    t_sec: float
    token: PhysicsEventType
    magnitude: float | None = None  # None => measured from the synthesized signal


@dataclass(frozen=True)
class EpisodePlan:
    """Everything needed to synthesize one episode's canonical signal and its documents."""

    index: int
    episode_id: str
    duration_sec: float
    contact_start_sec: float
    contact_end_sec: float
    base_force_n: float
    spike: tuple[float, float] | None  # (time_sec, peak_n)
    slip: tuple[float, float, float] | None  # (start_sec, end_sec, speed_mps)
    motif: bool
    torque_sat: tuple[float, float] | None  # (start_sec, end_sec)
    events: tuple[EventSpec, ...]
    phases: tuple[tuple[str, float, float], ...]  # (PhaseLabel, start, end)
    sliding_2s_starts: tuple[float, ...]
    sliding_6s_starts: tuple[float, ...]
    # EpisodeRecord fields
    robot_model: str
    robot_short: str
    robot_ja: str
    mjcf_name: str
    task_success: bool
    failure_mode: str
    object_mass_kg: float
    surface_friction: float
    ctrl_mode: str
    lighting_preset: str
    disturbance_force_n: float
    total_energy_j: float
    physics_stability_score: float
    rendered: bool
    has_robot_emb: bool
    controller_params: dict[str, JsonValue]
    random_seed: int


EPISODE_IDS: Final[tuple[str, ...]] = (
    "01JDK3M9Q2R7T5V8X1ZB4C6D0A",
    "01JDK3M9Q2R7T5V8X1ZB4C6D0B",
    "01JDK3M9Q2R7T5V8X1ZB4C6D0C",
)

PLANS: Final[tuple[EpisodePlan, ...]] = (
    EpisodePlan(
        index=0,
        episode_id=EPISODE_IDS[0],
        duration_sec=4.0,
        contact_start_sec=1.0,
        contact_end_sec=3.0,
        base_force_n=10.0,
        spike=(1.5, 46.0),
        slip=(1.6, 1.9, 0.08),
        motif=True,
        torque_sat=None,
        events=(
            EventSpec(1.0, PhysicsEventType.CONTACT_START, 4.0),
            EventSpec(1.5, PhysicsEventType.FORCE_SPIKE_Z),
            EventSpec(1.6, PhysicsEventType.TANGENTIAL_SLIP),
            EventSpec(3.0, PhysicsEventType.CONTACT_END, 0.0),
        ),
        phases=(
            ("APPROACH", 0.0, 1.0),
            ("CONTACT", 1.0, 1.6),
            ("GRASP_LIFT", 1.6, 1.9),
            ("RECOVERY", 1.9, 2.2),
            ("MANIPULATE", 2.2, 3.0),
            ("RELEASE", 3.0, 4.0),
        ),
        sliding_2s_starts=(0.5, 1.0, 1.5, 2.0),
        sliding_6s_starts=(),
        robot_model="franka_emika_panda",
        robot_short="Franka",
        robot_ja="Franka",
        mjcf_name="franka_panda_pick",
        task_success=False,
        failure_mode="slip",
        object_mass_kg=0.8,
        surface_friction=0.45,
        ctrl_mode="impedance",
        lighting_preset="default",
        disturbance_force_n=1.5,
        total_energy_j=61.3,
        physics_stability_score=0.95,
        rendered=True,
        has_robot_emb=True,
        controller_params={"kp": 120.5, "waypoints": 4, "noise": True, "name": "nominal"},
        random_seed=1001,
    ),
    EpisodePlan(
        index=1,
        episode_id=EPISODE_IDS[1],
        duration_sec=6.0,
        contact_start_sec=1.2,
        contact_end_sec=3.6,
        base_force_n=14.0,
        spike=(2.0, 52.0),
        slip=(2.6, 3.3, 0.12),
        motif=False,
        torque_sat=(1.4, 1.6),
        events=(
            EventSpec(1.2, PhysicsEventType.CONTACT_START, 4.0),
            EventSpec(1.4, PhysicsEventType.TORQUE_SATURATION),
            EventSpec(2.0, PhysicsEventType.FORCE_SPIKE_Z),
            EventSpec(2.6, PhysicsEventType.TANGENTIAL_SLIP),
            EventSpec(3.3, PhysicsEventType.GRASP_LOSS, 1.0),
            EventSpec(3.5, PhysicsEventType.OBJECT_DROP, 1.0),
            EventSpec(3.6, PhysicsEventType.CONTACT_END, 0.0),
        ),
        phases=(
            ("APPROACH", 0.0, 1.2),
            ("CONTACT", 1.2, 2.0),
            ("MANIPULATE", 2.0, 3.3),
            ("RECOVERY", 3.3, 4.0),
            ("RELEASE", 4.0, 6.0),
        ),
        sliding_2s_starts=(0.0, 1.5, 3.0, 4.0),
        sliding_6s_starts=(0.0,),
        robot_model="universal_robots_ur5e",
        robot_short="UR5e",
        robot_ja="UR5e",
        mjcf_name="ur5e_pick",
        task_success=False,
        failure_mode="drop",
        object_mass_kg=2.4,
        surface_friction=0.25,
        ctrl_mode="torque",
        lighting_preset="dim",
        disturbance_force_n=3.0,
        total_energy_j=188.4,
        physics_stability_score=0.81,
        rendered=False,
        has_robot_emb=False,
        controller_params={
            "kp": 80.0,
            "waypoints": [[0.45, 0.10, 0.30], [0.45, 0.10, 0.12], [0.20, -0.30, 0.25]],
            "noise": False,
            "name": "heavy_payload",
            "gains": {"kp": [80.0, 80.0, 60.0], "kd": [8.0, 8.0, 6.0]},
        },
        random_seed=1002,
    ),
    EpisodePlan(
        index=2,
        episode_id=EPISODE_IDS[2],
        duration_sec=6.0,
        contact_start_sec=1.0,
        contact_end_sec=4.5,
        base_force_n=9.0,
        spike=None,
        slip=None,
        motif=False,
        torque_sat=None,
        events=(
            EventSpec(1.0, PhysicsEventType.CONTACT_START, 4.0),
            EventSpec(1.4, PhysicsEventType.GRASP_ACQUIRED, 1.0),
            EventSpec(4.5, PhysicsEventType.CONTACT_END, 0.0),
        ),
        phases=(
            ("APPROACH", 0.0, 1.0),
            ("CONTACT", 1.0, 1.4),
            ("GRASP_LIFT", 1.4, 3.0),
            ("MANIPULATE", 3.0, 4.5),
            ("RELEASE", 4.5, 6.0),
        ),
        sliding_2s_starts=(0.0, 1.0, 2.0, 4.0),
        sliding_6s_starts=(0.0,),
        robot_model="universal_robots_ur5e",
        robot_short="UR5e",
        robot_ja="UR5e",
        mjcf_name="ur5e_pick",
        task_success=True,
        failure_mode="none",
        object_mass_kg=0.3,
        surface_friction=0.9,
        ctrl_mode="position",
        lighting_preset="bright",
        disturbance_force_n=0.0,
        total_energy_j=97.2,
        physics_stability_score=0.99,
        rendered=True,
        has_robot_emb=True,
        controller_params={"kp": 200.0, "waypoints": 4, "noise": False, "name": "nominal"},
        random_seed=1003,
    ),
)


def _plan_rng(plan: EpisodePlan) -> np.random.Generator:
    """Explicit per-episode generator seeded from the module constant."""
    return np.random.default_rng(np.random.SeedSequence([SEED, plan.index]))


# ------------------------------------------------------------------------------------------
# Signal synthesis
# ------------------------------------------------------------------------------------------


def n_steps(plan: EpisodePlan) -> int:
    return round(plan.duration_sec / TIMESTEP_SEC)


def time_axis(steps: int) -> F64:
    """float64 (T,), strictly monotonic multiples of the timestep (stand-in for data.time)."""
    return np.arange(steps, dtype=np.float64) * TIMESTEP_SEC


def motif_signal(t: F64) -> F64:
    """Damped sinusoid on the motif support, 0 elsewhere. Documented shape of the planted motif."""
    local = t - MOTIF_START_SEC
    inside = (local >= 0.0) & (local < MOTIF_DURATION_SEC)
    wave = (
        MOTIF_AMPLITUDE_W
        * np.exp(-local / MOTIF_TAU_SEC)
        * np.sin(2.0 * np.pi * MOTIF_FREQ_HZ * local)
    )
    return np.where(inside, wave, 0.0)


def synth_canonical(plan: EpisodePlan, rng: np.random.Generator) -> tuple[F64, F32]:
    """Return ``(time, canonical (T,16) float32)`` with the plan's planted behaviour."""
    steps = n_steps(plan)
    t = time_axis(steps)
    can = np.zeros((steps, C_CANON), dtype=np.float64)

    phase = rng.uniform(0.0, 2.0 * np.pi, size=(3,))
    for k in range(3):
        can[:, k] = 0.20 * np.sin(2.0 * np.pi * (0.25 + 0.07 * k) * t + phase[k])
        can[:, 3 + k] = 0.10 * np.sin(2.0 * np.pi * (0.15 + 0.05 * k) * t + phase[k])
        can[:, 6 + k] = 0.3 * can[:, k]
    can[:, 0:9] += rng.normal(0.0, 0.002, size=(steps, 9))

    contact = (t >= plan.contact_start_sec) & (t < plan.contact_end_sec)
    ramp = np.clip((t - plan.contact_start_sec + TIMESTEP_SEC) / 0.02, 0.0, 1.0)
    force = np.where(contact, plan.base_force_n * ramp, 0.0)
    if plan.spike is not None:
        t_spike, peak = plan.spike
        force = force + np.where(
            contact, (peak - plan.base_force_n) * np.exp(-0.5 * ((t - t_spike) / 0.02) ** 2), 0.0
        )
    force = force + np.where(contact, rng.normal(0.0, 0.05, size=steps), 0.0)
    force = np.where(contact, np.maximum(force, 0.05), 0.0)
    can[:, IDX_FORCE] = force

    slip = np.where(contact, np.abs(rng.normal(0.0, 0.002, size=steps)), 0.0)
    mu_eff = np.full(steps, 0.35)
    if plan.slip is not None:
        s0, s1, speed = plan.slip
        window = (t >= s0) & (t < s1)
        slip = np.where(window, speed + rng.normal(0.0, 0.005, size=steps), slip)
        mu_eff = np.where(window, 0.45, mu_eff)
    can[:, IDX_SLIP] = slip
    can[:, IDX_TANGENT] = mu_eff * force

    torque = 0.4 + 0.1 * np.sin(2.0 * np.pi * 0.2 * t) + 0.2 * contact
    torque = torque + rng.normal(0.0, 0.005, size=steps)
    if plan.torque_sat is not None:
        w0, w1 = plan.torque_sat
        torque = np.where((t >= w0) & (t < w1), 1.1 + rng.normal(0.0, 0.01, size=steps), torque)
    can[:, IDX_TORQUE_MAX] = torque
    can[:, IDX_TORQUE_MEAN] = 0.5 * torque

    power = 20.0 + 2.0 * np.sin(2.0 * np.pi * 0.3 * t) + rng.normal(0.0, 0.05, size=steps)
    if plan.motif:
        power = power + motif_signal(t)
    can[:, IDX_POWER] = power
    can[:, IDX_JERK] = 80.0 + 10.0 * np.sin(2.0 * np.pi * 0.4 * t) + rng.normal(0.0, 1.0, steps)

    return t, can.astype(np.float32)


def to_50hz(canonical: F32) -> F32:
    """Block-mean over CANONICAL_DOWNSAMPLE_FACTOR steps (500 Hz -> 50 Hz)."""
    f = CANONICAL_DOWNSAMPLE_FACTOR
    blocks = canonical.shape[0] // f
    out = canonical[: blocks * f].reshape(blocks, f, canonical.shape[1])
    return out.mean(axis=1, dtype=np.float64).astype(np.float32)


def synth_contact_summary(canonical: F32) -> F32:
    """(T,8) per §4.1 order, derived from the canonical channels (consistent by construction)."""
    steps = canonical.shape[0]
    force = canonical[:, IDX_FORCE].astype(np.float64)
    in_contact = force > 0.0
    n_contacts = np.where(in_contact, 4.0, 0.0)
    out = np.zeros((steps, len(CONTACT_SUMMARY_COLUMNS)), dtype=np.float64)
    out[:, 0] = n_contacts
    out[:, 1] = force
    out[:, 2] = force / 3.0  # strongest of ~4 contacts carries 1/3 of the total
    out[:, 3] = canonical[:, IDX_TANGENT]
    out[:, 4] = canonical[:, IDX_SLIP]
    out[:, 5] = np.where(in_contact, 0.0005 + 0.00002 * force, 0.0)
    out[:, 6] = in_contact.astype(np.float64)
    out[:, 7] = 0.0
    return out.astype(np.float32)


def synth_raw(
    plan: EpisodePlan, t: F64, canonical: F32, rng: np.random.Generator
) -> dict[str, F32]:
    """The non-canonical 500 Hz arrays (small dims). Smooth joint motion + sensor noise."""
    steps = t.shape[0]
    j = np.arange(NQ, dtype=np.float64)
    freq = 0.15 + 0.05 * j  # Hz
    phi = rng.uniform(0.0, 2.0 * np.pi, size=NQ)
    w = 2.0 * np.pi * freq
    arg = w[None, :] * t[:, None] + phi[None, :]
    qpos = 0.4 * np.sin(arg)
    qvel = 0.4 * w[None, :] * np.cos(arg)
    qacc = -0.4 * (w**2)[None, :] * np.sin(arg)
    ctrl = qpos[:, :NU] + rng.normal(0.0, 0.005, size=(steps, NU))
    actuator_force = (
        8.0 * qacc[:, :NU] + 2.0 * np.sin(arg[:, :NU]) + rng.normal(0, 0.05, (steps, NU))
    )
    w_s = 2.0 * np.pi * (0.2 + 0.03 * np.arange(NS, dtype=np.float64))
    phi_s = rng.uniform(0.0, 2.0 * np.pi, size=NS)
    sens = np.sin(w_s[None, :] * t[:, None] + phi_s[None, :]) + rng.normal(0.0, 0.01, (steps, NS))
    sens[:, 0] = canonical[:, IDX_FORCE]  # force sensor channel mirrors the canonical force
    sens[:, 1] = canonical[:, IDX_TANGENT]
    sens[:, 2] = canonical[:, IDX_SLIP]
    return {
        "qpos": qpos.astype(np.float32),
        "qvel": qvel.astype(np.float32),
        "qacc": qacc.astype(np.float32),
        "ctrl": ctrl.astype(np.float32),
        "act": np.zeros((steps, NA), dtype=np.float32),
        "actuator_force": actuator_force.astype(np.float32),
        "sensordata": sens.astype(np.float32),
    }


def frame_timestamps(t: F64, duration_sec: float) -> F64:
    """Nearest stored step to ``k/30`` for each frame; the value is that step's exact ``time``."""
    frames = round(duration_sec * FPS)
    targets = np.arange(frames, dtype=np.float64) / FPS
    idx = np.clip(np.rint(targets / TIMESTEP_SEC).astype(np.int64), 0, t.shape[0] - 1)
    return t[idx].copy()


# ------------------------------------------------------------------------------------------
# Zarr writing (CLAUDE.md 4.1 layout)
# ------------------------------------------------------------------------------------------


def _codec() -> BloscCodec:
    return BloscCodec(cname="zstd", clevel=3, shuffle="bitshuffle")


def write_telemetry_zarr(
    path: Path,
    plan: EpisodePlan,
    t: F64,
    canonical: F32,
    raw: dict[str, F32],
    contact_summary: F32,
    frames: F64,
) -> None:
    """Write ``telemetry.zarr``: 500 Hz arrays chunk (1000, ...), canonical_50hz chunk (100, 16)."""
    c50 = to_50hz(canonical)
    attrs: dict[str, Any] = {
        "layout": "robosearch-telemetry-v1",
        "episode_id": plan.episode_id,
        "timestep_sec": TIMESTEP_SEC,
        "canonical_channels": list(CANONICAL_CHANNELS),
        "contact_summary_columns": list(CONTACT_SUMMARY_COLUMNS),
        "fixture": True,
    }
    arrays_500: dict[str, NDArray[np.generic]] = {
        "qpos": raw["qpos"],
        "qvel": raw["qvel"],
        "qacc": raw["qacc"],
        "ctrl": raw["ctrl"],
        "act": raw["act"],
        "actuator_force": raw["actuator_force"],
        "sensordata": raw["sensordata"],
        "canonical": canonical,
        "contact_summary": contact_summary,
    }
    with LocalStore(path) as store:
        root = zarr.open_group(store=store, mode="w", zarr_format=3)  # pyright: ignore[reportUnknownMemberType]
        root.attrs.update(attrs)
        time_arr = root.create_array(
            "time", shape=t.shape, chunks=(1000,), dtype="float64", compressors=_codec()
        )
        time_arr[:] = t
        for name, data in arrays_500.items():
            arr = root.create_array(
                name,
                shape=data.shape,
                chunks=(1000, max(1, data.shape[1])),
                dtype="float32",
                compressors=_codec(),
            )
            if data.size:  # zero-width arrays (na = 0) have nothing to write
                arr[:] = data
        arr50 = root.create_array(
            "canonical_50hz",
            shape=c50.shape,
            chunks=(100, c50.shape[1]),
            dtype="float32",
            compressors=_codec(),
        )
        arr50[:] = c50
        cams = root.require_group(ZARR_FRAME_TIMESTAMPS_GROUP)
        for cam in CAMERAS:
            cam_arr = cams.create_array(
                cam,
                shape=frames.shape,
                chunks=(frames.shape[0],),
                dtype="float64",
                compressors=_codec(),
            )
            cam_arr[:] = frames


# ------------------------------------------------------------------------------------------
# SAX, statistics, captions
# ------------------------------------------------------------------------------------------


def sax_symbols(x: F64) -> str | None:
    """PAA(W=16) + Gaussian breakpoints (A=8). ``None`` means FLAT (sigma < 1e-6)."""
    if x.shape[0] < 2 or float(np.std(x)) < 1e-6:
        return None
    series: F64 = x
    if x.shape[0] < SAX_W:  # very short window: upsample so that PAA yields W points
        n = x.shape[0]
        pick = np.rint(np.arange(SAX_W, dtype=np.float64) * ((n - 1.0) / (SAX_W - 1.0)))
        series = x[pick.astype(np.int64)]  # nearest-neighbour upsampling
    z: F64 = (series - float(np.mean(series))) / float(np.std(series))
    chunks: list[F64] = list(np.array_split(z, SAX_W))
    paa = np.array([float(c.mean()) for c in chunks])
    ids = np.searchsorted(np.asarray(SAX_BREAKPOINTS), paa, side="right")
    return "".join(SAX_ALPHABET[int(i)] for i in ids)


def sax_source_series(c50_window: F64, channel: str) -> F64:
    """The (derived) channel a SAX field is computed from, as a 1-D series (50 Hz window)."""
    if channel == "ee_lin_vel_norm":
        return np.linalg.norm(c50_window[:, EE_LIN_VEL_SLICE], axis=1)
    return c50_window[:, CANONICAL_CHANNELS.index(channel)]


def sax_tokens(x: F64) -> tuple[str, float]:
    """``(overlapping 3-gram string or FLAT_0, normalized symbol entropy in [0,1])``."""
    sym = sax_symbols(x)
    if sym is None:
        return "FLAT_0", 0.0
    grams = " ".join(sym[i : i + 3] for i in range(len(sym) - 2))
    counts = np.array([sym.count(ch) for ch in SAX_ALPHABET], dtype=np.float64)
    p = counts[counts > 0] / counts.sum()
    entropy = float(-(p * np.log(p)).sum() / math.log(len(SAX_ALPHABET)))
    return grams, min(1.0, max(0.0, entropy))


def _slice(arr: NDArray[Any], start_sec: float, end_sec: float, rate_hz: float) -> NDArray[Any]:
    lo = round(start_sec * rate_hz)
    hi = round(end_sec * rate_hz)
    return arr[lo:hi]


EVENT_PHRASE_EN: Final[dict[PhysicsEventType, str]] = {
    PhysicsEventType.CONTACT_START: "contact starts",
    PhysicsEventType.CONTACT_END: "contact ends",
    PhysicsEventType.FORCE_SPIKE_Z: "a vertical force spike occurs",
    PhysicsEventType.TANGENTIAL_SLIP: "the object slips tangentially",
    PhysicsEventType.GRASP_ACQUIRED: "a stable grasp is acquired",
    PhysicsEventType.GRASP_LOSS: "the grasp is lost",
    PhysicsEventType.OBJECT_DROP: "the object is dropped",
    PhysicsEventType.TORQUE_SATURATION: "joint torque saturates",
}
EVENT_PHRASE_JA: Final[dict[PhysicsEventType, str]] = {
    PhysicsEventType.CONTACT_START: "接触開始",
    PhysicsEventType.CONTACT_END: "接触終了",
    PhysicsEventType.FORCE_SPIKE_Z: "Z方向の力スパイク",
    PhysicsEventType.TANGENTIAL_SLIP: "接線方向のすべり",
    PhysicsEventType.GRASP_ACQUIRED: "把持成功",
    PhysicsEventType.GRASP_LOSS: "把持喪失",
    PhysicsEventType.OBJECT_DROP: "物体落下",
    PhysicsEventType.TORQUE_SATURATION: "トルク飽和",
}
OUTCOME_EN: Final[dict[str, str]] = {
    "none": "The episode succeeds.",
    "slip": "The episode fails due to slip.",
    "drop": "The episode fails because the object is dropped.",
}
OUTCOME_JA: Final[dict[str, str]] = {
    "none": "エピソードは成功した。",
    "slip": "すべりによりエピソードは失敗した。",
    "drop": "物体を落下させエピソードは失敗した。",
}


def build_captions(
    plan: EpisodePlan,
    label: str,
    events: Sequence[TimedPhysicsEvent],
    peak_force_n: float,
) -> tuple[str, str]:
    """Deterministic template captions (EN, JA) from robot, window, events, stats, outcome."""
    mass = plan.object_mass_kg
    if events:
        en_events = ", then ".join(EVENT_PHRASE_EN[e.token] for e in events)
        ja_events = "、".join(EVENT_PHRASE_JA[e.token] for e in events)
    else:
        en_events = "no contact events"
        ja_events = "接触イベントなし"
    en = (
        f"{plan.robot_short} pick-and-place of a {mass:g} kg box ({label}): {en_events}. "
        f"Peak contact force {peak_force_n:.1f} N. {OUTCOME_EN[plan.failure_mode]}"
    )
    ja = (
        f"{plan.robot_ja}が{mass:g}kgの箱をピック＆プレース（{label}）：{ja_events}。"  # noqa: RUF001
        f"最大接触力{peak_force_n:.1f}N。{OUTCOME_JA[plan.failure_mode]}"
    )
    return en, ja


# ------------------------------------------------------------------------------------------
# Documents
# ------------------------------------------------------------------------------------------


def _sha256_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def episode_record(plan: EpisodePlan) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=plan.episode_id,
        run_id=f"fixture-run-{plan.index + 1:04d}",
        mjcf_sha256=_sha256_of(f"mjcf:{plan.mjcf_name}"),
        asset_manifest_sha256=_sha256_of(f"assets:{plan.mjcf_name}"),
        menagerie_commit=hashlib.sha1(f"menagerie:{plan.robot_model}".encode()).hexdigest(),
        mjcf_uri=f"{PLACEHOLDER_ROOT}/mjcf/{plan.mjcf_name}.xml",
        mujoco_version="3.2.7",
        platform="darwin-arm64",
        random_seed=plan.random_seed,
        controller_id="diffik_pick_place_v1",
        controller_params=dict(plan.controller_params),
        policy_checkpoint_uri=None,
        robot_model=plan.robot_model,
        task_type="pick_and_place",
        object_mass_kg=plan.object_mass_kg,
        surface_friction=plan.surface_friction,
        gravity_mps2=9.81,
        ctrl_mode=CtrlMode(plan.ctrl_mode),
        lighting_preset=plan.lighting_preset,
        disturbance_force_n=plan.disturbance_force_n,
        duration_sec=plan.duration_sec,
        task_success=plan.task_success,
        failure_mode=FailureMode(plan.failure_mode),
        total_energy_j=plan.total_energy_j,
        physics_stability_score=plan.physics_stability_score,
        rendered=plan.rendered,
    )


def resolve_events(plan: EpisodePlan, canonical: F32) -> list[TimedPhysicsEvent]:
    """Planted events with magnitudes measured from the synthesized canonical channels."""
    out: list[TimedPhysicsEvent] = []
    for ev in plan.events:
        mag = ev.magnitude
        if mag is None:
            if ev.token is PhysicsEventType.FORCE_SPIKE_Z:
                col = canonical[:, IDX_FORCE]
                window = _slice(col, ev.t_sec - 0.05, ev.t_sec + 0.05, 1.0 / TIMESTEP_SEC)
            elif ev.token is PhysicsEventType.TANGENTIAL_SLIP and plan.slip is not None:
                col = canonical[:, IDX_SLIP]
                window = _slice(col, plan.slip[0], plan.slip[1], 1.0 / TIMESTEP_SEC)
            elif ev.token is PhysicsEventType.TORQUE_SATURATION and plan.torque_sat is not None:
                col = canonical[:, IDX_TORQUE_MAX]
                window = _slice(col, plan.torque_sat[0], plan.torque_sat[1], 1.0 / TIMESTEP_SEC)
            else:  # pragma: no cover - plan table error
                raise ValueError(f"event {ev.token} needs an explicit magnitude")
            mag = round(float(window.max()), 4)
        out.append(TimedPhysicsEvent(t_sec=ev.t_sec, token=ev.token, magnitude=mag))
    return out


def _unit_vector(rng: np.random.Generator, dim: int) -> list[float]:
    v = rng.normal(0.0, 1.0, size=dim)
    v = v / np.linalg.norm(v)
    return [float(x) for x in v.astype(np.float16).astype(np.float32)]  # float16-exact values


def _vectors(
    plan: EpisodePlan, rng: np.random.Generator, drop_third_person: bool
) -> dict[str, list[float] | None]:
    wrist = _unit_vector(rng, DIM_VIDEO)
    third = _unit_vector(rng, DIM_VIDEO)
    return {
        "text_emb": _unit_vector(rng, DIM_TEXT),
        "video_emb_wrist": wrist if plan.rendered else None,
        "video_emb_third_person": third if plan.rendered and not drop_third_person else None,
        "motion_sensor_emb_canonical": _unit_vector(rng, DIM_MOTION),
        "motion_sensor_emb_robot": _unit_vector(rng, DIM_MOTION) if plan.has_robot_emb else None,
    }


def segment_documents(
    plan: EpisodePlan,
    rec: EpisodeRecord,
    canonical: F32,
    events: Sequence[TimedPhysicsEvent],
    rng: np.random.Generator,
) -> list[SegmentDocument]:
    """Ten segments for one episode: sliding_2s, sliding_6s and event_phase windows."""
    specs: list[tuple[str, float, float, str | None]] = []
    specs += [("sliding_2s", s, s + 2.0, None) for s in plan.sliding_2s_starts]
    specs += [("sliding_6s", s, s + 6.0, None) for s in plan.sliding_6s_starts]
    specs += [("event_phase", a, b, p) for p, a, b in plan.phases]
    assert len(specs) == 10, "each fixture episode carries exactly 10 segments"

    can64 = canonical.astype(np.float64)
    c50 = to_50hz(canonical).astype(np.float64)
    counters: dict[str, int] = {}
    docs: list[SegmentDocument] = []
    rate = 1.0 / TIMESTEP_SEC
    for seg_type, start, end, phase in specs:
        idx = counters.get(seg_type, 0)
        counters[seg_type] = idx + 1
        win = _slice(can64, start, end, rate)
        win50 = _slice(c50, start, end, 50.0)
        ev_in = [e for e in events if start <= e.t_sec < end]
        force = win[:, IDX_FORCE]
        slip = win[:, IDX_SLIP]
        ee_speed = np.linalg.norm(win[:, EE_LIN_VEL_SLICE], axis=1)
        sax: dict[SaxField, str] = {}
        entropies: list[float] = []
        for field in SaxField:
            sax[field], ent = sax_tokens(sax_source_series(win50, SAX_SOURCE_CHANNEL[field]))
            entropies.append(ent)
        noise_floor = 0.1
        peak = float(force.max())
        stats = {
            "peak_contact_force_n": round(peak, 4),
            "mean_contact_force_n": round(float(force.mean()), 4),
            "max_joint_torque_ratio": round(float(win[:, IDX_TORQUE_MAX].max()), 4),
            "peak_slip_velocity_mps": round(float(slip.max()), 4),
            "ee_path_length_m": round(float(ee_speed.sum() * TIMESTEP_SEC), 4),
            "jerk_rms_mps3": round(float(np.sqrt(np.mean(win[:, IDX_JERK] ** 2))), 4),
            "power_mean_w": round(float(np.abs(win[:, IDX_POWER]).mean()), 4),
            "sensor_snr_db": round(20.0 * math.log10((float(force.std()) + 1.0) / noise_floor), 4),
            "anomaly_score": round(min(1.0, peak / 60.0), 4),
            "torque_sat_ratio": round(float((win[:, IDX_TORQUE_MAX] >= 1.0).mean()), 4),
            "segment_entropy": round(float(np.mean(entropies)), 4),  # over the 4 SAX channels
        }
        label = phase if phase is not None else f"{seg_type} {start:g}-{end:g} s"
        en, ja = build_captions(plan, label, ev_in, peak)
        # One partially rendered segment (wrist video only) in the last rendered episode.
        drop_third = plan.index == 2 and seg_type == "sliding_6s"
        vecs = _vectors(plan, rng, drop_third)
        has_wrist = vecs["video_emb_wrist"] is not None
        has_third = vecs["video_emb_third_person"] is not None
        doc = {
            "segment_id": f"{plan.episode_id}:{seg_type}:{idx:04d}",
            "episode_id": plan.episode_id,
            "segment_type": seg_type,
            "start_sec": start,
            "end_sec": end,
            "phase_label": phase,
            "params": {
                "robot_model": rec.robot_model,
                "task_type": rec.task_type,
                "object_mass_kg": rec.object_mass_kg,
                "surface_friction": rec.surface_friction,
                "gravity_mps2": rec.gravity_mps2,
                "ctrl_mode": rec.ctrl_mode.value,
                "lighting_preset": rec.lighting_preset,
                "disturbance_force_n": rec.disturbance_force_n,
                "task_success": rec.task_success,
                "failure_mode": rec.failure_mode.value,
                "physics_stability_score": rec.physics_stability_score,
            },
            "sensor_stats": stats,
            "auto_caption_en": en,
            "auto_caption_ja": ja,
            "caption_source": "template",
            "mjcf_entities": [plan.robot_model, "box_01", "table"],
            "event_sequence_tokens": render_event_sequence(ev_in),
            **{f"sax_tokens_{field.value}": sax[field] for field in SaxField},
            "vectors": vecs,
            "uris": {
                "zarr_uri": f"{PLACEHOLDER_ROOT}/episodes/{plan.episode_id}/telemetry.zarr",
                "video_wrist_uri": (
                    f"{PLACEHOLDER_ROOT}/episodes/{plan.episode_id}/wrist_cam.mp4"
                    if has_wrist
                    else None
                ),
                "video_third_person_uri": (
                    f"{PLACEHOLDER_ROOT}/episodes/{plan.episode_id}/third_person_cam.mp4"
                    if has_third
                    else None
                ),
                "video_depth_uri": None,
            },
        }
        docs.append(SegmentDocument.model_validate(doc))
    return docs


def search_plans(waveform: NDArray[np.float32]) -> dict[str, ParsedSearchPlan]:
    """The three example ``ParsedSearchPlan`` documents (file stem -> plan)."""
    wave = [[round(float(v), 5) for v in row] for row in waveform]
    return {
        "ja_numeric_filter_drop": ParsedSearchPlan(
            hard_filters=(
                RangeFilter(field="params.surface_friction", lte=0.3),
                RangeFilter(field="params.object_mass_kg", gte=1.5),
                RangeFilter(field="params.failure_mode", eq="drop"),
                RangeFilter(field="params.task_success", eq=False),
            ),
            lexical_query="drop box heavy low friction",
            event_query=EventQuery(tokens=(PhysicsEventType.OBJECT_DROP,), max_gap=0),
            vector_queries=(
                VectorQuery(
                    key=QueryVectorKey.text_to_text_emb, embed_text="a heavy box is dropped"
                ),
            ),
            ranking_profile=RankingProfile.scene_discovery,
        ),
        "event_order_spike_then_slip": ParsedSearchPlan(
            soft_boosts=(
                SoftBoost(
                    filter=RangeFilter(field="sensor_stats.peak_contact_force_n", gte=40.0),
                    weight=0.5,
                ),
            ),
            lexical_query="force spike slip",
            event_query=EventQuery(
                tokens=(PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP),
                max_gap=2,
                ordered=True,
            ),
            ranking_profile=RankingProfile.sensor_anomaly_debug,
        ),
        "waveform_motif": ParsedSearchPlan(
            ts_query_waveform=wave,
            ranking_profile=RankingProfile.sensor_anomaly_debug,
        ),
    }


QUERY_TEXTS: Final[dict[str, str | None]] = {
    "ja_numeric_filter_drop": "摩擦が0.3以下で重い箱を落としたシーン",
    "event_order_spike_then_slip": "force spike followed by tangential slip within 2 events",
    "waveform_motif": None,  # query by example waveform: no text
}


def index_manifest(segment_count: int) -> IndexManifest:
    fields = (
        ("text_emb", DIM_TEXT),
        ("video_emb_wrist", DIM_VIDEO),
        ("video_emb_third_person", DIM_VIDEO),
        ("motion_sensor_emb_canonical", DIM_MOTION),
        ("motion_sensor_emb_robot", DIM_MOTION),
    )
    return IndexManifest.model_validate(
        {
            "schema_version": SCHEMA_VERSION,
            "feature_spec_hash": feature_spec_hash(),
            "vector_fields": [
                {
                    "field": name,
                    "provider": "mock",
                    "model": f"mock-{name}",
                    "revision": "fixture-1",
                    "dims": dims,
                    "dtype": "float16",
                }
                for name, dims in fields
            ],
            "created_at": "2026-11-27T00:00:00Z",
            "corpus_name": "fixture",
            "segment_count": segment_count,
        }
    )


# ------------------------------------------------------------------------------------------
# Ground truth sidecar
# ------------------------------------------------------------------------------------------


def ground_truth(
    plan: EpisodePlan,
    canonical: F32,
    events: Sequence[TimedPhysicsEvent],
) -> dict[str, Any]:
    assert plan.spike is not None and plan.slip is not None
    c50 = to_50hz(canonical)
    m0 = round(MOTIF_START_SEC * 50.0)
    m_len = round(MOTIF_DURATION_SEC * 50.0)
    spike_idx = round(plan.spike[0] / TIMESTEP_SEC)
    return {
        "description": (
            "Planted behaviour of telemetry.zarr (fixture). Times are seconds since episode "
            "start; indices refer to the 500 Hz arrays unless suffixed _50hz."
        ),
        "episode_id": plan.episode_id,
        "timestep_sec": TIMESTEP_SEC,
        "duration_sec": plan.duration_sec,
        "contact": {"start_sec": plan.contact_start_sec, "end_sec": plan.contact_end_sec},
        "force_spike_z": {
            "t_sec": plan.spike[0],
            "channel_index": IDX_FORCE,
            "channel": CANONICAL_CHANNELS[IDX_FORCE],
            "step_index": spike_idx,
            "peak_n": round(float(canonical[spike_idx, IDX_FORCE]), 4),
            "min_expected_peak_n": 40.0,
        },
        "tangential_slip": {
            "start_sec": plan.slip[0],
            "end_sec": plan.slip[1],
            "channel_index": IDX_SLIP,
            "channel": CANONICAL_CHANNELS[IDX_SLIP],
            "threshold_mps": SLIP_THRESHOLD_MPS,
            "nominal_speed_mps": plan.slip[2],
        },
        "motif": {
            "shape": "damped_sinusoid",
            "formula": "amplitude * exp(-(t - start) / tau) * sin(2 pi freq (t - start)), "
            "added to a ~20 W baseline",
            "channel_index": IDX_POWER,
            "channel": CANONICAL_CHANNELS[IDX_POWER],
            "start_sec": MOTIF_START_SEC,
            "end_sec": MOTIF_START_SEC + MOTIF_DURATION_SEC,
            "freq_hz": MOTIF_FREQ_HZ,
            "tau_sec": MOTIF_TAU_SEC,
            "amplitude_w": MOTIF_AMPLITUDE_W,
            "start_index_50hz": m0,
            "length_50hz": m_len,
            "waveform_50hz_channel_values": [
                round(float(v), 5) for v in c50[m0 : m0 + m_len, IDX_POWER]
            ],
        },
        "events": [
            {"t_sec": e.t_sec, "token": e.token.value, "magnitude": e.magnitude} for e in events
        ],
        "event_sequence_tokens": render_event_sequence(events),
        "phases": [{"phase_label": p, "start_sec": a, "end_sec": b} for p, a, b in plan.phases],
    }


# ------------------------------------------------------------------------------------------
# Replay / logging fixtures: query log, feature logs, candidate payloads
# ------------------------------------------------------------------------------------------

QUERY_ID: Final[str] = "fixture-query-0001"
LOG_TIMESTAMP: Final[str] = "2026-11-27T00:00:00Z"
LOG_MODEL_VERSION: Final[str] = "fixture-rrf-baseline"
RRF_K: Final[int] = 60
QUERY_VECTORS_REL: Final[str] = "logs/query_vectors.json"

LOG_VECTOR_DIMS: Final[dict[QueryVectorKey, int]] = {
    QueryVectorKey.text_to_text_emb: DIM_TEXT,
    QueryVectorKey.text_to_video_wrist: DIM_VIDEO,
    QueryVectorKey.text_to_video_third: DIM_VIDEO,
    QueryVectorKey.motion_to_canonical: DIM_MOTION,
}
"""Query vectors of the logged (hybrid) query, in the document spaces' fixture dims."""

LOG_PARAM_TARGETS: Final[dict[str, float | str]] = {
    "object_mass_kg": 2.0,
    "surface_friction": 0.25,
    "robot_model": "universal_robots_ur5e",
    "ctrl_mode": "torque",
    "task_type": "pick_and_place",
}
LOG_QUERY_EVENTS: Final[tuple[str, ...]] = ("OBJECT_DROP",)


@dataclass(frozen=True)
class LegSpec:
    """One recall leg result for a candidate (illustrative numbers, not backend output)."""

    leg: str
    rank: int
    score: float
    components: dict[str, float]


@dataclass(frozen=True)
class CandidateSpec:
    segment_id: str
    legs: tuple[LegSpec, ...]
    ts_match: TsMatch | None
    rank_pre_postprocess: int
    rank_displayed: int | None


def candidate_specs() -> tuple[CandidateSpec, ...]:
    """Three candidates: B's drop phase (no video), A's spike/slip window (DTW match, both
    cameras), C's 6 s window (wrist video only)."""
    return (
        CandidateSpec(
            segment_id=f"{EPISODE_IDS[1]}:event_phase:0003",
            legs=(
                LegSpec(
                    "bm25f",
                    1,
                    11.2,
                    {"task": 6.1, "events": 3.4, "caption": 1.5, "entities": 0.2},
                ),
                LegSpec("event_phrase", 1, 4.0, {}),
                LegSpec("ann_text:text_to_text_emb", 2, 0.74, {}),
                LegSpec("param_only", 3, 1.0, {}),
            ),
            ts_match=None,
            rank_pre_postprocess=1,
            rank_displayed=1,
        ),
        CandidateSpec(
            segment_id=f"{EPISODE_IDS[0]}:sliding_2s:0001",
            legs=(
                LegSpec(
                    "bm25f", 5, 3.1, {"task": 0.4, "events": 0.9, "caption": 1.6, "entities": 0.2}
                ),
                LegSpec("sax_ngram", 1, 7.5, {"sax_force": 5.0, "sax_slip": 2.5}),
                LegSpec("ann_text:text_to_text_emb", 7, 0.52, {}),
                LegSpec("ann_motion_canonical:motion_to_canonical", 1, 0.93, {}),
            ),
            ts_match=TsMatch(
                distance=0.013,
                match_start_sec=MOTIF_START_SEC,
                match_end_sec=MOTIF_START_SEC + MOTIF_DURATION_SEC,
                channel_distances={"total_normal_force_n": 0.009, "mechanical_power_w": 0.011},
                xcorr_peak={"total_normal_force_n": 0.97},
            ),
            rank_pre_postprocess=2,
            rank_displayed=2,
        ),
        CandidateSpec(
            segment_id=f"{EPISODE_IDS[2]}:sliding_6s:0000",
            legs=(
                LegSpec("bm25f", 12, 1.2, {"caption": 1.0, "entities": 0.2}),
                LegSpec("ann_text:text_to_text_emb", 6, 0.55, {}),
                LegSpec("ann_video_wrist:text_to_video_wrist", 3, 0.41, {}),
            ),
            ts_match=None,
            rank_pre_postprocess=3,
            rank_displayed=None,  # removed by NMS/MMR post-processing
        ),
    )


def _cosine(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if a is None or b is None:
        return 0.0
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return 0.0 if denom < 1e-12 else round(float(va @ vb) / denom, 6)


def _levenshtein_norm(a: Sequence[str], b: Sequence[str]) -> float:
    if not a and not b:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return round(prev[-1] / max(len(a), len(b)), 6)


def query_vectors() -> dict[QueryVectorKey, list[float]]:
    """Deterministic unit query vectors (float16-exact values) for the logged query."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 100]))
    return {key: _unit_vector(rng, dim) for key, dim in LOG_VECTOR_DIMS.items()}


def logged_plan(waveform: F32) -> ParsedSearchPlan:
    """Plan (a) turned into a hybrid query: JA text + filters + event query + the motif waveform
    (so a DTW result exists for one candidate) + one embed query per logged vector key."""
    base = search_plans(waveform)["ja_numeric_filter_drop"].model_dump(
        mode="json", by_alias=True, exclude_none=True
    )
    vecs = query_vectors()
    base["ts_query_waveform"] = [[round(float(v), 5) for v in row] for row in waveform]
    base["vector_queries"] = [
        {"key": "text_to_text_emb", "embed_text": "a heavy box is dropped"},
        {"key": "text_to_video_wrist", "embed_text": "a heavy box is dropped"},
        {"key": "text_to_video_third", "embed_text": "a heavy box is dropped"},
        {"key": "motion_to_canonical", "vector": vecs[QueryVectorKey.motion_to_canonical]},
    ]
    return ParsedSearchPlan.model_validate(base)


def _rrf(legs: Sequence[LegSpec]) -> float:
    return round(sum(1.0 / (RRF_K + leg.rank) for leg in legs), 6)


def candidate_payloads(segments: Sequence[SegmentDocument]) -> list[CandidatePayload]:
    by_id = {s.segment_id: s for s in segments}
    return [
        CandidatePayload(
            segment=by_id[spec.segment_id],
            channel_scores={leg.leg: leg.score for leg in spec.legs},
            channel_ranks={leg.leg: leg.rank for leg in spec.legs},
            channel_components={
                leg.leg: dict(leg.components) for leg in spec.legs if leg.components
            },
            rrf_score=_rrf(spec.legs),
            ts_match=spec.ts_match,
        )
        for spec in candidate_specs()
    ]


def candidate_features(payload: CandidatePayload) -> dict[str, float]:
    """Reference feature vector of one candidate for the logged query (FEATURE_SPEC order).

    A fixture-local reference, NOT the ``ltr/features.py`` implementation: values are simple,
    deterministic and consistent with every ``validate_feature_dict`` rule. Missing modalities
    are 0.0 with presence flags; the logged query has text, parameter targets and no example
    video.
    """
    seg = payload.segment
    vecs = query_vectors()
    vectors = seg.vectors
    comps = payload.channel_components
    bm25 = comps.get("bm25f", {})
    sax = comps.get("sax_ngram", {})
    seg_events = seg.event_sequence_tokens.split()
    q_events = list(LOG_QUERY_EVENTS)
    has_video = payload.has_video_emb
    has_dtw = payload.has_dtw
    cos_third = _cosine(vecs[QueryVectorKey.text_to_video_third], vectors.video_emb_third_person)
    cos_motion = _cosine(
        vecs[QueryVectorKey.motion_to_canonical], vectors.motion_sensor_emb_canonical
    )
    f: dict[str, float] = {name: 0.0 for name in feature_names()}
    f["bm25_caption"] = bm25.get("caption", 0.0)
    f["bm25_entities"] = bm25.get("entities", 0.0)
    f["bm25_sax_force"] = sax.get("sax_force", 0.0)
    union = set(q_events) | set(seg_events)
    f["event_jaccard"] = (
        round(len(set(q_events) & set(seg_events)) / len(union), 6) if union else 0.0
    )
    f["event_levenshtein_norm"] = _levenshtein_norm(q_events, seg_events)
    f["event_order_match"] = float(all(e in seg_events for e in q_events))  # max_gap=0, 1 token
    f["cos_text_caption"] = _cosine(vecs[QueryVectorKey.text_to_text_emb], vectors.text_emb)
    f["cos_text_video_wrist"] = _cosine(
        vecs[QueryVectorKey.text_to_video_wrist], vectors.video_emb_wrist
    )
    f["cos_text_video_third"] = cos_third
    f["cos_motion_canonical"] = cos_motion
    # cos_video_video_wrist / cos_motion_robot stay 0.0: no example video, no robot query key.
    if payload.ts_match is not None:
        m = payload.ts_match
        f["subseq_dtw_canonical"] = m.distance
        f["subseq_dtw_force"] = m.channel_distances["total_normal_force_n"]
        f["xcorr_peak_force"] = m.xcorr_peak["total_normal_force_n"]
        f["duration_ratio"] = round(
            (m.match_end_sec - m.match_start_sec) / (MOTIF_DURATION_SEC), 6
        )  # query rows / 50 = motif duration
    p = seg.params
    f["delta_mass_abs"] = round(
        abs(p.object_mass_kg - float(LOG_PARAM_TARGETS["object_mass_kg"])), 6
    )
    f["delta_friction_abs"] = round(
        abs(p.surface_friction - float(LOG_PARAM_TARGETS["surface_friction"])), 6
    )
    f["robot_model_exact"] = float(p.robot_model == LOG_PARAM_TARGETS["robot_model"])
    f["ctrl_mode_exact"] = float(p.ctrl_mode.value == LOG_PARAM_TARGETS["ctrl_mode"])
    f["task_type_exact"] = float(p.task_type == LOG_PARAM_TARGETS["task_type"])
    for name, path in ITEM_STATIC_FEATURE_SOURCES.items():
        obj: Any = seg
        for part in path.split("."):
            obj = getattr(obj, part)
        f[name] = float(obj)
    f["cross_modal_gap_text_video_vs_motion"] = (
        round(abs(cos_third - cos_motion), 6) if has_video else 0.0
    )
    f["rrf_rank_score"] = payload.rrf_score
    f["channel_hit_count"] = float(payload.channel_hit_count)
    f["has_video_emb"] = float(has_video)
    f["has_robot_emb"] = float(payload.has_robot_emb)
    f["has_dtw"] = float(has_dtw)
    f["has_query_text"] = 1.0
    f["has_param_targets"] = 1.0
    f["has_example_video"] = 0.0
    return f


def query_log_record(waveform: F32) -> QueryLogRecord:
    text = QUERY_TEXTS["ja_numeric_filter_drop"]
    assert text is not None
    plan = logged_plan(waveform)
    return QueryLogRecord(
        query_id=QUERY_ID,
        timestamp=LOG_TIMESTAMP,  # pyright: ignore[reportArgumentType]
        ranking_profile=plan.ranking_profile,
        plan=plan,
        vector_keys=tuple(LOG_VECTOR_DIMS),
        query_vectors_ref=f"{PLACEHOLDER_ROOT}/{QUERY_VECTORS_REL}",
        param_targets=dict(LOG_PARAM_TARGETS),
        query_text=text,
        query_hash=query_hash_of(text),
        manifest_feature_spec_hash=feature_spec_hash(),
        model_version=LOG_MODEL_VERSION,
    )


def feature_logs(payloads: Sequence[CandidatePayload]) -> list[FeatureLog]:
    specs = candidate_specs()
    logs: list[FeatureLog] = []
    for i, (payload, spec) in enumerate(zip(payloads, specs, strict=True)):
        logs.append(
            FeatureLog.model_validate(
                {
                    "query_id": QUERY_ID,
                    "ranking_profile": RankingProfile.scene_discovery.value,
                    "candidate_id": payload.segment_id,
                    "features": candidate_features(payload),
                    "rank_pre_postprocess": spec.rank_pre_postprocess,
                    "rank_displayed": spec.rank_displayed,
                    "candidate": payload.inputs().model_dump(mode="json"),
                    "model_version": LOG_MODEL_VERSION,
                    "timestamp": f"2026-11-27T00:00:{i + 1:02d}Z",
                }
            )
        )
    return logs


# ------------------------------------------------------------------------------------------
# Orchestration, hashing, manifest
# ------------------------------------------------------------------------------------------


def _dump_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# Fixture directories written by hand (or by another tool); their own tests validate them.
HAND_CURATED_DIRS = ("phase4", "vlm", "er")


def _tracked_files(root: Path) -> list[Path]:
    """Every generated file, sorted; ``MANIFEST.json``, the hand-written ``README.md``, dotfiles
    (``.gitkeep``) and the hand-curated top-level directories are excluded."""
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.name not in ("MANIFEST.json", "README.md")
        and not p.name.startswith(".")
        and p.relative_to(root).parts[0] not in HAND_CURATED_DIRS
    ]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def zarr_array_content_hashes(zarr_path: Path) -> dict[str, str]:
    """sha256 of each decoded array's little-endian bytes (``<name>`` or ``<group>/<name>``)."""
    out: dict[str, str] = {}
    root = zarr.open_group(str(zarr_path), mode="r")  # pyright: ignore[reportUnknownMemberType]
    names = [
        *ZARR_ARRAY_NAMES,
        *[f"{ZARR_FRAME_TIMESTAMPS_GROUP}/{c}" for c in CAMERAS],
    ]
    for name in names:
        arr = root[name]
        assert isinstance(arr, zarr.Array)
        data = np.ascontiguousarray(arr[...])
        out[name] = hashlib.sha256(
            data.astype(data.dtype.newbyteorder("<"), copy=False).tobytes()
        ).hexdigest()
    return out


def build_manifest(root: Path) -> dict[str, Any]:
    files = {p.relative_to(root).as_posix(): _sha256_file(p) for p in _tracked_files(root)}
    zarr_hashes: dict[str, dict[str, str]] = {}
    for p in sorted(root.glob("episodes/*/telemetry.zarr")):
        zarr_hashes[p.relative_to(root).as_posix()] = zarr_array_content_hashes(p)
    return {
        "generator": "scripts/make_fixtures.py",
        "generator_version": GENERATOR_VERSION,
        "seed": SEED,
        "placeholder_uri_root": PLACEHOLDER_ROOT,
        "hash_algorithm": "sha256",
        "notes": (
            "files: sha256 of raw bytes of every generated file (every file inside the .zarr "
            "directory included). zarr_array_content_sha256: sha256 of decoded little-endian array "
            "bytes, a toolchain-drift diagnostic (codec drift changes files but not content)."
        ),
        "files": files,
        "zarr_array_content_sha256": zarr_hashes,
    }


def generate(out: Path) -> dict[str, Any]:
    """Generate the whole fixture tree into ``out`` and return the manifest (also written)."""
    out.mkdir(parents=True, exist_ok=True)
    records: list[EpisodeRecord] = []
    segments: list[SegmentDocument] = []
    waveform: NDArray[np.float32] | None = None

    for plan in PLANS:
        rng = _plan_rng(plan)
        t, canonical = synth_canonical(plan, rng)
        rec = episode_record(plan)
        records.append(rec)
        events = resolve_events(plan, canonical)
        segments += segment_documents(plan, rec, canonical, events, rng)
        if plan.index == 0:
            raw = synth_raw(plan, t, canonical, rng)
            summary = synth_contact_summary(canonical)
            frames = frame_timestamps(t, plan.duration_sec)
            ep_dir = out / "episodes" / plan.episode_id
            ep_dir.mkdir(parents=True, exist_ok=True)
            write_telemetry_zarr(
                ep_dir / "telemetry.zarr", plan, t, canonical, raw, summary, frames
            )
            _dump_json(ep_dir / "ground_truth.json", ground_truth(plan, canonical, events))
            c50 = to_50hz(canonical)
            m0 = round(MOTIF_START_SEC * 50.0)
            waveform = c50[m0 : m0 + round(MOTIF_DURATION_SEC * 50.0)]

    assert waveform is not None
    _dump_json(out / "catalog" / "episodes.json", [r.model_dump(mode="json") for r in records])
    _dump_json(out / "catalog" / "segments.json", [s.model_dump(mode="json") for s in segments])
    for stem, plan_doc in search_plans(waveform).items():
        _dump_json(
            out / "plans" / f"{stem}.json",
            plan_doc.model_dump(mode="json", by_alias=True, exclude_none=True),
        )
    _dump_json(out / "plan_queries.json", QUERY_TEXTS)
    payloads = candidate_payloads(segments)
    dump_kw: dict[str, Any] = {"mode": "json", "by_alias": True}
    _dump_json(out / "payloads.json", [p.model_dump(**dump_kw) for p in payloads])
    _dump_json(out / "logs" / "query_log.json", query_log_record(waveform).model_dump(**dump_kw))
    _dump_json(
        out / "logs" / "feature_logs.json",
        [fl.model_dump(**dump_kw) for fl in feature_logs(payloads)],
    )
    _dump_json(
        out / QUERY_VECTORS_REL,
        {
            "query_id": QUERY_ID,
            "dtype": "float16",
            "vectors": {k.value: v for k, v in query_vectors().items()},
        },
    )
    _dump_json(out / "index_manifest.json", index_manifest(len(segments)).model_dump(mode="json"))

    manifest = build_manifest(out)
    _dump_json(out / "MANIFEST.json", manifest)
    return manifest


def check(committed: Path) -> list[str]:
    """Regenerate into a temp dir; return a list of differences vs ``committed`` (empty = OK)."""
    problems: list[str] = []
    manifest_path = committed / "MANIFEST.json"
    if not manifest_path.is_file():
        return [f"missing {manifest_path}"]
    expected: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="robosearch-fixtures-") as tmp:
        fresh = generate(Path(tmp))
    for key in ("generator_version", "seed"):
        if fresh[key] != expected.get(key):
            problems.append(f"{key}: committed {expected.get(key)!r} != regenerated {fresh[key]!r}")
    problems += _diff_hashes("files", expected.get("files", {}), fresh["files"])
    for zname, fresh_arrays in fresh["zarr_array_content_sha256"].items():
        old = expected.get("zarr_array_content_sha256", {}).get(zname, {})
        problems += _diff_hashes(f"zarr content {zname}", old, fresh_arrays)

    # The committed tree must also match its own manifest (guards hand edits).
    on_disk = {
        p.relative_to(committed).as_posix(): _sha256_file(p) for p in _tracked_files(committed)
    }
    problems += _diff_hashes("on-disk vs MANIFEST.json", expected.get("files", {}), on_disk)
    return problems


def _diff_hashes(label: str, old: dict[str, str], new: dict[str, str]) -> list[str]:
    msgs: list[str] = []
    for k in sorted(set(old) | set(new)):
        if k not in new:
            msgs.append(f"{label}: {k} missing in the new side")
        elif k not in old:
            msgs.append(f"{label}: {k} unexpected in the new side")
        elif old[k] != new[k]:
            msgs.append(f"{label}: {k} hash differs")
    return msgs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic RoboSearch fixtures.")
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"), help="output dir")
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate into a temp dir and fail (exit 1) if hashes differ from MANIFEST.json",
    )
    args = parser.parse_args(argv)
    out: Path = args.out
    if args.check:
        problems = check(out)
        if problems:
            for msg in problems:
                print(f"MISMATCH {msg}", file=sys.stderr)
            return 1
        print(f"fixtures in {out} match MANIFEST.json")
        return 0
    # Regenerate only generated paths; keep unrelated files such as .gitkeep.
    for sub in ("episodes", "catalog", "plans", "logs"):
        shutil.rmtree(out / sub, ignore_errors=True)
    manifest = generate(out)
    print(f"wrote {len(manifest['files'])} files to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
