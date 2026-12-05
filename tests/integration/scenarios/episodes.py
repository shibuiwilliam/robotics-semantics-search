"""Declarative episode table of the planted corpus (the PLANTED FACTS; see scenarios.yaml).

Rules that keep the facts clean (verified by ``test_scenarios_selfcheck.py``):

* background content never uses a query word of any scenario, any ``FORCE_SPIKE_*``,
  ``TANGENTIAL_SLIP``, ``OBJECT_DROP``, ``COLLISION_UNEXPECTED`` or ``GRASP_LOSS`` token, or a SAX
  letter above ``c``;
* background mass is outside [1, 3] kg and outside the S1/S3 bands, background stability is at
  most 0.85, no background episode is a drop failure;
* a scenario episode's non-payload segments are neutral (no events, neutral caption);
* params are flattened onto every segment of an episode (so a parameter filter selects whole
  episodes), content (events, captions, SAX, concepts) is per segment;
* ``mjcf_entities`` are per EPISODE and follow the real lake convention (``EpSpec.entities``; read
  from ``model.xml`` by ``pipeline/_annotate/entities.py``): the target body ``object_<shape>``
  (ADR-0021 D-3), the surface ``table_top``, then environment bodies such as ``obstacle_1``. The
  router turns a shape word into an exact ``mjcf_entities`` filter on these names (ADR-0021 D-11),
  so the S1 box and S4 cylinder episodes carry ``object_box`` / ``object_cylinder``; every other
  episode uses a shape no scenario query names.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final

import numpy as np

BG_EVENT_TOKENS: Final[tuple[str, ...]] = (
    "CONTACT_START",
    "CONTACT_END",
    "GRASP_ACQUIRED",
    "TORQUE_SATURATION",
    "JOINT_LIMIT_HIT",
)

TABLE_ENTITY: Final = "table_top"
DEFAULT_ENTITIES: Final[tuple[str, ...]] = ("object_capsule", TABLE_ENTITY)
BOX_ENTITIES: Final[tuple[str, ...]] = ("object_box", TABLE_ENTITY)
CYLINDER_ENTITIES: Final[tuple[str, ...]] = ("object_cylinder", TABLE_ENTITY)
BACKGROUND_ENTITIES: Final[tuple[tuple[str, ...], ...]] = (
    ("object_sphere", TABLE_ENTITY),
    ("object_capsule", TABLE_ENTITY),
    ("object_ellipsoid", TABLE_ENTITY),
)

_PHASES: Final[tuple[str, ...]] = (
    "APPROACH",
    "CONTACT",
    "GRASP_LIFT",
    "MANIPULATE",
    "RELEASE",
    "RECOVERY",
)


@dataclass(frozen=True)
class SegSpec:
    start: float
    end: float
    seg_type: str = "sliding_2s"
    phase: str | None = None
    over: Mapping[str, object] = field(default_factory=lambda: {})
    concepts: Mapping[str, str] = field(default_factory=lambda: {})


@dataclass(frozen=True)
class EpSpec:
    ref: str  # six characters: S01E01 / BG0001
    scenario: str
    role: str
    params: Mapping[str, object]
    segs: tuple[SegSpec, ...]
    wrist: bool = False
    third: bool = False
    robot: bool = False
    background: bool = False
    entities: tuple[str, ...] = DEFAULT_ENTITIES  # per episode, like model.xml


def _segments(
    n_sliding: int,
    n_phase: int,
    payload: Mapping[int, tuple[Mapping[str, object], Mapping[str, str]]],
) -> tuple[SegSpec, ...]:
    """``n_sliding`` sliding_2s windows (stride 0.5 s) then ``n_phase`` event_phase segments that
    tile the episode; ``payload[k]`` = (overrides, concepts) of sliding window ``k``."""
    segs: list[SegSpec] = []
    for k in range(n_sliding):
        over, concepts = payload.get(k, ({}, {}))
        segs.append(SegSpec(0.5 * k, 0.5 * k + 2.0, over=over, concepts=concepts))
    total = 0.5 * (n_sliding - 1) + 2.0
    for j in range(n_phase):
        segs.append(
            SegSpec(
                total * j / n_phase,
                total * (j + 1) / n_phase,
                seg_type="event_phase",
                phase=_PHASES[j % len(_PHASES)],
            )
        )
    return tuple(segs)


# ------------------------------------------------------------------------------- background
def background_params(rng: np.random.Generator) -> dict[str, object]:
    success = bool(rng.random() < 0.6)
    low_mass = bool(rng.random() < 0.5)
    mass = float(rng.uniform(0.2, 0.9)) if low_mass else float(rng.uniform(3.5, 5.0))
    stability = float(rng.uniform(0.55, 0.85)) if success else float(rng.uniform(0.2, 0.6))
    return {
        "robot_model": str(rng.choice(["franka_panda", "ur5e_2f85"])),
        "task_type": str(rng.choice(["pick_and_place", "insertion", "polishing"])),
        "object_mass_kg": round(mass, 3),
        "surface_friction": round(float(rng.uniform(0.05, 1.2)), 3),
        "ctrl_mode": str(rng.choice(["position", "velocity", "torque", "impedance"])),
        "lighting_preset": str(rng.choice(["default", "bright", "dim"])),
        "task_success": success,
        "failure_mode": "none" if success else "timeout",
        "physics_stability_score": round(stability, 3),
    }


def background_segments(duration_sec: float) -> tuple[SegSpec, ...]:
    n = int((duration_sec - 2.0) / 0.5) + 1
    return _segments(n, 3, {})


# ------------------------------------------------------------------------------- S1
_S1_PAYLOAD_K = 2


def _s1_content() -> dict[str, object]:
    return {
        "event_sequence_tokens": "CONTACT_START GRASP_ACQUIRED GRASP_LOSS OBJECT_DROP",
        "auto_caption_en": "Arm: heavy box drop at low friction",
        "auto_caption_ja": "アーム、低摩擦で重い箱を落とした",
        "sensor_stats.peak_contact_force_n": 30.0,
        "sensor_stats.peak_slip_velocity_mps": 0.08,
    }


def _s1_episode(
    ref: str,
    role: str,
    params: Mapping[str, object],
    *,
    n_sliding: int = 4,
    n_phase: int = 1,
    lookalike: bool = False,
) -> EpSpec:
    payload: dict[int, tuple[Mapping[str, object], Mapping[str, str]]] = {
        _S1_PAYLOAD_K: (_s1_content(), {"text_emb": "heavy_box_drop"})
    }
    if lookalike:
        payload[3] = (
            {
                "auto_caption_en": "Resting box beside the pallet",
                "auto_caption_ja": "パレットの横で静止する物体",
            },
            {},
        )
    return EpSpec(
        ref, "S1", role, params, _segments(n_sliding, n_phase, payload), entities=BOX_ENTITIES
    )


# Calibrated "heavy" band of configs/search/router.yaml (qualifiers.heavy.gte = p75 of the DR mass
# spec); the router-pinning scenario test asserts the plan carries exactly this bound.
HEAVY_MASS_GTE_KG: Final = 0.65

_S1_HIT_PARAMS: Final[dict[str, object]] = {
    "object_mass_kg": 3.6,
    "surface_friction": 0.15,
    "task_success": False,
    "failure_mode": "drop",
    "physics_stability_score": 0.55,
}


def _s1() -> list[EpSpec]:
    p = _S1_HIT_PARAMS
    return [
        _s1_episode(
            "S01E01",
            "HIT: Franka, mass 3.6, friction 0.15, drop failure",
            p,
            n_sliding=8,
            n_phase=2,
            lookalike=True,
        ),
        _s1_episode(
            "S01E02",
            "negative: identical but friction 0.3001 (just above the 0.3 cap)",
            {**p, "surface_friction": 0.3001},
        ),
        _s1_episode(
            "S01E03",
            "negative: identical but mass one ulp below the 0.65 kg 'heavy' floor",
            {**p, "object_mass_kg": math.nextafter(HEAVY_MASS_GTE_KG, 0.0)},
        ),
        _s1_episode(
            "S01E04",
            "negative: identical but robot ur5e_2f85",
            {**p, "robot_model": "ur5e_2f85"},
        ),
        _s1_episode(
            "S01E05",
            "negative: identical but recovered (task_success true, failure none)",
            {**p, "task_success": True, "failure_mode": "none", "physics_stability_score": 0.7},
        ),
    ]


# ------------------------------------------------------------------------------- S2
_S2_PARAMS: Final[dict[str, object]] = {
    "object_mass_kg": 0.8,
    "surface_friction": 0.45,
    "task_success": False,
    "failure_mode": "slip",
    "physics_stability_score": 0.6,
}


def _s2_episode(
    ref: str,
    role: str,
    events: str,
    en: str,
    ja: str,
    sax_force: str,
    motion: str | None,
    peak_force: float = 55.0,
) -> EpSpec:
    over: dict[str, object] = {
        "event_sequence_tokens": events,
        "auto_caption_en": en,
        "auto_caption_ja": ja,
        "sax_tokens_force": sax_force,
        "sensor_stats.peak_contact_force_n": peak_force,
        "sensor_stats.peak_slip_velocity_mps": 0.09,
    }
    concepts = {} if motion is None else {"motion_sensor_emb_canonical": motion}
    payload = {2: (over, concepts)}
    return EpSpec(ref, "S2", role, _S2_PARAMS, _segments(8, 2, payload))


def _s2() -> list[EpSpec]:
    spike = "Force spike then tangential slip"
    spike_ja = "力覚スパイクの直後に滑りが発生"
    sax = "efg fgh ghh"
    return [
        _s2_episode(
            "S02E01",
            "match: spike and slip adjacent (gap 0)",
            "CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP CONTACT_END",
            spike,
            spike_ja,
            sax,
            "spike_slip",
        ),
        _s2_episode(
            "S02E02",
            "match: one token between (gap 1)",
            "FORCE_SPIKE_Z GRASP_ACQUIRED TANGENTIAL_SLIP CONTACT_END",
            spike,
            spike_ja,
            sax,
            "spike_slip",
        ),
        _s2_episode(
            "S02E03",
            "match: two tokens between (gap 2 = the slop, boundary exact)",
            "FORCE_SPIKE_Z GRASP_ACQUIRED CONTACT_END TANGENTIAL_SLIP",
            spike,
            spike_ja,
            sax,
            "spike_slip",
        ),
        _s2_episode(
            "S02E04",
            "negative twin: three tokens between (gap = slop + 1)",
            "FORCE_SPIKE_Z GRASP_ACQUIRED CONTACT_END TORQUE_SATURATION TANGENTIAL_SLIP",
            spike,
            spike_ja,
            sax,
            "spike_slip",
        ),
        _s2_episode(
            "S02E05",
            "negative twin: REVERSED order (slip, then spike)",
            "CONTACT_START TANGENTIAL_SLIP FORCE_SPIKE_Z CONTACT_END",
            "Tangential slip then force spike",
            "滑りの後に力覚スパイクが発生",
            sax,
            "slip_spike",
        ),
        _s2_episode(
            "S02E06",
            "negative: wrong axis (FORCE_SPIKE_X, not Z) then slip",
            "CONTACT_START FORCE_SPIKE_X TANGENTIAL_SLIP CONTACT_END",
            "Lateral force spike then tangential slip",
            "横方向の力覚スパイクの後に滑りが発生",
            "abb bbc",
            None,
            peak_force=18.0,
        ),
        _s2_episode(
            "S02E07",
            "chain spike, slip, drop with 2 tokens between each pair (per-gap match, total 4)",
            "FORCE_SPIKE_Z GRASP_ACQUIRED CONTACT_END TANGENTIAL_SLIP CONTACT_START "
            "JOINT_LIMIT_HIT OBJECT_DROP",
            "Force spike, tangential slip, then drop chain",
            "力覚スパイク、滑り、落下の連鎖",
            "efg ghh",
            "spike_slip",
        ),
    ]


# ------------------------------------------------------------------------------- S3
def _s3() -> list[EpSpec]:
    table: list[tuple[str, str, float, float]] = [
        ("S03E01", "IN: mass exactly at gte 1.0", 1.0, 0.4),
        ("S03E02", "IN: mass exactly at lte 3.0", 3.0, 0.4),
        ("S03E03", "IN: friction exactly at gte 0.2", 2.0, 0.2),
        ("S03E04", "IN: friction exactly at lte 0.6", 2.0, 0.6),
        ("S03E05", "OUT: mass one ulp below 1.0", math.nextafter(1.0, 0.0), 0.4),
        ("S03E06", "OUT: mass one ulp above 3.0", math.nextafter(3.0, math.inf), 0.4),
        ("S03E07", "OUT: friction one ulp below 0.2", 2.0, math.nextafter(0.2, 0.0)),
        ("S03E08", "OUT: friction one ulp above 0.6", 2.0, math.nextafter(0.6, math.inf)),
    ]
    return [
        EpSpec(
            ref,
            "S3",
            role,
            {"object_mass_kg": mass, "surface_friction": friction},
            _segments(1, 1, {}),
        )
        for ref, role, mass, friction in table
    ]


# ------------------------------------------------------------------------------- S4
_NMS_EN = "Tilted metal cylinder wobbles in the hand"
_NMS_JA = "傾いた金属の円柱が手の中で揺れる"


def _s4_over(anomaly: float) -> dict[str, object]:
    return {
        "auto_caption_en": _NMS_EN,
        "auto_caption_ja": _NMS_JA,
        "sensor_stats.anomaly_score": anomaly,
    }


def _s4() -> list[EpSpec]:
    params: dict[str, object] = {"lighting_preset": "nms_lab"}
    anomalies = {2: 0.85, 3: 0.95, 4: 0.85, 5: 0.6}
    e01 = _segments(8, 0, {k: (_s4_over(a), {}) for k, a in anomalies.items()})
    e02 = (
        SegSpec(0.0, 5.0, "event_phase", "APPROACH", _s4_over(0.95)),
        SegSpec(2.0, 10.0, "event_phase", "MANIPULATE", _s4_over(0.85)),
    )
    e03 = (
        SegSpec(0.0, 5.0, "event_phase", "APPROACH", _s4_over(0.95)),
        SegSpec(1.9, 10.0, "event_phase", "MANIPULATE", _s4_over(0.85)),
    )
    e04 = (
        SegSpec(1.0, 3.0, over=_s4_over(0.85)),
        SegSpec(1.5, 3.5, over=_s4_over(0.95)),
    )
    return [
        EpSpec(
            "S04E01",
            "S4",
            "near-duplicate sliding windows (stride 0.5 s) around one anomaly",
            params,
            e01,
            entities=CYLINDER_ENTITIES,
        ),
        EpSpec(
            "S04E02",
            "S4",
            "phase pair with IoU exactly 0.3 (both must survive)",
            params,
            e02,
            entities=CYLINDER_ENTITIES,
        ),
        EpSpec(
            "S04E03",
            "S4",
            "phase pair with IoU 0.31 (the lower one must collapse)",
            params,
            e03,
            entities=CYLINDER_ENTITIES,
        ),
        EpSpec(
            "S04E04",
            "S4",
            "other episode: window identical to S04E01:003 (both survive)",
            params,
            e04,
            entities=CYLINDER_ENTITIES,
        ),
    ]


# ------------------------------------------------------------------------------- S5
def _s5_episode(
    ref: str,
    role: str,
    params: Mapping[str, object],
    over: Mapping[str, object],
    concepts: Mapping[str, str],
    entities: tuple[str, ...] = DEFAULT_ENTITIES,
) -> EpSpec:
    return EpSpec(
        ref, "S5", role, params, _segments(8, 2, {2: (over, concepts)}), entities=entities
    )


def _s5() -> list[EpSpec]:
    collision: dict[str, object] = {
        "event_sequence_tokens": "CONTACT_START COLLISION_UNEXPECTED CONTACT_END",
        "auto_caption_en": "UR5e arm hits an unexpected obstacle: collision at joint three",
        "auto_caption_ja": "UR5eが予期しない障害物に衝突した",
        "sensor_stats.peak_contact_force_n": 80.0,
    }
    base: dict[str, object] = {
        "robot_model": "ur5e_2f85",
        "object_mass_kg": 0.6,
        "surface_friction": 0.8,
        "task_success": False,
        "failure_mode": "collision",
        "physics_stability_score": 0.45,
    }
    obstacle = (*DEFAULT_ENTITIES, "obstacle_1")
    return [
        _s5_episode(
            "S05E01",
            "HIT: UR5e collision",
            base,
            collision,
            {"text_emb": "ur5e_collision"},
            obstacle,
        ),
        _s5_episode(
            "S05E02",
            "negative: identical content but Franka (robot filter)",
            {**base, "robot_model": "franka_panda"},
            collision,
            {"text_emb": "ur5e_collision"},
            obstacle,
        ),
        _s5_episode(
            "S05E03",
            "negative: UR5e, caption says collision but no event (lexical-only lookalike)",
            {**base, "task_success": True, "failure_mode": "none", "physics_stability_score": 0.7},
            {
                "auto_caption_en": "Collision check passed: clear path to the tray",
                "auto_caption_ja": "衝突チェック通過、トレイまで経路は空き",
            },
            {},
        ),
    ]


# ------------------------------------------------------------------------------- S6
def _s6() -> list[EpSpec]:
    clean: list[tuple[str, str, dict[str, object]]] = [
        (
            "S06E01",
            "CLEAN: franka, mass 0.6, position, stability exactly 0.90",
            {
                "robot_model": "franka_panda",
                "object_mass_kg": 0.6,
                "ctrl_mode": "position",
                "physics_stability_score": 0.90,
            },
        ),
        (
            "S06E02",
            "CLEAN: ur5e, mass 0.4, velocity, stability 0.95",
            {
                "robot_model": "ur5e_2f85",
                "object_mass_kg": 0.4,
                "ctrl_mode": "velocity",
                "physics_stability_score": 0.95,
            },
        ),
        (
            "S06E03",
            "CLEAN: franka, mass 4.0, impedance, stability 0.98",
            {
                "robot_model": "franka_panda",
                "object_mass_kg": 4.0,
                "ctrl_mode": "impedance",
                "physics_stability_score": 0.98,
            },
        ),
        (
            "S06E04",
            "CLEAN: ur5e, mass 0.8, torque, stability 0.99",
            {
                "robot_model": "ur5e_2f85",
                "object_mass_kg": 0.8,
                "ctrl_mode": "torque",
                "physics_stability_score": 0.99,
            },
        ),
        (
            "S06E05",
            "negative: successful but stability one ulp below 0.90",
            {"object_mass_kg": 0.7, "physics_stability_score": math.nextafter(0.9, 0.0)},
        ),
        (
            "S06E06",
            "negative: stability 0.99 but FAILED (timeout): excluded by the hard filter",
            {
                "object_mass_kg": 0.7,
                "task_success": False,
                "failure_mode": "timeout",
                "physics_stability_score": 0.99,
            },
        ),
    ]
    return [EpSpec(ref, "S6", role, p, _segments(8, 2, {})) for ref, role, p in clean]


# ------------------------------------------------------------------------------- S7
def _s7() -> list[EpSpec]:
    params: dict[str, object] = {"lighting_preset": "presence_lab"}
    unrendered = tuple(
        SegSpec(
            0.5 * k,
            0.5 * k + 2.0,
            over={
                "auto_caption_en": "Gripper closes on the tray",
                "auto_caption_ja": "グリッパがトレイを掴む",
            },
            concepts={"text_emb": "gripper_view", "motion_sensor_emb_robot": "ur5e_arm_motion"},
        )
        for k in range(3)
    )
    rendered = tuple(
        SegSpec(
            0.5 * k,
            0.5 * k + 2.0,
            over={
                "auto_caption_en": "Gripper view of the tray",
                "auto_caption_ja": "トレイのグリッパ視点",
            },
            concepts={
                "text_emb": "gripper_view",
                "video_emb_wrist": "wrist_gripper_view",
                "video_emb_third_person": "third_gripper_view",
            },
        )
        for k in range(3)
    )
    return [
        EpSpec(
            "S07E01",
            "S7",
            "UNRENDERED: no video vectors, has a robot embedding",
            params,
            unrendered,
            robot=True,
        ),
        EpSpec(
            "S07E02",
            "S7",
            "RENDERED: wrist+third video, NULL robot embedding",
            params,
            rendered,
            wrist=True,
            third=True,
        ),
    ]


def planted_episodes() -> list[EpSpec]:
    return [*_s1(), *_s2(), *_s3(), *_s4(), *_s5(), *_s6(), *_s7()]
