"""Pure-Python builders of Phase 6 ``SegmentDocument`` s (ADR-0021 D-2, D-3, D-8, D-13).

Importable as ``tests.p6_fixtures``; shared READ-ONLY by the P6-C1 (backends), P6-C4 / P6-C5
(search) and P6-D1 (API) tests. Owned by the architect (P6-03): ask for a change instead of
editing it, so every consumer keeps seeing the same corpus.

Everything is deterministic and needs no numpy, no model and no file: vectors are derived from
sha256 of a key and rounded to the float16 grid (so a backend returns them exactly as fed).
Vector dimensions default to the committed contract fixture manifest (``tests/fixtures``: text
16, every other field 8). Entity names follow ADR-0021 D-3: the target ``object_<shape>``, the
surface ``table_top``, then the environment parts of the scenario. The order of the parts after
``table_top`` is this module's choice; tests must not rely on it (use
``schemas.object_entity`` for the target).
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Any, Final

from robosearch.schemas import (
    LIST_FILTERABLE_FIELDS,
    FailureMode,
    RangeFilter,
    SegmentDocument,
)

__all__ = [
    "CONFUSABLE_ENTITIES",
    "ENVIRONMENT_PARTS",
    "FAILURE_MODE_OF_TASK",
    "FIXTURE_DIMS",
    "OBJECT_ENTITIES",
    "ROBOT_MODELS",
    "SHAPES",
    "STACK_SHAPES",
    "TABLE_ENTITY",
    "TASK_TYPES",
    "P6Episode",
    "confusable_segments",
    "entities_for",
    "episode_segments",
    "list_filter_matches",
    "make_p6_segment",
    "p6_corpus",
    "p6_episode_id",
    "p6_episodes",
]

ROBOT_MODELS: Final[tuple[str, ...]] = ("franka_panda", "ur5e_2f85")
TASK_TYPES: Final[tuple[str, ...]] = (
    "pick_and_place",
    "lift_and_hold_with_disturbance",
    "cluttered_pick",
    "bin_place",
    "shelf_place",
    "stack",
    "push_slide",
)
SHAPES: Final[tuple[str, ...]] = ("box", "cylinder", "sphere", "capsule", "ellipsoid")
STACK_SHAPES: Final[tuple[str, ...]] = ("box", "cylinder")  # D-2: stack targets
OBJECT_ENTITIES: Final[tuple[str, ...]] = tuple(f"object_{s}" for s in SHAPES)
TABLE_ENTITY: Final[str] = "table_top"
ENVIRONMENT_PARTS: Final[tuple[str, ...]] = (
    "bin",
    "shelf_board",
    "obstacle_1",
    "obstacle_2",
    "distractor_1",
    "distractor_2",
    "distractor_3",
    "distractor_4",
    "distractor_5",
    "stack_base_1",
    "stack_base_2",
)
CONFUSABLE_ENTITIES: Final[tuple[str, ...]] = ("object_box_2", "Object_box")
"""Valid entity names that an ``eq: object_box`` filter must NOT match (D-8 contract tests)."""

FAILURE_MODE_OF_TASK: Final[Mapping[str, FailureMode]] = {
    "pick_and_place": FailureMode.slip,
    "lift_and_hold_with_disturbance": FailureMode.drop,
    "cluttered_pick": FailureMode.collision,
    "bin_place": FailureMode.timeout,
    "shelf_place": FailureMode.timeout,
    "stack": FailureMode.drop,
    "push_slide": FailureMode.drop,
}
"""A representative failure mode per scenario (one of the D-2 mappings) for failed episodes."""

FIXTURE_DIMS: Final[Mapping[str, int]] = {
    "text_emb": 16,
    "video_emb_wrist": 8,
    "video_emb_third_person": 8,
    "motion_sensor_emb_canonical": 8,
    "motion_sensor_emb_robot": 8,
}
"""Vector dims of the committed contract fixture manifest (``tests/fixtures``)."""

_EPISODE_ID_PREFIX: Final[str] = "01JF6P6Z00000000000"  # 19 chars; + 7 digits = 26 (ULID)

_TASK_EN: Final[Mapping[str, str]] = {
    "pick_and_place": "pick and place",
    "lift_and_hold_with_disturbance": "lift and hold under a disturbance",
    "cluttered_pick": "pick from a cluttered table",
    "bin_place": "bin placement",
    "shelf_place": "shelf placement",
    "stack": "stacking",
    "push_slide": "push-and-slide",
}
_TASK_JA: Final[Mapping[str, str]] = {
    "pick_and_place": "ピックアンドプレース",
    "lift_and_hold_with_disturbance": "外乱下での持ち上げ保持",
    "cluttered_pick": "散らかったテーブルからのピック",
    "bin_place": "ビンへの配置",
    "shelf_place": "棚への配置",
    "stack": "積み上げ",
    "push_slide": "押し滑らせ",
}
_SHAPE_JA: Final[Mapping[str, str]] = {
    "box": "箱",
    "cylinder": "円柱",
    "sphere": "球体",
    "capsule": "カプセル",
    "ellipsoid": "楕円体",
}
_EVENTS_OF_FAILURE: Final[Mapping[FailureMode, str]] = {
    FailureMode.none: "CONTACT_START GRASP_ACQUIRED CONTACT_END",
    FailureMode.slip: "CONTACT_START GRASP_ACQUIRED FORCE_SPIKE_Z TANGENTIAL_SLIP GRASP_LOSS",
    FailureMode.drop: "CONTACT_START GRASP_ACQUIRED GRASP_LOSS OBJECT_DROP",
    FailureMode.collision: "CONTACT_START COLLISION_UNEXPECTED",
    FailureMode.timeout: "CONTACT_START GRASP_ACQUIRED",
    FailureMode.divergence: "CONTACT_START",
}


def p6_episode_id(n: int) -> str:
    """A valid ULID for Phase 6 fixture episode ``n`` (0..9,999,999); disjoint from the ids of
    ``tests/integration/contract_support.episode_id_of``."""
    if not 0 <= n <= 9_999_999:
        raise ValueError(f"episode number out of range: {n}")
    return f"{_EPISODE_ID_PREFIX}{n:07d}"


def entities_for(
    task_type: str,
    shape: str,
    *,
    n_obstacles: int = 0,
    n_distractors: int = 0,
    n_stack_base: int = 0,
) -> tuple[str, ...]:
    """``mjcf_entities`` of a scenario episode: target, ``table_top``, then the parts (D-3)."""
    if task_type not in TASK_TYPES:
        raise ValueError(f"unknown task_type {task_type!r}")
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}")
    if task_type == "stack" and shape not in STACK_SHAPES:
        raise ValueError(f"stack targets are {STACK_SHAPES}, got {shape!r}")
    if not (0 <= n_obstacles <= 2 and 0 <= n_distractors <= 5 and 0 <= n_stack_base <= 2):
        raise ValueError("part counts out of range (obstacles 0..2, distractors 0..5, bases 0..2)")
    if task_type != "cluttered_pick" and (n_obstacles or n_distractors):
        raise ValueError("obstacles and distractors exist only in cluttered_pick")
    if (task_type == "stack") != (n_stack_base > 0):
        raise ValueError("stack needs 1..2 stack bases; other tasks have none")
    parts: list[str] = []
    if task_type == "bin_place":
        parts.append("bin")
    elif task_type == "shelf_place":
        parts.append("shelf_board")
    parts += [f"obstacle_{i}" for i in range(1, n_obstacles + 1)]
    parts += [f"distractor_{i}" for i in range(1, n_distractors + 1)]
    parts += [f"stack_base_{i}" for i in range(1, n_stack_base + 1)]
    return (f"object_{shape}", TABLE_ENTITY, *parts)


@dataclass(frozen=True, slots=True)
class P6Episode:
    """Episode-level values of a fixture episode (all its segments share them)."""

    number: int
    robot_model: str = "franka_panda"
    task_type: str = "pick_and_place"
    shape: str = "box"
    task_success: bool = True
    surface_friction: float = 0.6
    object_mass_kg: float = 0.3
    n_obstacles: int = 0
    n_distractors: int = 0
    n_stack_base: int = 0
    n_segments: int = 3
    rendered: bool = False
    entities_override: tuple[str, ...] | None = None
    failure_mode: FailureMode | None = None  # None: FAILURE_MODE_OF_TASK on failure, else none
    tags: tuple[str, ...] = field(default=())  # free labels for tests (e.g. "twin:a"); not indexed

    @property
    def episode_id(self) -> str:
        return p6_episode_id(self.number)

    @property
    def resolved_failure_mode(self) -> FailureMode:
        if self.task_success:
            return FailureMode.none
        return self.failure_mode or FAILURE_MODE_OF_TASK[self.task_type]

    def entities(self) -> tuple[str, ...]:
        if self.entities_override is not None:
            return self.entities_override
        return entities_for(
            self.task_type,
            self.shape,
            n_obstacles=self.n_obstacles,
            n_distractors=self.n_distractors,
            n_stack_base=self.n_stack_base,
        )


def _float16(x: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", x))[0])


def _unit_vector(key: str, dim: int) -> list[float]:
    """Deterministic unit vector from ``key``, rounded to the float16 grid (fed == stored)."""
    raw: list[float] = []
    for i in range(dim):
        digest = hashlib.sha256(f"{key}:{i}".encode()).digest()
        raw.append(int.from_bytes(digest[:8], "big") / 2**63 - 1.0)
    norm = math.sqrt(sum(v * v for v in raw))
    if norm == 0.0:  # practically impossible; keep the vector non-zero
        raw, norm = [1.0] + [0.0] * (dim - 1), 1.0
    return [_float16(v / norm) for v in raw]


def _set_path(data: dict[str, Any], dotted: str, value: object) -> None:
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def make_p6_segment(
    episode: P6Episode,
    index: int = 0,
    *,
    overrides: Mapping[str, object] | None = None,
    dims: Mapping[str, int] = FIXTURE_DIMS,
) -> SegmentDocument:
    """Segment ``index`` (``sliding_2s``, start ``0.5 * index`` s) of ``episode``.

    ``overrides`` maps dotted paths (``"params.task_type"``, ``"vectors.text_emb"``) to values,
    applied last. Video vectors (and uris) exist iff ``episode.rendered``; the robot vector is
    null.
    """
    if index < 0:
        raise ValueError("index must be >= 0")
    ep_id = episode.episode_id
    start = 0.5 * index
    fm = episode.resolved_failure_mode
    outcome_en = "succeeds" if episode.task_success else f"fails ({fm.value})"
    outcome_ja = "成功" if episode.task_success else f"失敗 {fm.value}"
    robot_en = episode.robot_model.replace("_", " ")
    key = f"{ep_id}:{index}"
    rendered = episode.rendered
    data: dict[str, Any] = {
        "segment_id": f"{ep_id}:sliding_2s:{index:03d}",
        "episode_id": ep_id,
        "segment_type": "sliding_2s",
        "start_sec": start,
        "end_sec": start + 2.0,
        "phase_label": None,
        "params": {
            "robot_model": episode.robot_model,
            "task_type": episode.task_type,
            "object_mass_kg": episode.object_mass_kg,
            "surface_friction": episode.surface_friction,
            "gravity_mps2": 9.81,
            "ctrl_mode": "position",
            "lighting_preset": "default",
            "disturbance_force_n": 0.0,
            "task_success": episode.task_success,
            "failure_mode": fm.value,
            "physics_stability_score": 0.95 if episode.task_success else 0.85,
        },
        "sensor_stats": {
            "peak_contact_force_n": 10.0 + (episode.number % 7) + index,
            "mean_contact_force_n": 5.0,
            "max_joint_torque_ratio": 0.5,
            "peak_slip_velocity_mps": 0.01 if episode.task_success else 0.08,
            "ee_path_length_m": 0.3,
            "jerk_rms_mps3": 20.0,
            "power_mean_w": 10.0,
            "sensor_snr_db": 30.0,
            "anomaly_score": 0.1 if episode.task_success else 0.6,
            "torque_sat_ratio": 0.0,
            "segment_entropy": 0.5,
        },
        "auto_caption_en": (
            f"{robot_en} {_TASK_EN[episode.task_type]} with a {episode.shape}; "
            f"the episode {outcome_en}."
        ),
        "auto_caption_ja": (
            f"{episode.robot_model}による{_SHAPE_JA[episode.shape]}の"
            f"{_TASK_JA[episode.task_type]}、{outcome_ja}"
        ),
        "caption_source": "template",
        "mjcf_entities": list(episode.entities()),
        "event_sequence_tokens": _EVENTS_OF_FAILURE[fm],
        "sax_tokens_force": "abc bcd cde",
        "sax_tokens_slip": "FLAT_0" if episode.task_success else "aab abc bcd",
        "sax_tokens_torque": "FLAT_0",
        "sax_tokens_ee_vel": "bcd cde",
        "vectors": {
            "text_emb": _unit_vector(f"text:{key}", dims["text_emb"]),
            "video_emb_wrist": (
                _unit_vector(f"wrist:{key}", dims["video_emb_wrist"]) if rendered else None
            ),
            "video_emb_third_person": (
                _unit_vector(f"third:{key}", dims["video_emb_third_person"]) if rendered else None
            ),
            "motion_sensor_emb_canonical": _unit_vector(
                f"motion:{key}", dims["motion_sensor_emb_canonical"]
            ),
            "motion_sensor_emb_robot": None,
        },
        "uris": {
            "zarr_uri": f"file:///p6-lake/episodes/{ep_id}/telemetry.zarr",
            "video_wrist_uri": f"file:///p6-lake/video/{ep_id}-wrist.mp4" if rendered else None,
            "video_third_person_uri": (
                f"file:///p6-lake/video/{ep_id}-third.mp4" if rendered else None
            ),
            "video_depth_uri": None,
        },
    }
    for dotted, value in (overrides or {}).items():
        _set_path(data, dotted, value)
    return SegmentDocument.model_validate(data)


def episode_segments(
    episode: P6Episode, *, dims: Mapping[str, int] = FIXTURE_DIMS
) -> tuple[SegmentDocument, ...]:
    """All ``episode.n_segments`` overlapping ``sliding_2s`` segments of ``episode``."""
    return tuple(make_p6_segment(episode, i, dims=dims) for i in range(episode.n_segments))


@cache
def p6_episodes() -> tuple[P6Episode, ...]:
    """The fixture episode catalog (numbers are unique and stable; append, never renumber).

    * 0..13: every task type on both robots; outcome alternates (both outcomes per task across
      the two robots); shapes rotate; friction and mass cover all three bins of each axis.
    * 20..21: a robot twin (identical except ``robot_model``), tag ``twin``.
    * 30..32: a ``surface_friction`` sweep on ``push_slide`` (one per friction bin), tag
      ``friction_sweep``.
    * 40..44: a target-shape sweep on ``pick_and_place`` (all five shapes), tag ``shape_sweep``.
    * 50..51: ``cluttered_pick`` with the most parts (2 obstacles, 5 distractors) and the fewest
      (1 obstacle, 2 distractors).
    * 60: a legacy-like episode (``object_cylinder``, ``table_top`` only) on ``pick_and_place``.
    """
    frictions = (0.3, 0.7, 1.2)  # one value per friction bin (low, mid, high)
    masses = (0.08, 0.3, 1.0)  # one value per mass bin (light, medium, heavy)
    eps: list[P6Episode] = []
    n = 0
    for t, task in enumerate(TASK_TYPES):
        for r, robot in enumerate(ROBOT_MODELS):
            shapes = STACK_SHAPES if task == "stack" else SHAPES
            eps.append(
                P6Episode(
                    number=n,
                    robot_model=robot,
                    task_type=task,
                    shape=shapes[(t + r) % len(shapes)],
                    task_success=(t + r) % 2 == 0,
                    surface_friction=frictions[n % 3],
                    object_mass_kg=masses[(n // 3) % 3],
                    n_obstacles=1 if task == "cluttered_pick" else 0,
                    n_distractors=3 if task == "cluttered_pick" else 0,
                    n_stack_base=1 + r if task == "stack" else 0,
                    n_segments=3,
                    rendered=n % 4 == 0,
                )
            )
            n += 1
    eps += [
        P6Episode(
            number=20 + i,
            robot_model=robot,
            task_type="pick_and_place",
            shape="sphere",
            surface_friction=0.7,
            object_mass_kg=0.3,
            tags=("twin",),
        )
        for i, robot in enumerate(ROBOT_MODELS)
    ]
    eps += [
        P6Episode(
            number=30 + i,
            task_type="push_slide",
            shape="box",
            surface_friction=f,
            task_success=i != 2,
            tags=("friction_sweep",),
        )
        for i, f in enumerate(frictions)
    ]
    eps += [
        P6Episode(number=40 + i, task_type="pick_and_place", shape=s, tags=("shape_sweep",))
        for i, s in enumerate(SHAPES)
    ]
    eps += [
        P6Episode(
            number=50,
            task_type="cluttered_pick",
            shape="capsule",
            task_success=False,
            n_obstacles=2,
            n_distractors=5,
            n_segments=4,
        ),
        P6Episode(
            number=51,
            task_type="cluttered_pick",
            shape="ellipsoid",
            n_obstacles=1,
            n_distractors=2,
            n_segments=2,
        ),
        P6Episode(
            number=60,
            task_type="pick_and_place",
            shape="cylinder",
            n_segments=2,
            entities_override=("object_cylinder", TABLE_ENTITY),
        ),
    ]
    return tuple(eps)


@cache
def p6_corpus() -> tuple[SegmentDocument, ...]:
    """Every segment of :func:`p6_episodes`, in episode then segment order."""
    return tuple(doc for ep in p6_episodes() for doc in episode_segments(ep))


@cache
def confusable_segments() -> tuple[SegmentDocument, ...]:
    """Two segments whose entities only LOOK like ``object_box`` (``object_box_2``,
    ``Object_box``): an ``eq: object_box`` filter must return neither (D-8). Kept out of
    :func:`p6_corpus` because no real scene holds these names."""
    return tuple(
        make_p6_segment(
            P6Episode(number=90 + i, entities_override=(name, TABLE_ENTITY), n_segments=1)
        )
        for i, name in enumerate(CONFUSABLE_ENTITIES)
    )


def list_filter_matches(entities: Sequence[str], rf: RangeFilter) -> bool:
    """Oracle of the list-field filter semantics (ADR-0021 D-8) for ``mjcf_entities``.

    ``eq``: the list contains the value; ``in``: it contains at least one value; exact and
    case-sensitive. Raises ``ValueError`` for a filter on another field or with a range (a
    validated ``RangeFilter`` never carries one on a list field).
    """
    if rf.field not in LIST_FILTERABLE_FIELDS:
        raise ValueError(f"{rf.field!r} is not a list field")
    if rf.gte is not None or rf.lte is not None:
        raise ValueError("list fields take eq / in only")
    have = set(entities)
    if rf.eq is not None:
        return rf.eq in have
    return any(v in have for v in rf.in_ or ())
