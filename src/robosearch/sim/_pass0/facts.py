"""Scene facts of a Pass 0 slot: what the plan stage needs that no stored episode holds yet.

Pass 0 runs BEFORE Pass 1: the slot has no ``model.xml``, no telemetry and so no way to rebuild its
camera, its entities or the true positions later. This record is written next to the keyframe set
(``episodes/<id>/er_frames/pass0_scene_facts.json``; ``er_frames`` is a derived entry, never
fingerprinted, A-9) and holds exactly that: the camera pose and intrinsics at the render size
(lift of pixels to world points), the true position of the target and of every environment part
(diagnostics: pick on target, pick xy error, nearest entity; static path check), the place target
and its support height, the table height and the geom ids of every entity (so a stored
segmentation frame becomes entity masks, e.g. the target region, with no model).

Canonical bytes (sorted keys, compact separators, one trailing newline, no NaN, no paths, no
timestamps), so a rewrite of the same slot is byte-identical. Frame ``world``; SI units.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

__all__ = [
    "FACTS_FILE",
    "FACTS_SCHEMA",
    "SET_SLOT_KEY_FIELD",
    "CameraFact",
    "EntityFact",
    "PlaceFact",
    "SceneFacts",
    "slot_key_sha256",
]

FACTS_SCHEMA: Final = "pass0-scene-facts-v1"
FACTS_FILE: Final[str] = "pass0_scene_facts.json"
SET_SLOT_KEY_FIELD: Final[str] = "slot_key_sha256"
"""Key of the slot key in the ``meta.json`` of the Pass 0 keyframe set (published with the set)."""

_Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


class CameraFact(_Frozen):
    """Pinhole camera at the render size: ``f = (H / 2) / tan(fovy / 2)``, principal point
    ``(W / 2, H / 2)`` (``sim.camera``); ``rotation_world_from_camera`` is row-major ``(3, 3)``
    (columns = camera x, y, z axes in world axes)."""

    name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fovy_deg: FiniteFloat = Field(gt=0.0, lt=180.0)
    position_m: _Vec3
    rotation_world_from_camera: tuple[FiniteFloat, ...] = Field(min_length=9, max_length=9)


class EntityFact(_Frozen):
    """One entity body at t = 0: the target (``kind`` ``target``) or an environment part.

    ``size_m`` is the MuJoCo ``size`` of the main geom (box half-extents, cylinder (radius,
    half-height), sphere radius, bin ``(inner_half_x, inner_half_y, wall_height, wall_thickness,
    floor_thickness)``); ``None`` for a target whose shape size is not in the layout (legacy).
    """

    name: str
    kind: str
    shape: str
    pos_m: _Vec3
    size_m: tuple[FiniteFloat, ...] | None = None
    yaw_rad: FiniteFloat = 0.0


class PlaceFact(_Frozen):
    """The scene's place target: ``table``, ``bin``, ``shelf``, ``stack`` or ``none``."""

    target: str
    xy_m: tuple[FiniteFloat, FiniteFloat] | None = None
    height_m: FiniteFloat | None = None


class SceneFacts(_Frozen):
    """``pass0-scene-facts-v1`` (module docs)."""

    facts_schema: Literal["pass0-scene-facts-v1"] = Field(default=FACTS_SCHEMA, alias="schema")
    episode_id: str
    slot_index: int = Field(ge=0)
    seed: int = Field(ge=0)
    slot_key_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    robot_model: str
    task_type: str
    target_shape: str
    mjcf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    camera: CameraFact
    table_top_z_m: FiniteFloat
    place: PlaceFact
    entities: tuple[EntityFact, ...]
    entity_geom_ids: dict[str, list[int]]

    def canonical_bytes(self) -> bytes:
        dumped: dict[str, Any] = self.model_dump(mode="json", by_alias=True)
        text = json.dumps(dumped, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return (text + "\n").encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> Self:
        """Parse a stored file (``ValueError`` for torn or foreign content)."""
        return cls.model_validate(json.loads(data.decode("utf-8")))

    def entity(self, name: str) -> EntityFact | None:
        """The entity called ``name`` (``None`` if the scene has none)."""
        return next((e for e in self.entities if e.name == name), None)

    @property
    def target(self) -> EntityFact:
        """The ``object_<shape>`` target."""
        found = next((e for e in self.entities if e.kind == "target"), None)
        if found is None:
            raise ValueError("scene facts hold no target entity")
        return found


def slot_key_sha256(
    *, config_identity: dict[str, Any], episode_id: str, seed: int, params: dict[str, Any]
) -> str:
    """Digest of everything a slot's t = 0 frame is a function of (freshness key).

    ``config_identity`` is ``Pass1Config.identity()`` (DR spec, controller configs and robot
    digests, scenario library), ``params`` the sampled row; a changed input makes a stored Pass 0
    output stale, so it is rendered again.
    """
    payload = {
        "config": config_identity,
        "episode_id": episode_id,
        "seed": seed,
        "params": params,
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
