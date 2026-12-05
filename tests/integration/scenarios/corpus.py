"""Deterministic planted corpus: vectors, document assembly and the :class:`PlantedCorpus` facts.

Everything is seeded from SHA-256 digests of readable keys (never Python's salted ``hash`` and
never the global ``np.random``), so two builds are byte-identical on every machine.

HOW THE VECTORS ARE DERIVED (mock-provider style, but concept-based)
--------------------------------------------------------------------
The mock text embedder is a hashed bag of words, so an English and a Japanese description of one
scenario would NOT be near each other. The planted corpus therefore derives a vector from the
CONCEPT of a segment, never from its caption string:

* every vector field has a short, closed list of concept names (:data:`CONCEPTS`);
* per field, a hash-seeded orthonormal frame (QR of a Gaussian matrix, seeded by the field name
  and its dimension) assigns each concept one axis;
* a document vector is ``axis(concept) + 0.20 * unit_noise(hash(segment))`` (L2-normalised,
  rounded to the float16 grid, so fed == stored); a document without a concept gets noise inside
  the sub-space orthogonal to EVERY concept axis (its cosine with any concept query is ~0);
* a query vector is ``axis(concept) + 0.25 * unit_noise(hash(scenario, check, language))``.

The EN and JA queries of one scenario therefore share the axis and differ only by hashed jitter
(cosine ~0.9+), planted hits sit at ~0.95 from either, and every non-concept document stays below
~0.3 whatever the language. ``test_scenarios_selfcheck.py`` measures these margins.

Segment ids are ``<episode_id>:<segment_type>:<k>``; episode ids are ULIDs spelling the scenario
reference (``S01E01`` -> ``01JF5CENS01E01000000000000``). Human-facing refs (``S01E01:002``,
``S01E01:*``) resolve through :meth:`PlantedCorpus.resolve`.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import IndexManifest, SegmentDocument
from tests.integration.contract_support import base_manifest, replace_vector_field
from tests.integration.scenarios.episodes import (
    BACKGROUND_ENTITIES,
    BG_EVENT_TOKENS,
    EpSpec,
    SegSpec,
    background_params,
    background_segments,
    planted_episodes,
)

VECTOR_FIELDS: Final[tuple[str, ...]] = (
    "text_emb",
    "video_emb_wrist",
    "video_emb_third_person",
    "motion_sensor_emb_canonical",
    "motion_sensor_emb_robot",
)

CONCEPTS: Final[dict[str, tuple[str, ...]]] = {
    "text_emb": ("heavy_box_drop", "ur5e_collision", "gripper_view"),
    "video_emb_wrist": ("wrist_gripper_view",),
    "video_emb_third_person": ("third_gripper_view",),
    "motion_sensor_emb_canonical": ("spike_slip", "slip_spike"),
    "motion_sensor_emb_robot": ("ur5e_arm_motion",),
}
"""Concept names per vector field (axis index = position). Closed: a typo fails loudly."""

DOC_JITTER: Final[float] = 0.20
QUERY_JITTER: Final[float] = 0.25
N_BACKGROUND_EPISODES: Final[int] = 5
EPISODE_PREFIX: Final[str] = "01JF5CEN"
LAKE_ROOT: Final[str] = "file:///planted-lake"

_STR_PARAM_FIELDS: Final[frozenset[str]] = frozenset({"params.robot_model", "params.task_type"})

FloatArray = NDArray[np.float64]


def seed_of(*parts: str) -> int:
    """64-bit seed from the SHA-256 of the parts (stable across processes and platforms)."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# ------------------------------------------------------------------------------------ vectors
@cache
def _frame(field: str, dim: int) -> FloatArray:
    """Orthonormal rows; the first ``len(CONCEPTS[field])`` rows are the concept axes."""
    n = len(CONCEPTS[field])
    if dim < n + 2:
        raise ValueError(f"{field}: dim {dim} too small for {n} concept axes (need >= {n + 2})")
    rng = np.random.default_rng(seed_of("frame", field, str(dim)))
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return np.ascontiguousarray(q.T)  # shape: (dim, dim)


def concept_axis(field: str, concept: str, dim: int) -> FloatArray:
    return _frame(field, dim)[CONCEPTS[field].index(concept)].copy()  # shape: (dim,)


def _unit(v: FloatArray) -> FloatArray:
    return v / float(np.linalg.norm(v))


def _f16_list(v: FloatArray) -> list[float]:
    return [float(x) for x in _unit(v).astype(np.float16).astype(np.float64)]


def doc_vector(field: str, dim: int, concept: str | None, key: str) -> list[float]:
    """Stored (float16-grid, unit) vector of one document for ``field``."""
    rng = np.random.default_rng(seed_of("doc", field, key))
    if concept is None:
        free = _frame(field, dim)[len(CONCEPTS[field]) :]  # shape: (dim - n, dim)
        return _f16_list(rng.normal(size=free.shape[0]) @ free)
    noise = _unit(rng.normal(size=dim))
    return _f16_list(concept_axis(field, concept, dim) + DOC_JITTER * noise)


def planted_query_vector(field: str, dim: int, concept: str, tag: str) -> list[float]:
    """A query vector of ``concept`` (``tag`` seeds the jitter, e.g. ``"s1/ann/en"``)."""
    rng = np.random.default_rng(seed_of("query", field, concept, tag))
    noise = _unit(rng.normal(size=dim))
    v = concept_axis(field, concept, dim) + QUERY_JITTER * noise
    return [float(x) for x in v]


# ------------------------------------------------------------------------------------ facts
@dataclass(frozen=True)
class EpisodeFacts:
    ref: str
    episode_id: str
    scenario: str
    role: str
    segment_ids: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class PlantedCorpus:
    """Documents plus the planted facts needed to derive expectations without a backend."""

    dims: Mapping[str, int]
    docs: tuple[SegmentDocument, ...]
    manifest: IndexManifest
    episodes: Mapping[str, EpisodeFacts]  # by ref
    by_id: Mapping[str, SegmentDocument]
    ref_of_id: Mapping[str, str]  # segment id -> "S01E01:002"
    id_of_ref: Mapping[str, str]
    concepts: Mapping[str, Mapping[str, str]]  # segment id -> {vector field: concept}
    wrong_dims_doc: SegmentDocument

    def resolve(self, ref: str) -> tuple[str, ...]:
        """``S01E01:002`` -> one segment id; ``S01E01:*`` -> every segment of the episode."""
        episode, _, tail = ref.partition(":")
        if tail == "*":
            if episode not in self.episodes:
                raise KeyError(f"unknown episode ref {ref!r}")
            return self.episodes[episode].segment_ids
        if ref not in self.id_of_ref:
            raise KeyError(f"unknown segment ref {ref!r}")
        return (self.id_of_ref[ref],)

    def resolve_all(self, refs: Sequence[str]) -> tuple[str, ...]:
        out: list[str] = []
        for ref in refs:
            out.extend(self.resolve(ref))
        return tuple(out)

    def query_vector(self, field: str, concept: str, tag: str) -> list[float]:
        return planted_query_vector(field, self.dims[field], concept, tag)

    def concept_ids(self, field: str, concept: str) -> frozenset[str]:
        return frozenset(sid for sid, c in self.concepts.items() if c.get(field) == concept)


def episode_ulid(tag: str) -> str:
    if len(tag) != 6:
        raise ValueError(f"episode tag must have 6 characters, got {tag!r}")
    return EPISODE_PREFIX + tag + "0" * 12


# ------------------------------------------------------------------------------------ assembly
_PARAM_DEFAULTS: Final[dict[str, object]] = {
    "robot_model": "franka_panda",
    "task_type": "pick_and_place",
    "object_mass_kg": 0.5,
    "surface_friction": 0.7,
    "gravity_mps2": 9.81,
    "ctrl_mode": "position",
    "lighting_preset": "default",
    "disturbance_force_n": 0.0,
    "task_success": True,
    "failure_mode": "none",
    "physics_stability_score": 0.7,
}

_OBJ_EN: Final = ("pallet", "bracket", "crate", "tray")
_OBJ_JA: Final = ("パレット", "ブラケット", "木枠", "トレイ")
_VERB_EN: Final = ("carries", "shifts", "transports", "lifts")
_MANNER_EN: Final = ("smoothly", "steadily", "slowly", "calmly")
_MANNER_JA: Final = ("滑らかに", "着実に", "ゆっくり", "穏やかに")


def _set_path(data: dict[str, Any], dotted: str, value: object) -> None:
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def _sax(rng: np.random.Generator) -> str:
    kind = int(rng.integers(0, 10))
    if kind == 0:
        return "FLAT_0"
    if kind == 1:
        return ""
    n = int(rng.integers(5, 10))
    return " ".join("".join(rng.choice(list("abc"), size=3)) for _ in range(n))


def _neutral(tag: str, k: int, *, background: bool) -> dict[str, Any]:
    """Neutral content of one segment: nothing here matches any scenario query."""
    rng = np.random.default_rng(seed_of("neutral", tag, str(k)))
    obj = int(rng.integers(0, len(_OBJ_EN)))
    verb = str(rng.choice(_VERB_EN))
    manner = int(rng.integers(0, len(_MANNER_EN)))
    events = ""
    if background:
        n_events = int(rng.integers(0, 4))
        events = " ".join(str(rng.choice(BG_EVENT_TOKENS)) for _ in range(n_events))
    return {
        "auto_caption_en": f"The arm {verb} a {_OBJ_EN[obj]} {_MANNER_EN[manner]}",
        "auto_caption_ja": f"アームが{_OBJ_JA[obj]}を{_MANNER_JA[manner]}運ぶ",
        "event_sequence_tokens": events,
        "sax_tokens_force": _sax(rng),
        "sax_tokens_slip": _sax(rng),
        "sax_tokens_torque": _sax(rng),
        "sax_tokens_ee_vel": _sax(rng),
        "sensor_stats": {
            "peak_contact_force_n": round(float(rng.uniform(5.0, 25.0)), 3),
            "mean_contact_force_n": round(float(rng.uniform(1.0, 5.0)), 3),
            "max_joint_torque_ratio": round(float(rng.uniform(0.2, 0.8)), 3),
            "peak_slip_velocity_mps": round(float(rng.uniform(0.0, 0.02)), 4),
            "ee_path_length_m": round(float(rng.uniform(0.1, 0.6)), 3),
            "jerk_rms_mps3": round(float(rng.uniform(5.0, 40.0)), 2),
            "power_mean_w": round(float(rng.uniform(5.0, 30.0)), 2),
            "sensor_snr_db": round(float(rng.uniform(20.0, 40.0)), 2),
            "anomaly_score": round(float(rng.uniform(0.05, 0.2)), 3),
            "torque_sat_ratio": 0.0,
            "segment_entropy": round(float(rng.uniform(0.3, 0.8)), 3),
        },
    }


def _segment_doc(
    ep: EpSpec, k: int, seg: SegSpec, dims: Mapping[str, int]
) -> tuple[SegmentDocument, dict[str, str]]:
    ulid = episode_ulid(ep.ref)
    segment_id = f"{ulid}:{seg.seg_type}:{k:03d}"
    params = {**_PARAM_DEFAULTS, **{k_: v for k_, v in ep.params.items()}}
    data: dict[str, Any] = {
        "segment_id": segment_id,
        "episode_id": ulid,
        "segment_type": seg.seg_type,
        "start_sec": seg.start,
        "end_sec": seg.end,
        "phase_label": seg.phase,
        "params": params,
        "caption_source": "template",
        **_neutral(ep.ref, k, background=ep.background),
        "mjcf_entities": list(ep.entities),  # per episode (model.xml), never per segment
    }
    if "mjcf_entities" in seg.over:
        raise ValueError(f"{segment_id}: mjcf_entities are per episode (EpSpec.entities)")
    for dotted, value in seg.over.items():
        if dotted.startswith("sensor_stats.") or dotted.startswith("params."):
            _set_path(data, dotted, value)
        else:
            data[dotted] = (
                list(cast("tuple[object, ...]", value)) if isinstance(value, tuple) else value
            )
    concepts = dict(seg.concepts)
    unknown = sorted(set(concepts) - set(CONCEPTS))
    if unknown:
        raise ValueError(f"{segment_id}: unknown vector fields in concepts: {unknown}")
    for field, concept in concepts.items():
        if concept not in CONCEPTS[field]:
            raise ValueError(f"{segment_id}: unknown concept {concept!r} for {field}")

    def vec(field: str) -> list[float]:
        return doc_vector(field, dims[field], concepts.get(field), f"{segment_id}/{field}")

    wrist = ep.wrist
    third = ep.third
    data["vectors"] = {
        "text_emb": vec("text_emb"),
        "video_emb_wrist": vec("video_emb_wrist") if wrist else None,
        "video_emb_third_person": vec("video_emb_third_person") if third else None,
        "motion_sensor_emb_canonical": vec("motion_sensor_emb_canonical"),
        "motion_sensor_emb_robot": vec("motion_sensor_emb_robot") if ep.robot else None,
    }
    data["uris"] = {
        "zarr_uri": f"{LAKE_ROOT}/episodes/{ulid}/telemetry.zarr",
        "video_wrist_uri": f"{LAKE_ROOT}/episodes/{ulid}/wrist.mp4" if wrist else None,
        "video_third_person_uri": f"{LAKE_ROOT}/episodes/{ulid}/third.mp4" if third else None,
        "video_depth_uri": None,
    }
    doc = SegmentDocument.model_validate(data)
    return doc, concepts


def _background_specs() -> list[EpSpec]:
    specs: list[EpSpec] = []
    durations = (16.0, 16.0, 17.0, 17.0, 18.0)
    for i in range(N_BACKGROUND_EPISODES):
        tag = f"BG{i + 1:04d}"
        rng = np.random.default_rng(seed_of("background-episode", tag))
        specs.append(
            EpSpec(
                ref=tag,
                scenario="BG",
                role="background: neutral content, parameters outside every scenario band",
                params=background_params(rng),
                segs=background_segments(durations[i]),
                wrist=bool(rng.random() < 0.6),
                third=bool(rng.random() < 0.6),
                robot=bool(rng.random() < 0.5),
                background=True,
                entities=BACKGROUND_ENTITIES[i % len(BACKGROUND_ENTITIES)],
            )
        )
    return specs


@cache
def _cached(items: tuple[tuple[str, int], ...]) -> PlantedCorpus:
    dims = dict(items)
    docs: list[SegmentDocument] = []
    episodes: dict[str, EpisodeFacts] = {}
    id_of_ref: dict[str, str] = {}
    ref_of_id: dict[str, str] = {}
    concepts: dict[str, Mapping[str, str]] = {}
    for ep in [*planted_episodes(), *_background_specs()]:
        ids: list[str] = []
        for k, seg in enumerate(ep.segs):
            doc, present = _segment_doc(ep, k, seg, dims)
            docs.append(doc)
            ids.append(doc.segment_id)
            ref = f"{ep.ref}:{k:03d}"
            id_of_ref[ref] = doc.segment_id
            ref_of_id[doc.segment_id] = ref
            if present:
                concepts[doc.segment_id] = present
        if ep.ref in episodes:
            raise ValueError(f"duplicate episode ref {ep.ref}")
        episodes[ep.ref] = EpisodeFacts(
            ep.ref, episode_ulid(ep.ref), ep.scenario, ep.role, tuple(ids)
        )
    if len({d.segment_id for d in docs}) != len(docs):
        raise ValueError("duplicate segment ids in the planted corpus")
    first = docs[0]
    bad_vectors = first.vectors.model_copy(update={"text_emb": [*first.vectors.text_emb, 0.5]})
    wrong = first.model_copy(
        update={"segment_id": first.segment_id + ":wrong-dims", "vectors": bad_vectors}
    )
    return PlantedCorpus(
        dims=dims,
        docs=tuple(docs),
        manifest=planted_manifest(dims),
        episodes=episodes,
        by_id={d.segment_id: d for d in docs},
        ref_of_id=ref_of_id,
        id_of_ref=id_of_ref,
        concepts=concepts,
        wrong_dims_doc=wrong,
    )


def planted_manifest(dims: Mapping[str, int]) -> IndexManifest:
    """The fixture manifest with the vector dims of ``dims`` (provider ``mock``)."""
    manifest = base_manifest()
    for field in VECTOR_FIELDS:
        manifest = replace_vector_field(manifest, field, dims=int(dims[field]))
    return manifest.model_copy(update={"corpus_name": "planted", "segment_count": None})


def build_planted_corpus(dims: Mapping[str, int], *, use_cache: bool = True) -> PlantedCorpus:
    """Build (and, by default, cache per ``dims``) the planted corpus.

    ``dims`` maps every vector field to its dimension (e.g. ``dims_of()`` of the contract suite:
    16 / 8 / 8 / 8 / 8). Each dimension must exceed the number of concept axes of its field by at
    least two. The result is deterministic and immutable.
    """
    missing = [f for f in VECTOR_FIELDS if f not in dims]
    if missing:
        raise ValueError(f"dims lacks vector fields {missing}")
    for field in VECTOR_FIELDS:
        if not math.isfinite(dims[field]) or dims[field] < len(CONCEPTS[field]) + 2:
            raise ValueError(f"{field}: dims {dims[field]} too small")
    items = tuple((f, int(dims[f])) for f in VECTOR_FIELDS)
    return _cached(items) if use_cache else _cached.__wrapped__(items)
