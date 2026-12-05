"""Builders and independent oracles for the backend contract suite.

Everything here is backend-agnostic. The ORACLES (brute force over ``SegmentDocument`` s) are
deliberately written differently from ``reference_backend.py`` (``itertools.combinations``
instead of recursion, explicit nested loops instead of helpers) so that a mistake in one is
unlikely to be mirrored in the other.

Vocabulary used by the corpus is chosen to be tokenizer- and stemmer-stable: lower-case
alphabetic words that no English stemmer changes and that are not stop words.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    CHANNEL_VECTOR_KEYS,
    VECTOR_KEY_TARGET_FIELD,
    EventQuery,
    FilterKind,
    FilterScalar,
    IndexManifest,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    SaxField,
    SegmentDocument,
    SoftBoost,
)
from tests.fixture_support import load_index_manifest
from tests.p6_fixtures import list_filter_matches

Float64Array = NDArray[np.float64]

#: Absolute tolerance for float16 storage + L2 normalisation round trips (values in [-1, 1]).
VEC_ATOL: Final[float] = 2e-3
#: Slack used when deciding whether a returned id belongs to the exact top-k (see ann_recall).
RANK_EPS: Final[float] = 2e-3

WORDS: Final[tuple[str, ...]] = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "sigma",
    "omega",
    "kappa",
    "theta",
)
TASKS: Final[tuple[str, ...]] = ("pickplace", "insertion", "polishing")
ENTITY_WORDS: Final[tuple[str, ...]] = ("cuboid", "cylinder", "bracket", "pallet")
EVENT_TOKENS: Final[tuple[str, ...]] = (
    "CONTACT_START",
    "FORCE_SPIKE_Z",
    "TANGENTIAL_SLIP",
    "GRASP_LOSS",
    "CONTACT_END",
)
SAX_ALPHABET: Final[str] = "abc"

ALL_LEGS: Final[tuple[str, ...]] = (
    "bm25f",
    "event_phrase",
    "sax_ngram",
    "ann_text:text_to_text_emb",
    "ann_text:example_text_to_text_emb",
    "ann_video_wrist:text_to_video_wrist",
    "ann_video_wrist:example_video_to_video_wrist",
    "ann_video_third:text_to_video_third",
    "ann_video_third:example_video_to_video_third",
    "ann_motion_canonical:motion_to_canonical",
    "ann_motion_robot:motion_to_robot",
    "param_only",
)
"""Every recall leg the contract covers (all nine channels, every ANN query-vector key)."""

ANN_LEGS: Final[tuple[str, ...]] = tuple(leg for leg in ALL_LEGS if leg.startswith("ann_"))
NON_ANN_LEGS: Final[tuple[str, ...]] = tuple(leg for leg in ALL_LEGS if not leg.startswith("ann_"))


@cache
def base_manifest() -> IndexManifest:
    """Manifest of the contract corpora (dims: text 16, video 8, motion 8; provider ``mock``)."""
    return load_index_manifest()


def dims_of(manifest: IndexManifest | None = None) -> dict[str, int]:
    m = manifest or base_manifest()
    return {v.field: v.dims for v in m.vector_fields}


def replace_vector_field(manifest: IndexManifest, field: str, **update: Any) -> IndexManifest:
    fields = tuple(
        vf.model_copy(update=update) if vf.field == field else vf for vf in manifest.vector_fields
    )
    return manifest.model_copy(update={"vector_fields": fields})


def drop_vector_field(manifest: IndexManifest, field: str) -> IndexManifest:
    fields = tuple(vf for vf in manifest.vector_fields if vf.field != field)
    return manifest.model_copy(update={"vector_fields": fields})


# ------------------------------------------------------------------------------ documents
def episode_id_of(n: int) -> str:
    """A valid ULID for episode number ``n`` (0..9999)."""
    return f"01JDK3M9Q2R7T5V8X1ZB4C{n:04d}"


def unit_vector(rng: np.random.Generator, dim: int) -> list[float]:
    """Random direction, L2-normalised then rounded to the float16 grid (so fed == stored)."""
    v = rng.normal(size=dim)
    v = v / np.linalg.norm(v)
    return [float(x) for x in v.astype(np.float16).astype(np.float64)]


def _set_path(data: dict[str, Any], dotted: str, value: object) -> None:
    node = data
    parts = dotted.split(".")
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def make_doc(
    n: int,
    *,
    episode: int | None = None,
    start_sec: float | None = None,
    overrides: Mapping[str, object] | None = None,
    seed: int | None = None,
) -> SegmentDocument:
    """A valid, neutral document: nothing matches any contract query unless overridden.

    ``overrides`` maps dotted paths (``"params.task_type"``, ``"vectors.text_emb"``) to values.
    Default vectors are random unit vectors (seeded by ``seed`` or ``n``); video and robot
    vectors are null.
    """
    ep = n // 8 if episode is None else episode
    start = (n % 8) * 0.5 if start_sec is None else start_sec
    rng = np.random.default_rng(n if seed is None else seed)
    d = dims_of()
    data: dict[str, Any] = {
        "segment_id": f"{episode_id_of(ep)}:sliding_2s:{n:04d}",
        "episode_id": episode_id_of(ep),
        "segment_type": "sliding_2s",
        "start_sec": start,
        "end_sec": start + 2.0,
        "phase_label": None,
        "params": {
            "robot_model": "franka_emika_panda",
            "task_type": "pickplace",
            "object_mass_kg": 1.0,
            "surface_friction": 0.5,
            "gravity_mps2": 9.81,
            "ctrl_mode": "position",
            "lighting_preset": "default",
            "disturbance_force_n": 0.0,
            "task_success": True,
            "failure_mode": "none",
            "physics_stability_score": 0.9,
        },
        "sensor_stats": {
            "peak_contact_force_n": 10.0,
            "mean_contact_force_n": 5.0,
            "max_joint_torque_ratio": 0.5,
            "peak_slip_velocity_mps": 0.01,
            "ee_path_length_m": 0.3,
            "jerk_rms_mps3": 20.0,
            "power_mean_w": 10.0,
            "sensor_snr_db": 30.0,
            "anomaly_score": 0.1,
            "torque_sat_ratio": 0.0,
            "segment_entropy": 0.5,
        },
        "auto_caption_en": "alpha beta gamma",
        "auto_caption_ja": "ベータ",
        "caption_source": "template",
        "mjcf_entities": ["franka"],
        "event_sequence_tokens": "",
        "sax_tokens_force": "",
        "sax_tokens_slip": "",
        "sax_tokens_torque": "",
        "sax_tokens_ee_vel": "",
        "vectors": {
            "text_emb": unit_vector(rng, d["text_emb"]),
            "video_emb_wrist": None,
            "video_emb_third_person": None,
            "motion_sensor_emb_canonical": unit_vector(rng, d["motion_sensor_emb_canonical"]),
            "motion_sensor_emb_robot": None,
        },
        "uris": {
            "zarr_uri": f"file:///lake/episodes/{episode_id_of(ep)}/telemetry.zarr",
            "video_wrist_uri": None,
            "video_third_person_uri": None,
            "video_depth_uri": None,
        },
    }
    for dotted, value in (overrides or {}).items():
        _set_path(data, dotted, value)
    vectors = data["vectors"]
    if vectors["video_emb_wrist"] is not None and data["uris"]["video_wrist_uri"] is None:
        data["uris"]["video_wrist_uri"] = f"file:///lake/video/{n}-wrist.mp4"
    if (
        vectors["video_emb_third_person"] is not None
        and data["uris"]["video_third_person_uri"] is None
    ):
        data["uris"]["video_third_person_uri"] = f"file:///lake/video/{n}-third.mp4"
    return SegmentDocument.model_validate(data)


def _random_sax(rng: np.random.Generator) -> str:
    kind = rng.integers(0, 10)
    if kind == 0:
        return "FLAT_0"
    if kind == 1:
        return ""
    n = int(rng.integers(5, 10))
    grams = ["".join(rng.choice(list(SAX_ALPHABET), size=3)) for _ in range(n)]
    return " ".join(grams)


@cache
def standard_corpus() -> tuple[SegmentDocument, ...]:
    """320 documents (40 episodes x 8 sliding segments), randomised but fully seeded.

    Roughly half have wrist/third-person video vectors, half a robot motion vector; a few
    ``event_phase`` documents carry a phase label; some have empty event strings, ``FLAT_0`` or
    empty SAX fields.
    """
    rng = np.random.default_rng(20261128)
    d = dims_of()
    docs: list[SegmentDocument] = []
    for n in range(320):
        success = bool(rng.random() < 0.5)
        failure = "none" if success else str(rng.choice(["slip", "drop", "collision", "timeout"]))
        n_events = int(rng.integers(0, 9))
        events = " ".join(str(rng.choice(EVENT_TOKENS)) for _ in range(n_events))
        has_wrist = bool(rng.random() < 0.5)
        has_third = bool(rng.random() < 0.5)
        has_robot = bool(rng.random() < 0.5)
        is_phase = n % 11 == 0
        over: dict[str, object] = {
            "params.object_mass_kg": round(float(rng.uniform(0.1, 5.0)), 3),
            "params.surface_friction": round(float(rng.uniform(0.05, 1.2)), 3),
            "params.ctrl_mode": str(rng.choice(["position", "velocity", "torque", "impedance"])),
            "params.task_type": str(rng.choice(TASKS)),
            "params.task_success": success,
            "params.failure_mode": failure,
            "params.physics_stability_score": round(float(rng.uniform(0.0, 1.0)), 3),
            "sensor_stats.peak_contact_force_n": round(float(rng.uniform(0.0, 100.0)), 3),
            "sensor_stats.sensor_snr_db": round(float(rng.uniform(-10.0, 50.0)), 3),
            "auto_caption_en": " ".join(str(w) for w in rng.choice(WORDS, size=3)),
            "mjcf_entities": [str(rng.choice(ENTITY_WORDS)), "franka"],
            "event_sequence_tokens": events,
            "sax_tokens_force": _random_sax(rng),
            "sax_tokens_slip": _random_sax(rng),
            "sax_tokens_torque": _random_sax(rng),
            "sax_tokens_ee_vel": _random_sax(rng),
            "vectors.video_emb_wrist": unit_vector(rng, d["video_emb_wrist"])
            if has_wrist
            else None,
            "vectors.video_emb_third_person": (
                unit_vector(rng, d["video_emb_third_person"]) if has_third else None
            ),
            "vectors.motion_sensor_emb_robot": (
                unit_vector(rng, d["motion_sensor_emb_robot"]) if has_robot else None
            ),
        }
        if is_phase:
            over["segment_type"] = "event_phase"
            over["phase_label"] = str(rng.choice(["APPROACH", "CONTACT", "GRASP_LIFT"]))
        docs.append(make_doc(n, overrides=over, seed=n))
    return tuple(docs)


# ------------------------------------------------------------------------------ requests
def make_plan(
    *,
    hard_filters: Sequence[RangeFilter] = (),
    soft_boosts: Sequence[SoftBoost] = (),
    lexical_query: str | None = None,
    event_query: EventQuery | None = None,
    **extra: Any,
) -> ParsedSearchPlan:
    return ParsedSearchPlan(
        hard_filters=tuple(hard_filters),
        soft_boosts=tuple(soft_boosts),
        lexical_query=lexical_query,
        event_query=event_query,
        **extra,
    )


def event_query(*tokens: str, max_gap: int = 2, ordered: bool = True) -> EventQuery:
    return EventQuery(
        tokens=tuple(PhysicsEventType(t) for t in tokens), max_gap=max_gap, ordered=ordered
    )


def query_vector(leg: str, seed: int = 0) -> list[float]:
    """A deterministic non-degenerate query vector with the dims of the leg's target field."""
    _, key = leg.split(":")
    dim = dims_of()[VECTOR_KEY_TARGET_FIELD[QueryVectorKey(key)]]
    rng = np.random.default_rng(1000 + seed)
    v = rng.normal(size=dim)
    return [float(x) for x in v]


DEFAULT_LEXICAL_QUERY: Final[str] = "omega theta"
DEFAULT_SAX: Final[dict[SaxField, str]] = {SaxField.force: "aaa aab abc", SaxField.slip: "bca cab"}


def make_request(
    leg: str,
    *,
    k: int = 1000,
    plan: ParsedSearchPlan | None = None,
    hard_filters: Sequence[RangeFilter] = (),
    soft_boosts: Sequence[SoftBoost] = (),
    vector: Sequence[float] | None = None,
    seed: int = 0,
    **plan_extra: Any,
) -> RecallRequest:
    """A valid ``RecallRequest`` for ``leg`` (``channel`` or ``channel:vector_key``).

    Unless ``plan`` is given, the plan carries the default lexical/event/SAX inputs of the
    suite, so the same plan can be reused across legs (a leg only reads what it needs).
    """
    channel_name, _, key = leg.partition(":")
    channel = RecallChannel(channel_name)
    plan_args: dict[str, Any] = {
        "hard_filters": hard_filters,
        "soft_boosts": soft_boosts,
        "lexical_query": DEFAULT_LEXICAL_QUERY,
        "event_query": event_query("FORCE_SPIKE_Z", "TANGENTIAL_SLIP", max_gap=2),
    }
    plan_args.update(plan_extra)
    the_plan = plan or make_plan(**plan_args)
    if channel in CHANNEL_VECTOR_KEYS:
        vec = tuple(vector) if vector is not None else tuple(query_vector(leg, seed))
        return RecallRequest(
            channel=channel, k=k, plan=the_plan, vector_key=QueryVectorKey(key), vector=vec
        )
    if channel is RecallChannel.sax_ngram:
        return RecallRequest(channel=channel, k=k, plan=the_plan, sax_tokens=dict(DEFAULT_SAX))
    return RecallRequest(channel=channel, k=k, plan=the_plan)


def rebuild(request: RecallRequest, **update: Any) -> RecallRequest:
    """Copy of ``request`` with fields replaced (re-validated)."""
    data = request.model_dump()
    data.update(update)
    return RecallRequest.model_validate(data)


# ------------------------------------------------------------------------------ oracles
def doc_value(doc: SegmentDocument, dotted: str) -> object:
    node: object = doc
    for part in dotted.split("."):
        node = getattr(node, part)
    return node


def oracle_filter(doc: SegmentDocument, rf: RangeFilter) -> bool:
    """Independent implementation of exact filter semantics (all bounds inclusive; the list
    field ``mjcf_entities``: contains / contains any, ADR-0021 D-8)."""
    value = doc_value(doc, rf.field)
    if value is None:
        return False
    kind = ALL_FILTERABLE_FIELDS[rf.field]
    if kind is FilterKind.string_list:
        assert isinstance(value, tuple)
        return list_filter_matches(cast("tuple[str, ...]", value), rf)
    if kind is FilterKind.numeric:
        assert isinstance(value, (int, float))
        x = float(value)
        ok = True
        if rf.gte is not None:
            ok = ok and x >= rf.gte
        if rf.lte is not None:
            ok = ok and x <= rf.lte
        if rf.eq is not None:
            ok = ok and x == float(rf.eq)
        if rf.in_ is not None:
            ok = ok and any(x == float(v) for v in rf.in_)
        return ok
    text = value if isinstance(value, (bool, str)) else str(value)
    if rf.eq is not None:
        return bool(text == rf.eq)
    assert rf.in_ is not None
    return any(text == v for v in rf.in_)


def oracle_passes(doc: SegmentDocument, filters: Sequence[RangeFilter]) -> bool:
    return all(oracle_filter(doc, f) for f in filters)


def oracle_event_match(
    tokens: Sequence[str], query: Sequence[str], slop: int, *, ordered: bool = True
) -> bool:
    """Brute force: some strictly increasing positions carry the query tokens in order, with at
    most ``slop`` intervening tokens between each two consecutive matches."""
    orders = [tuple(query)] if ordered else sorted(set(itertools.permutations(query)))
    for order in orders:
        for pos in itertools.combinations(range(len(tokens)), len(order)):
            if any(tokens[p] != q for p, q in zip(pos, order, strict=True)):
                continue
            if all(pos[i + 1] - pos[i] - 1 <= slop for i in range(len(pos) - 1)):
                return True
    return False


def oracle_words(text: str) -> set[str]:
    out: set[str] = set()
    word = ""
    for ch in text.lower() + " ":
        if ch.isascii() and ch.isalnum():
            word += ch
        else:
            if word:
                out.add(word)
            word = ""
    return out


def oracle_bm25f_member(doc: SegmentDocument, query: str) -> bool:
    fields = [
        doc.params.task_type,
        doc.event_sequence_tokens,
        doc.auto_caption_en,
        doc.auto_caption_ja,
        " ".join(doc.mjcf_entities),
    ]
    doc_words: set[str] = set()
    for f in fields:
        doc_words |= oracle_words(f)
    return bool(oracle_words(query) & doc_words)


def oracle_sax_member(doc: SegmentDocument, tokens: Mapping[SaxField, str]) -> bool:
    for field, text in tokens.items():
        have = set(str(getattr(doc, f"sax_tokens_{field.value}")).split())
        if have & set(text.split()):
            return True
    return False


def oracle_members(request: RecallRequest, docs: Sequence[SegmentDocument]) -> set[str]:
    """Ids that pass the hard filters AND are in the channel's match set (membership only)."""
    plan = request.plan
    out: set[str] = set()
    for doc in docs:
        if not oracle_passes(doc, plan.hard_filters):
            continue
        ch = request.channel
        if ch is RecallChannel.param_only:
            ok = True
        elif ch is RecallChannel.bm25f:
            ok = oracle_bm25f_member(doc, plan.lexical_query or "")
        elif ch is RecallChannel.event_phrase:
            assert plan.event_query is not None
            ok = oracle_event_match(
                doc.event_sequence_tokens.split(),
                [str(t) for t in plan.event_query.tokens],
                plan.event_query.max_gap,
                ordered=plan.event_query.ordered,
            )
        elif ch is RecallChannel.sax_ngram:
            ok = oracle_sax_member(doc, request.sax_tokens)
        else:
            assert request.vector_key is not None
            ok = getattr(doc.vectors, VECTOR_KEY_TARGET_FIELD[request.vector_key]) is not None
        if ok:
            out.add(doc.segment_id)
    return out


def oracle_cosines(
    docs: Sequence[SegmentDocument], field: str, vector: Sequence[float]
) -> dict[str, float]:
    """Exact cosine between ``vector`` and every document's float16-rounded ``field`` vector.
    Zero stored vectors score 0.0; documents without the vector are absent."""
    q = np.asarray(vector, dtype=np.float64)
    q = q / np.linalg.norm(q)
    out: dict[str, float] = {}
    for doc in docs:
        vec: list[float] | None = getattr(doc.vectors, field)
        if vec is None:
            continue
        v = np.asarray(vec, dtype=np.float16).astype(np.float64)
        norm = float(np.linalg.norm(v))
        out[doc.segment_id] = 0.0 if norm == 0.0 else float(v @ q / norm)
    return out


def ann_recall(returned: Sequence[str], exact: Mapping[str, float], k: int) -> float:
    """Tolerant recall@k: a returned id counts as a hit when its exact cosine is within
    ``RANK_EPS`` of (or above) the k-th best exact cosine. Robust to float16/normalisation
    noise at the cut-off; an exact backend always scores 1.0."""
    ranked = sorted(exact.values(), reverse=True)
    if not ranked:
        return 1.0
    kk = min(k, len(ranked))
    threshold = ranked[kk - 1] - RANK_EPS
    hits = sum(1 for sid in list(returned)[:kk] if exact.get(sid, -math.inf) >= threshold)
    return hits / kk


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def clone_with(doc: SegmentDocument, overrides: Mapping[str, object]) -> SegmentDocument:
    """``doc`` with dotted-path ``overrides`` applied (same id unless overridden)."""
    data: dict[str, Any] = copy.deepcopy(doc.model_dump(mode="python"))
    for dotted, value in overrides.items():
        _set_path(data, dotted, value)
    return SegmentDocument.model_validate(data)


def filter_scalar_values(docs: Sequence[SegmentDocument], path: str) -> list[FilterScalar]:
    vals: list[FilterScalar] = []
    for doc in docs:
        v = doc_value(doc, path)
        if v is None:
            continue
        vals.append(v if isinstance(v, (bool, int, float)) else str(v))
    return vals
