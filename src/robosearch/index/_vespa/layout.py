"""Names and shapes shared by the application package and the backend (ADR-0014).

A :class:`VectorLayout` is the tuple of vector dimensions of one document schema; its schema name
encodes it reversibly, so the deployed layouts can be read back from the config server.
:func:`segment_field_mapping` is the schema rule of CLAUDE.md 9.2 for this backend: every
``SegmentDocument`` leaf field names the Vespa fields it is searched or scored through
(``tests/unit/test_schema_index_parity.py``). The whole document is additionally stored in the
``doc`` field, which is what ``fetch`` decodes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Final

from robosearch.schemas import (
    FILTERABLE_FIELDS,
    LIST_FILTERABLE_FIELDS,
    FilterKind,
    IndexManifest,
    SaxField,
    SegmentVectors,
)

__all__ = [
    "BM25F_FIELDS",
    "BM25_B",
    "BM25_K1",
    "CONTAINER_ID",
    "CONTENT_CLUSTER",
    "LEXICAL_FIELD_NAMES",
    "LEXICAL_SOURCES",
    "LIST_FILTER_ATTRIBUTES",
    "MAX_HITS",
    "MAX_QUERY_ITEMS",
    "META_NAMESPACE",
    "META_SCHEMA",
    "PARAM_BOOST_SLOTS",
    "PLACEHOLDER_SCHEMA",
    "PROFILE_BM25F",
    "PROFILE_PARAM",
    "PROFILE_SAX",
    "PROFILE_UNRANKED",
    "SAX_LEXICAL_FIELDS",
    "SUMMARY_EVENTS",
    "SUMMARY_IDS",
    "VECTOR_FIELD_NAMES",
    "VectorLayout",
    "ann_profile",
    "ann_query_name",
    "column_name",
    "native_profile",
    "segment_field_mapping",
    "vector_summary",
]

CONTENT_CLUSTER: Final[str] = "robosearch"
CONTAINER_ID: Final[str] = "default"
META_SCHEMA: Final[str] = "robosearch_meta"
META_NAMESPACE: Final[str] = "robosearch"
"""Document-id namespace of the per-index meta documents."""
PLACEHOLDER_SCHEMA: Final[str] = "robosearch_placeholder"
"""A schema without data that a server may hold before the first deployment; it may be removed."""

BM25_K1: Final[float] = 1.2
BM25_B: Final[float] = 0.75
PARAM_BOOST_SLOTS: Final[int] = 16
MAX_HITS: Final[int] = 1_000_000
"""``maxHits`` of the default query profile."""
MAX_QUERY_ITEMS: Final[int] = 1_000_000
"""``maxQueryItems`` of the default query profile (a numeric ``in`` costs one item per value)."""

VECTOR_FIELD_NAMES: Final[tuple[str, ...]] = tuple(SegmentVectors.model_fields)

LEXICAL_SOURCES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "task": "params.task_type",
        "events": "event_sequence_tokens",
        "caption_en": "auto_caption_en",
        "caption_ja": "auto_caption_ja",
        "entities": "mjcf_entities",
        **{f"sax_{f.value}": f"sax_tokens_{f.value}" for f in SaxField},
    }
)
"""Lexical field name (``lex_`` / ``tf_`` / ``len_``) -> ``SegmentDocument`` path."""
LEXICAL_FIELD_NAMES: Final[tuple[str, ...]] = tuple(LEXICAL_SOURCES)
BM25F_FIELDS: Final[tuple[str, ...]] = ("task", "events", "caption_en", "caption_ja", "entities")
SAX_LEXICAL_FIELDS: Final[tuple[str, ...]] = tuple(f"sax_{f.value}" for f in SaxField)

LIST_FILTER_ATTRIBUTES: Final[Mapping[str, str]] = MappingProxyType(
    {"mjcf_entities": "entities_set"}
)
"""List filter field (``LIST_FILTERABLE_FIELDS``) -> its ``array<string>`` attribute (ADR-0021
D-8): exact, case-sensitive (``match: cased``), ``fast-search``, not indexed; ``eq`` is
``contains``, ``in`` an ``or`` of ``contains``."""
if set(LIST_FILTER_ATTRIBUTES) != set(LIST_FILTERABLE_FIELDS):
    raise RuntimeError("every list filter field needs a Vespa attribute")

SUMMARY_IDS: Final[str] = "rs_ids"
SUMMARY_EVENTS: Final[str] = "rs_events"
PROFILE_UNRANKED: Final[str] = "rs_unranked"
PROFILE_BM25F: Final[str] = "rs_bm25f"
PROFILE_SAX: Final[str] = "rs_sax"
PROFILE_PARAM: Final[str] = "rs_param"

_SCHEMA_NAME: Final[re.Pattern[str]] = re.compile(
    "segment" + "".join(rf"_{p}(0|[1-9][0-9]*)" for p in "twpcr")
)
_DIM: Final[re.Pattern[str]] = re.compile(r"0|[1-9][0-9]*")


def column_name(path: str) -> str:
    """Attribute of a filterable path (``params.ctrl_mode`` -> ``c_params__ctrl_mode``)."""
    return "c_" + path.replace(".", "__")


def ann_profile(field: str) -> str:
    return f"rs_ann_{field}"


def ann_query_name(field: str, dims: int) -> str:
    """Query tensor of an ANN profile. The dims are part of the name because the layouts of one
    application must not declare one query input with two types."""
    return f"q_{field}_{dims}"


def vector_summary(field: str) -> str:
    """Document summary returning the id and the stored vector of ``field`` (ANN rescoring)."""
    return f"rs_vec_{field}"


def native_profile(model_key: str) -> str:
    return f"native_{model_key}"


@dataclass(frozen=True, slots=True, order=True)
class VectorLayout:
    """Vector dimensions of one document schema; 0 means the field is absent."""

    text_emb: int = 0
    video_emb_wrist: int = 0
    video_emb_third_person: int = 0
    motion_sensor_emb_canonical: int = 0
    motion_sensor_emb_robot: int = 0

    def __post_init__(self) -> None:
        for name, dims in self.all_dims().items():
            if dims < 0:
                raise ValueError(f"layout dims of {name} must be >= 0, got {dims}")

    def all_dims(self) -> dict[str, int]:
        """Every vector field with its dims (0 = absent), in ``SegmentVectors`` order."""
        return {f.name: int(getattr(self, f.name)) for f in fields(self)}

    @property
    def dims_by_field(self) -> dict[str, int]:
        """The present vector fields with their dims."""
        return {name: dims for name, dims in self.all_dims().items() if dims > 0}

    @property
    def schema_name(self) -> str:
        t, w, p, c, r = self.all_dims().values()
        return f"segment_t{t}_w{w}_p{p}_c{c}_r{r}"

    @property
    def spec(self) -> str:
        """The command-line form ``t,w,p,c,r``."""
        return ",".join(str(d) for d in self.all_dims().values())

    @classmethod
    def from_schema_name(cls, name: str) -> VectorLayout:
        found = _SCHEMA_NAME.fullmatch(name)
        if found is None:
            raise ValueError(f"not a segment schema name: {name!r}")
        return cls(*(int(g) for g in found.groups()))

    @classmethod
    def parse(cls, spec: str) -> VectorLayout:
        parts = spec.split(",")
        if len(parts) != len(VECTOR_FIELD_NAMES) or any(_DIM.fullmatch(p) is None for p in parts):
            raise ValueError(
                f"a layout is {len(VECTOR_FIELD_NAMES)} comma-separated dims "
                f"({','.join(VECTOR_FIELD_NAMES)}), 0 for an absent field; got {spec!r}"
            )
        return cls(*(int(p) for p in parts))

    @classmethod
    def from_manifest(cls, manifest: IndexManifest) -> VectorLayout:
        return cls(**{v.field: v.dims for v in manifest.vector_fields})

    def covers(self, manifest: IndexManifest) -> bool:
        """Every field the manifest declares has exactly these dims (others may be anything)."""
        have = self.all_dims()
        return all(have.get(v.field) == v.dims for v in manifest.vector_fields)


def segment_field_mapping() -> dict[str, tuple[str, ...]]:
    """``SegmentDocument`` leaf path -> the Vespa fields it is stored in besides ``doc``."""
    out: dict[str, list[str]] = {}
    for path, kind in FILTERABLE_FIELDS.items():
        names = out.setdefault(path, [])
        names.append(column_name(path))
        if kind is FilterKind.numeric:
            names.append("boost_num")
        names.append("boost_cat")
    for path, attribute in LIST_FILTER_ATTRIBUTES.items():
        out.setdefault(path, []).append(attribute)
    for name, path in LEXICAL_SOURCES.items():
        out.setdefault(path, []).extend((f"lex_{name}", f"tf_{name}", f"len_{name}"))
    out["event_sequence_tokens"].append("events")  # raw tokens for the event-order DP
    out["segment_id"].append("self_key")  # keys the per-candidate features of native scoring
    for name in VECTOR_FIELD_NAMES:
        out[f"vectors.{name}"] = [f"vec_{name}", f"has_{name}"]
    for name in ("zarr_uri", "video_wrist_uri", "video_third_person_uri", "video_depth_uri"):
        out[f"uris.{name}"] = ["doc"]  # never searched; stored only
    return {path: tuple(names) for path, names in out.items()}
