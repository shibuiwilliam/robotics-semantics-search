"""``SegmentDocument`` <-> Vespa fields (ADR-0014).

Vespa linguistics never sees raw text: the lexical fields are analysed exactly like the local
backend's (``index/_local/text.py``) and every term is written as letters only (:func:`enc`). The
filter attributes hold the raw values; the whole document is stored once more as ASCII JSON with
base64 float16 vectors, and only that copy is read back by ``fetch``.

Server limits, measured on Vespa 8.796.11: an index term longer than 1,000 characters and the
part of an index field beyond 1,000,000 characters are accepted and silently not searchable, and a
document id of about 64 KiB is refused. A document that would hit one of these, or holds a
character the server refuses in a string attribute, is rejected here and never altered.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.index._local.columns import FILTER_COLUMNS, ColumnValue, extract_row
from robosearch.index._local.hydrate import build_document
from robosearch.index._local.text import analyze_sax, analyze_text, japanese_field_text
from robosearch.schemas import FilterKind, SegmentDocument, SegmentVectors

from .layout import (
    LEXICAL_FIELD_NAMES,
    LIST_FILTER_ATTRIBUTES,
    SAX_LEXICAL_FIELDS,
    VECTOR_FIELD_NAMES,
    column_name,
)

_ENTITY_ATTRIBUTE: Final[str] = LIST_FILTER_ATTRIBUTES["mjcf_entities"]

__all__ = [
    "MAX_INDEX_FIELD_CHARS",
    "MAX_INDEX_TOKEN_CHARS",
    "MAX_SEGMENT_ID_BYTES",
    "PreparedDocument",
    "RejectedDocument",
    "boost_label",
    "canonical_value",
    "decode_document",
    "document_fields",
    "enc",
    "holds_segment_id",
    "normalise_zero",
    "prepare_document",
    "server_holds",
]

F16Array = NDArray[np.float16]

MAX_INDEX_TOKEN_CHARS: Final[int] = 1_000
MAX_INDEX_FIELD_CHARS: Final[int] = 1_000_000
MAX_SEGMENT_ID_BYTES: Final[int] = 8_000
"""The encoded id (two characters per byte) is part of the document URL; 16,000 bytes were
accepted and 33,000 refused."""

_BYTE_LETTERS: Final[tuple[str, ...]] = tuple(
    chr(97 + (b >> 4)) + chr(97 + (b & 15)) for b in range(256)
)
_REFUSED: Final[re.Pattern[str]] = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufdd0-\ufddf"
    + "".join(chr((plane << 16) + 0xFFFE) + chr((plane << 16) + 0xFFFF) for plane in range(17))
    + "]"
)
"""Code points the server refuses in a string field (measured around every boundary)."""


class RejectedDocument(ValueError):
    """A document that must not be indexed (reported through ``FeedReport``)."""


def enc(token: str) -> str:
    """``"q"`` plus two letters ``a``..``p`` per UTF-8 byte (high nibble first); reversible."""
    return "q" + "".join([_BYTE_LETTERS[b] for b in token.encode("utf-8", "surrogatepass")])


def server_holds(text: str) -> bool:
    """Whether the server accepts ``text`` as the value of a string field."""
    return _REFUSED.search(text) is None


def holds_segment_id(segment_id: str) -> bool:
    """Whether a document of this id can exist on the server."""
    if not segment_id or not server_holds(segment_id):
        return False
    return len(segment_id.encode("utf-8")) <= MAX_SEGMENT_ID_BYTES


def normalise_zero(value: float) -> float:
    """``-0.0`` -> ``0.0`` (the server would treat the two as different labels)."""
    return 0.0 if value == 0.0 else value


def canonical_value(value: float | bool | str) -> str:
    """One spelling per value, for the categorical soft-boost labels."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    return repr(normalise_zero(float(value)))


def boost_label(column: str, value: float | bool | str) -> str:
    return f"{column}={enc(canonical_value(value))}"


@dataclass(frozen=True, slots=True)
class _Lexical:
    text: str  # the distinct terms, encoded: membership only
    tf: dict[str, float]  # encoded term -> count
    length: float  # number of analysed terms


@dataclass(frozen=True, slots=True)
class PreparedDocument:
    """One validated document in compact form (:func:`document_fields` builds the request)."""

    segment_id: str
    row: tuple[ColumnValue, ...]  # FILTER_COLUMNS order
    entities: tuple[str, ...]  # distinct mjcf_entities, first occurrence order
    lexical: Mapping[str, _Lexical]
    events: str
    vectors: Mapping[str, F16Array | None]  # the manifest's vector fields
    blob: str


def _lexical_terms(doc: SegmentDocument) -> dict[str, list[str]]:
    sax = (doc.sax_tokens_force, doc.sax_tokens_slip, doc.sax_tokens_torque, doc.sax_tokens_ee_vel)
    out = {
        "task": analyze_text(doc.params.task_type),
        "events": analyze_text(doc.event_sequence_tokens),
        "caption_en": analyze_text(doc.auto_caption_en),
        "caption_ja": analyze_text(japanese_field_text(doc.auto_caption_ja)),
        "entities": analyze_text(" ".join(doc.mjcf_entities)),
    }
    out.update({name: analyze_sax(t) for name, t in zip(SAX_LEXICAL_FIELDS, sax, strict=True)})
    return out


def _lexical(segment_id: str, name: str, terms: list[str], raw: list[str]) -> _Lexical:
    counts = Counter(terms)
    tf = {enc(term): float(n) for term, n in counts.items()}
    # the raw event tokens are indexed too: the event_phrase candidates are looked up by them
    words = list(dict.fromkeys([*tf, *(enc(t) for t in raw)]))
    if any(len(word) > MAX_INDEX_TOKEN_CHARS for word in words):
        raise RejectedDocument(
            f"{segment_id}: a term of lexical field {name!r} is too long to be searchable"
        )
    text = " ".join(words)
    if len(text) > MAX_INDEX_FIELD_CHARS:
        raise RejectedDocument(
            f"{segment_id}: the terms of lexical field {name!r} exceed "
            f"{MAX_INDEX_FIELD_CHARS} characters and would not all be searchable"
        )
    return _Lexical(text=text, tf=tf, length=float(len(terms)))


def prepare_document(doc: SegmentDocument, dims: Mapping[str, int]) -> PreparedDocument:
    """Validate ``doc`` against the manifest ``dims`` and the server; :class:`RejectedDocument`
    for a document that cannot be indexed exactly."""
    sid = doc.segment_id
    vectors: dict[str, F16Array | None] = {name: None for name in dims}
    encoded: dict[str, str | None] = {}
    for name in VECTOR_FIELD_NAMES:
        raw: list[float] | None = getattr(doc.vectors, name)
        encoded[name] = None
        if raw is None:
            continue
        expected = dims.get(name)
        if expected is None:
            raise RejectedDocument(f"{sid}: vector field {name!r} is not in the index manifest")
        if len(raw) != expected:
            raise RejectedDocument(f"{sid}: {name} has dims {len(raw)}, manifest says {expected}")
        with np.errstate(over="ignore"):  # overflow is caught by the isfinite check below
            arr = np.asarray(raw, dtype=np.float16)
        if not np.isfinite(arr).all():
            raise RejectedDocument(f"{sid}: {name} is not representable in float16")
        vectors[name] = arr
        encoded[name] = base64.b64encode(arr.astype("<f2").tobytes()).decode("ascii")
    if not holds_segment_id(sid):
        raise RejectedDocument(
            f"{sid[:80]!r}: segment_id is longer than {MAX_SEGMENT_ID_BYTES} bytes or holds "
            "characters the server refuses"
        )
    row = tuple(extract_row(doc))
    for column, value in zip(FILTER_COLUMNS, row, strict=True):
        if isinstance(value, str) and not server_holds(value):
            raise RejectedDocument(f"{sid}: {column.path} holds characters the server refuses")
    entities = tuple(dict.fromkeys(doc.mjcf_entities))
    if not all(server_holds(name) for name in entities):
        raise RejectedDocument(f"{sid}: mjcf_entities holds characters the server refuses")
    try:
        terms = _lexical_terms(doc)
        events = doc.event_sequence_tokens.split()
        lexical = {
            name: _lexical(sid, name, terms[name], events if name == "events" else [])
            for name in LEXICAL_FIELD_NAMES
        }
        data = doc.model_dump(mode="json", exclude={"vectors"})
        data["vectors"] = encoded
        blob = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    except UnicodeError as exc:
        reason = type(exc).__name__
        raise RejectedDocument(f"{sid}: text that is not valid Unicode ({reason})") from None
    return PreparedDocument(
        segment_id=sid,
        row=row,
        entities=entities,
        lexical=lexical,
        events=doc.event_sequence_tokens,
        vectors=vectors,
        blob=blob,
    )


def document_fields(prepared: PreparedDocument, index_id: str) -> dict[str, Any]:
    """The Vespa ``fields`` of a put (a put replaces the whole document)."""
    fields: dict[str, Any] = {"index_id": index_id}
    boost_num: dict[str, float] = {}
    boost_cat: dict[str, float] = {}
    for column, value in zip(FILTER_COLUMNS, prepared.row, strict=True):
        if value is None:
            continue
        name = column_name(column.path)
        if column.kind is FilterKind.numeric:
            assert isinstance(value, float)
            value = normalise_zero(value)
            boost_num[name] = value
        fields[name] = value
        boost_cat[boost_label(name, value)] = 1.0
    fields[_ENTITY_ATTRIBUTE] = list(prepared.entities)
    for name, lexical in prepared.lexical.items():
        fields[f"lex_{name}"] = lexical.text
        fields[f"tf_{name}"] = {"cells": lexical.tf}
        fields[f"len_{name}"] = lexical.length
    fields["events"] = prepared.events
    for name, vector in prepared.vectors.items():
        fields[f"has_{name}"] = vector is not None
        if vector is not None:
            fields[f"vec_{name}"] = {"values": vector.astype(np.float64).tolist()}
    fields["boost_num"] = {"cells": boost_num}
    fields["boost_cat"] = {"cells": boost_cat}
    fields["self_key"] = {"cells": {enc(prepared.segment_id): 1.0}}
    fields["doc"] = prepared.blob
    return fields


def decode_document(blob: str) -> SegmentDocument:
    """The document stored in the ``doc`` field; ``ValueError`` when it is damaged."""
    try:
        data: dict[str, Any] = json.loads(blob)
        stored: dict[str, str | None] = data["vectors"]
        values: dict[str, Any] = {}
        for name in VECTOR_FIELD_NAMES:
            text = stored[name]
            values[name] = (
                None
                if text is None
                else np.frombuffer(base64.b64decode(text, validate=True), dtype="<f2")
                .astype(np.float64)
                .tolist()
            )
        data["vectors"] = SegmentVectors.model_construct(**values)
        return build_document(data)
    except (KeyError, TypeError, binascii.Error) as exc:
        raise ValueError(f"damaged stored document: {type(exc).__name__}: {exc}") from None
