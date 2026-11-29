"""Fast, schema-driven rebuild of stored `SegmentDocument` s (the hot part of ``fetch``).

Documents are validated once, at ``feed``. Re-validating them on every ``fetch`` costs ~20 us per
document (the ``StorageURI`` and regex validators dominate), which is most of a 300-id hydration.
Stored data came out of ``model_dump_json`` of a validated model, so this module rebuilds the
models with ``model_construct`` and only restores what JSON loses: enum members, nested models and
tuples. The conversion plan is derived from the model annotations when the module is imported and
RAISES for an annotation kind it does not know, so a schema change (CLAUDE.md 9.2) can never be
hydrated silently wrong: extend :func:`_conversion` together with the schema.
"""

from __future__ import annotations

import types
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Annotated, Any, Union, get_args, get_origin

from pydantic import BaseModel

from robosearch.schemas import SegmentDocument

Conversion = Callable[[Any], Any]


def _unwrap_optional(annotation: object) -> tuple[object, bool]:
    if get_origin(annotation) in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1 and len(get_args(annotation)) == 2:
            return args[0], True
    return annotation, False


def _conversion(owner: str, name: str, annotation: object) -> Conversion | None:
    """The JSON -> model value conversion of one field (``None`` = the value is used as is)."""
    base, optional = _unwrap_optional(annotation)
    origin = get_origin(base)
    convert: Conversion
    if isinstance(base, type) and issubclass(base, Enum):
        convert = base
    elif isinstance(base, type) and issubclass(base, BaseModel):
        convert = _builder(base)
    elif origin is tuple:
        convert = tuple
    elif base in (str, int, float, bool) or origin in (Annotated, list):
        return None  # JSON already holds the right type (``Annotated`` scalars, float lists)
    else:
        raise TypeError(f"hydrate: unsupported annotation {annotation!r} on {owner}.{name}")
    if optional:
        inner = convert
        return lambda v: None if v is None else inner(v)
    return convert


def _builder(model: type[BaseModel]) -> Conversion:
    plan: dict[str, Conversion] = {}
    for name, info in model.model_fields.items():
        conv = _conversion(model.__name__, name, info.annotation)
        if conv is not None:
            plan[name] = conv

    def build(data: Mapping[str, Any]) -> Any:
        if isinstance(data, BaseModel):
            return data
        values: dict[str, Any] = dict(data)
        for key, conv in plan.items():
            if key in values:
                values[key] = conv(values[key])
        return model.model_construct(**values)

    return build


_BUILD_DOCUMENT: Conversion = _builder(SegmentDocument)


def build_document(data: Mapping[str, Any]) -> SegmentDocument:
    """A `SegmentDocument` from the stored JSON dict; ``data["vectors"]`` may already be a
    (trusted) `SegmentVectors` instance."""
    doc: SegmentDocument = _BUILD_DOCUMENT(data)
    return doc
