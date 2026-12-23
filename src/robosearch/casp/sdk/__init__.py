"""CaSP read-only SDK primitives (ADR-0024 D-4, D-13; P8-S1 and P8-S2).

:func:`build_primitives` returns the callables a policy reaches as ``ctx.<name>``. Every callable
validates its arguments against the closed vocabularies of ``schemas.casp`` (an ``SdkError`` with
close-match hints, no absolute paths), charges the run's :class:`~.env.Meter`, and is read-only.
The interpreter (``casp/lang``) never imports this package: the runtime injects these callables
and the value types of :mod:`.values`.

S1 (this part): ``episodes``, ``twins``, ``facts``, ``segments_of``, ``episode_of``, ``group_by``,
``table``, ``count``, ``count_where``, ``rate``, ``mean``, ``median``, ``where``, ``sort``,
``take``, ``dedupe``, ``union``, ``quota_select``, ``coverage``, ``check``, ``evidence``, ``show``,
``summary``. S2 adds ``search`` and ``similar`` in ``retrieval.py`` through
``build_retrieval_primitives(env)``; ``result`` belongs to the runtime.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Final

from . import catalog_ops, present, selection, transform, verify
from .env import (
    PRIMITIVE_COST_CLASS,
    EpisodeSnapshot,
    EpisodeStructure,
    Meter,
    NmsHook,
    NullMeter,
    RunProvenance,
    SdkEnv,
    StructureCache,
    episode_row,
)
from .errors import SdkError, close_matches, quote, scrub
from .values import (
    ATTRIBUTES,
    DYNAMIC_ATTRIBUTE_TYPES,
    ITERABLE_TYPES,
    MAX_ROWS,
    Aggregate,
    CoverageReport,
    EpisodeSet,
    Groups,
    Provenance,
    Row,
    SegmentSet,
    Table,
    make_table,
    read_attribute,
    read_surface_sha256,
)

__all__ = [
    "ATTRIBUTES",
    "DYNAMIC_ATTRIBUTE_TYPES",
    "ITERABLE_TYPES",
    "MAX_ROWS",
    "PRIMITIVE_COST_CLASS",
    "S1_PRIMITIVES",
    "Aggregate",
    "CoverageReport",
    "EpisodeSet",
    "EpisodeSnapshot",
    "EpisodeStructure",
    "Groups",
    "Meter",
    "NmsHook",
    "NullMeter",
    "Provenance",
    "Row",
    "RunProvenance",
    "SdkEnv",
    "SdkError",
    "SegmentSet",
    "StructureCache",
    "Table",
    "build_primitives",
    "episode_row",
    "make_table",
    "read_attribute",
    "read_surface_sha256",
]

Primitive = Callable[..., object]

_S1_FUNCTIONS: Final[dict[str, Callable[..., object]]] = {
    "episodes": catalog_ops.episodes,
    "twins": catalog_ops.twins,
    "facts": catalog_ops.facts,
    "segments_of": catalog_ops.segments_of,
    "episode_of": catalog_ops.episode_of,
    "group_by": transform.group_by,
    "table": transform.table,
    "count": transform.count,
    "count_where": transform.count_where,
    "rate": transform.rate,
    "mean": transform.mean,
    "median": transform.median,
    "where": transform.where,
    "sort": transform.sort,
    "take": transform.take,
    "dedupe": transform.dedupe,
    "union": transform.union,
    "quota_select": selection.quota_select,
    "coverage": selection.coverage,
    "check": verify.check,
    "evidence": verify.evidence,
    "show": present.show,
    "summary": present.summary,
}

S1_PRIMITIVES: Final[tuple[str, ...]] = tuple(_S1_FUNCTIONS)
"""The primitives this part provides, in registry order of ``PRIMITIVE_NAMES``."""

# The retrieval part (P8-S2) is merged through an explicit import: its module may not exist yet.
_retrieval_builder: Callable[[SdkEnv], dict[str, Primitive]] | None
try:
    from .retrieval import (  # pyright: ignore[reportMissingImports,reportUnknownVariableType]
        build_retrieval_primitives as _imported_builder,  # pyright: ignore[reportUnknownVariableType]
    )
except ModuleNotFoundError as _exc:  # only the module itself may be missing
    if _exc.name != f"{__name__}.retrieval":
        raise
    _retrieval_builder = None
else:
    _retrieval_builder = _imported_builder  # pyright: ignore[reportUnknownVariableType]


def _bad_call(
    name: str, signature: inspect.Signature, kwargs: dict[str, object], error: TypeError
) -> SdkError:
    known = [p.name for p in signature.parameters.values() if p.kind is not p.VAR_KEYWORD]
    unknown = [k for k in kwargs if k not in known]
    if unknown and not any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values()):
        close = close_matches(unknown[0], known)
        hint = (
            f"did you mean {', '.join(close)}? " if close else ""
        ) + f"parameters: {', '.join(known)}"
        return SdkError("UnknownArgument", f"{name}: no parameter {quote(unknown[0])}", hint)
    return SdkError(
        "BadArguments", f"{name}: {scrub(str(error), 200)}", f"signature: {name}{signature}"
    )


def _guard(name: str, function: Callable[..., object]) -> Primitive:
    """Bind the call first so a wrong argument list is an ``SdkError`` with hints, not a Python
    ``TypeError``."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def call(*args: object, **kwargs: object) -> object:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError as error:
            raise _bad_call(name, signature, dict(kwargs), error) from None
        return function(*bound.args, **bound.kwargs)

    return call


def build_primitives(env: SdkEnv) -> dict[str, Primitive]:
    """The callables of the SDK for this run, keyed by primitive name (the ``ctx`` members).

    Merges ``build_retrieval_primitives(env)`` of ``casp/sdk/retrieval.py`` when that module
    exists. Calling a primitive with a wrong argument list raises :class:`SdkError`.
    """
    primitives: dict[str, Primitive] = {
        name: _guard(name, functools.partial(function, env))
        for name, function in _S1_FUNCTIONS.items()
    }
    if _retrieval_builder is not None:
        for name, function in _retrieval_builder(env).items():
            if name in primitives:
                raise SdkError("DuplicatePrimitive", f"retrieval part redefines {name}")
            primitives[name] = function
    return primitives
