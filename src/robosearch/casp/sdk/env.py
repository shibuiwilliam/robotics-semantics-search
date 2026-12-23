"""The run-scoped environment of the SDK (ADR-0024 D-4, D-5): snapshot, structure cache, meter.

:class:`SdkEnv` is what every primitive closes over. It holds

* the **episode snapshot**: ONE read of the run's episode rows at open (``Catalog.get_episode``
  costs about 25 ms per call, so a per-call read is out), pinned by the row count and a sha256
  over the canonical records ordered by ``episode_id``, re-checkable with :meth:`SdkEnv.recheck`;
* the :class:`~robosearch.casp.base.StructureReader` behind a per-episode cache (the ordered event
  tokens and the segment rows of an episode are read at most once per run);
* the optional :class:`~robosearch.casp.base.SearchPrimitiveHost` (``None`` in the read-only tests;
  S2 fills ``search`` and ``similar``);
* a :class:`Meter` (call and row charges, deadline check; :class:`NullMeter` charges nothing);
* the seed for ``quota_select`` and the run-level caveat accumulator (:class:`RunProvenance`).

Nothing here writes: the catalog is the read-only Protocol, the structure reader returns documents.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol, runtime_checkable

import numpy as np

from robosearch.casp.base import CatalogReader, SearchPrimitiveHost, StructureReader
from robosearch.schemas import (
    CASP_SEARCH_MAX_TOP_K,
    DEFAULT_OBSERVATION_TOKEN_CAP,
    EPISODE_FIELDS,
    Caveat,
    CaveatCode,
    CellValue,
    EpisodeRecord,
    EvidencePins,
    canonical_json_bytes,
)
from robosearch.schemas.segment import SegmentType

from .errors import SdkError
from .values import MAX_ROWS, Row, SegmentSet

__all__ = [
    "PRIMITIVE_COST_CLASS",
    "EpisodeSnapshot",
    "EpisodeStructure",
    "Meter",
    "NmsHook",
    "NullMeter",
    "RunProvenance",
    "SdkEnv",
    "StructureCache",
    "episode_row",
]

MAX_EVENTS_IN_FACTS: Final[int] = 30
"""``facts`` lists at most this many ordered event tokens (3 of the 6,000 episodes of
``bench-diverse`` have more; the full list is used by ``check``)."""

NmsHook = Callable[[SegmentSet], SegmentSet]
"""Runs Temporal IoU NMS on an unclean segment set (provided by the retrieval part, S2)."""

PRIMITIVE_COST_CLASS: Final[Mapping[str, str]] = {
    "episodes": "cheap",
    "twins": "cheap",
    "facts": "cheap",
    "segments_of": "moderate",
    "episode_of": "free",
    "group_by": "free",
    "table": "free",
    "count": "free",
    "count_where": "free",
    "rate": "free",
    "mean": "free",
    "median": "free",
    "where": "free",
    "sort": "free",
    "take": "free",
    "dedupe": "free",
    "union": "free",
    "quota_select": "cheap",
    "coverage": "free",
    "check": "cheap",
    "show": "free",
    "summary": "free",
    "evidence": "free",
}
"""Cost class charged per call of each primitive (the registry of P8-E1 is the single source and
must equal this table; structure reads add one ``moderate`` charge each)."""


# ------------------------------------------------------------------------------------- meter
@runtime_checkable
class Meter(Protocol):
    """What the runtime charges (ADR-0024 D-5). ``charge_*`` and ``check_deadline`` raise the
    runtime's own budget exception when a limit is exceeded; the SDK never catches it."""

    def charge_call(self, cost_class: str) -> None: ...

    def charge_rows(self, n: int) -> None: ...

    def check_deadline(self) -> None: ...


class NullMeter:
    """A meter that charges nothing (tests and the oracle checks)."""

    def charge_call(self, cost_class: str) -> None:
        return None

    def charge_rows(self, n: int) -> None:
        return None

    def check_deadline(self) -> None:
        return None


# ------------------------------------------------------------------------ run-level caveats
_NON_EXHAUSTIVE_TEXT: Final[str] = (
    f"search is capped at {CASP_SEARCH_MAX_TOP_K} hits per result, 200 per leg and 300 fused: "
    "recall is not guaranteed"
)
_WITHIN_TEXT: Final[str] = (
    "within= was applied as a post-filter of the fused top 300: fewer hits than asked, "
    "even none, can come back"
)
_FILTER_AFTER_NMS_TEXT: Final[str] = (
    "a filter ran after NMS: it can lose recall (filter first with search(filters=...))"
)
_TRUNCATED_TEXT: Final[str] = "the output was cut at its size cap"


class RunProvenance:
    """The run-level caveat accumulator (ADR-0024 D-4): once a non-exhaustive primitive was called
    the result carries the caveat, whatever the policy does afterwards. S2 calls
    :meth:`note_call` for ``search``/``similar``; ``ctx.result`` reads :meth:`caveats`.
    """

    def __init__(self) -> None:
        self._non_exhaustive: dict[str, None] = {}
        self._codes: set[CaveatCode] = set()

    def note_call(self, primitive: str, *, exhaustive: bool) -> None:
        """Record a primitive call; a non-exhaustive one adds the search-cap caveat."""
        if not exhaustive:
            self._non_exhaustive.setdefault(primitive, None)
            self._codes.add("non_exhaustive_search")

    def note_within_post_filter(self) -> None:
        self._codes.add("within_post_filter")

    def note_filter_after_nms(self) -> None:
        self._codes.add("filter_after_nms")

    def note_output_truncated(self) -> None:
        self._codes.add("output_truncated")

    @property
    def non_exhaustive_called(self) -> bool:
        return "non_exhaustive_search" in self._codes

    def caveats(self) -> tuple[Caveat, ...]:
        """The caveats of the run so far, in the fixed order of ``CAVEAT_CODES``."""
        out: list[Caveat] = []
        names = tuple(self._non_exhaustive)
        if "non_exhaustive_search" in self._codes:
            suffix = f" ({', '.join(names)})" if names else ""
            out.append(
                Caveat(
                    code="non_exhaustive_search",
                    text=_NON_EXHAUSTIVE_TEXT + suffix,
                    primitives=tuple(n for n in names if n in ("search", "similar")),
                )
            )
        if "within_post_filter" in self._codes:
            out.append(Caveat(code="within_post_filter", text=_WITHIN_TEXT, primitives=("search",)))
        if "filter_after_nms" in self._codes:
            out.append(Caveat(code="filter_after_nms", text=_FILTER_AFTER_NMS_TEXT))
        if "output_truncated" in self._codes:
            out.append(Caveat(code="output_truncated", text=_TRUNCATED_TEXT))
        return tuple(out)


# ----------------------------------------------------------------------------- the snapshot
def _scalar(value: object) -> CellValue:
    """A JSON scalar of a ``controller_params`` entry, or ``None`` for anything else."""
    if value is None or isinstance(value, str | bool | int | float):
        return value
    return None


def episode_row(record: EpisodeRecord) -> Row:
    """The :data:`~robosearch.schemas.EPISODE_FIELDS` row of an episode record.

    ``shape``, ``material`` and ``style`` come from ``controller_params`` (``target_object``,
    ``material_class``, ``controller_style``); the three ``variation_*`` keys likewise;
    ``in_family`` is derived (``variation_family_id`` is set).
    """
    params = record.controller_params
    family = params.get("variation_family_id")
    family_id = family if isinstance(family, str) and family else None
    values: dict[str, CellValue] = {
        "episode_id": record.episode_id,
        "run_id": record.run_id,
        "robot_model": record.robot_model,
        "task_type": record.task_type,
        "ctrl_mode": record.ctrl_mode.value,
        "controller_id": record.controller_id,
        "object_mass_kg": float(record.object_mass_kg),
        "surface_friction": float(record.surface_friction),
        "gravity_mps2": float(record.gravity_mps2),
        "lighting_preset": record.lighting_preset,
        "disturbance_force_n": float(record.disturbance_force_n),
        "duration_sec": float(record.duration_sec),
        "task_success": bool(record.task_success),
        "failure_mode": record.failure_mode.value,
        "total_energy_j": float(record.total_energy_j),
        "physics_stability_score": float(record.physics_stability_score),
        "rendered": bool(record.rendered),
        "shape": _scalar(params.get("target_object")),
        "material": _scalar(params.get("material_class")),
        "style": _scalar(params.get("controller_style")),
        "variation_family_id": family_id,
        "variation_axis": _scalar(params.get("variation_axis")) if family_id else None,
        "variation_member": _scalar(params.get("variation_member")) if family_id else None,
        "in_family": family_id is not None,
    }
    return Row(EPISODE_FIELDS, tuple(values[name] for name in EPISODE_FIELDS))


@dataclass(frozen=True)
class EpisodeSnapshot:
    """The run-scoped, read-only copy of the episode rows (loaded once, pinned, re-checkable)."""

    run_id: str
    rows: tuple[Row, ...]
    sha256: str
    by_id: Mapping[str, int]
    families: Mapping[str, tuple[int, ...]]
    _distinct: dict[str, tuple[str, ...]] = field(default_factory=lambda: {}, repr=False)

    @property
    def count(self) -> int:
        return len(self.rows)

    def row(self, episode_id: str) -> Row | None:
        index = self.by_id.get(episode_id)
        return None if index is None else self.rows[index]

    def distinct(self, column: str) -> tuple[str, ...]:
        """The sorted distinct non-null string values of ``column`` (cached)."""
        cached = self._distinct.get(column)
        if cached is not None:
            return cached
        i = EPISODE_FIELDS.index(column)
        values = sorted({v for r in self.rows if isinstance(v := r.values[i], str)})
        self._distinct[column] = tuple(values)
        return self._distinct[column]

    @staticmethod
    def digest(records: Sequence[EpisodeRecord]) -> str:
        """sha256 over the canonical JSON of every record, one line each, ordered by episode id."""
        h = hashlib.sha256()
        for rec in sorted(records, key=lambda r: r.episode_id):
            h.update(canonical_json_bytes(rec.model_dump(mode="json")))
            h.update(b"\n")
        return h.hexdigest()

    @classmethod
    def load(cls, catalog: CatalogReader, run_id: str) -> EpisodeSnapshot:
        """Read the episodes of ``run_id`` once (at most :data:`MAX_ROWS`) and pin them."""
        if not run_id:
            raise SdkError("BadRunId", "the snapshot needs a non-empty run id")
        records = sorted(
            catalog.query_episodes(run_id=run_id, limit=MAX_ROWS + 1), key=lambda r: r.episode_id
        )
        if len(records) > MAX_ROWS:
            raise SdkError(
                "RowCap",
                f"run {run_id!r} has more than {MAX_ROWS} episodes",
                "the SDK serves at most 20,000 episode rows per run",
            )
        rows = tuple(episode_row(r) for r in records)
        by_id = {r.episode_id: i for i, r in enumerate(records)}
        fam: dict[str, list[int]] = {}
        fam_col = EPISODE_FIELDS.index("variation_family_id")
        for i, row in enumerate(rows):
            fid = row.values[fam_col]
            if isinstance(fid, str):
                fam.setdefault(fid, []).append(i)
        return cls(
            run_id=run_id,
            rows=rows,
            sha256=cls.digest(records),
            by_id=by_id,
            families={k: tuple(v) for k, v in fam.items()},
        )

    def verify(self, catalog: CatalogReader) -> None:
        """Re-read the run and compare count and digest; a mismatch is an ``SdkError``."""
        fresh = EpisodeSnapshot.load(catalog, self.run_id)
        if fresh.count != self.count or fresh.sha256 != self.sha256:
            raise SdkError(
                "SnapshotChanged",
                f"the episode rows of run {self.run_id!r} changed during the run "
                f"({self.count} -> {fresh.count} rows)",
                "the answer was computed from a snapshot that no longer matches the catalog",
            )


# ------------------------------------------------------------------------- structure cache
@dataclass(frozen=True, slots=True)
class EpisodeStructure:
    """What the structure reader returned for one episode, in ``(start_sec, segment_id)`` order.

    ``events`` is the ordered event sequence of the episode: the ``event_sequence_tokens`` of its
    ``event_phase`` segments concatenated (ADR-0024 D-13a); ``segment_events`` maps each segment
    id to its own tokens (for the segment-level ``has_events`` with ``max_gap``).
    """

    segment_rows: tuple[tuple[CellValue, ...], ...]
    events: tuple[str, ...]
    segment_events: Mapping[str, tuple[str, ...]]


class StructureCache:
    """Per-run cache of :class:`EpisodeStructure` over a ``StructureReader``.

    A miss reads the episode once (one recall and one fetch in the real reader) and charges one
    ``moderate`` call; an episode that is not in the snapshot is never read (empty structure).
    """

    def __init__(self, reader: StructureReader, snapshot: EpisodeSnapshot, meter: Meter) -> None:
        self._reader = reader
        self._snapshot = snapshot
        self._meter = meter
        self._cache: dict[str, EpisodeStructure] = {}

    @property
    def reads(self) -> int:
        """Number of episodes read from the reader so far (cache misses)."""
        return len(self._cache)

    def get(self, episode_id: str) -> EpisodeStructure:
        cached = self._cache.get(episode_id)
        if cached is not None:
            return cached
        empty = EpisodeStructure((), (), {})
        if self._snapshot.row(episode_id) is None:
            return empty
        self._meter.check_deadline()
        self._meter.charge_call("moderate")
        docs = sorted(
            self._reader.segments_of(episode_id), key=lambda d: (d.start_sec, d.segment_id)
        )
        rows: list[tuple[CellValue, ...]] = []
        events: list[str] = []
        per_segment: dict[str, tuple[str, ...]] = {}
        for d in docs:
            tokens = tuple(d.event_sequence_tokens.split())
            per_segment[d.segment_id] = tokens
            if d.segment_type is SegmentType.event_phase:
                events.extend(tokens)
            rows.append(
                (
                    d.segment_id,
                    d.episode_id,
                    d.segment_type.value,
                    float(d.start_sec),
                    float(d.end_sec),
                    None if d.phase_label is None else d.phase_label.value,
                    d.event_sequence_tokens,
                )
            )
        result = EpisodeStructure(tuple(rows), tuple(events), per_segment)
        self._cache[episode_id] = result
        return result


# ---------------------------------------------------------------------------------- the env
_DEFAULT_PINS_HASH: Final[str] = "0" * 64


@dataclass(frozen=True)
class SdkEnv:
    """Everything a primitive needs; build one with :meth:`open`.

    The dataclass is frozen but holds mutable accumulators (``provenance``, ``structure``,
    ``observations``): they are the run's state, not something a policy can reach.
    """

    catalog: CatalogReader
    snapshot: EpisodeSnapshot
    structure: StructureCache
    host: SearchPrimitiveHost | None
    meter: Meter
    seed: int
    run_id: str
    pins: EvidencePins
    trace_id: str
    provenance: RunProvenance
    nms: NmsHook | None = None
    observation_token_cap: int = DEFAULT_OBSERVATION_TOKEN_CAP
    observations: list[str] = field(default_factory=lambda: [])

    @classmethod
    def open(
        cls,
        catalog: CatalogReader,
        structure: StructureReader,
        *,
        run_id: str,
        host: SearchPrimitiveHost | None = None,
        meter: Meter | None = None,
        seed: int = 0,
        pins: EvidencePins | None = None,
        trace_id: str = "casp-trace",
        nms: NmsHook | None = None,
        observation_token_cap: int = DEFAULT_OBSERVATION_TOKEN_CAP,
    ) -> SdkEnv:
        """Load the run-scoped snapshot from ``catalog`` and wire the run.

        ``pins`` defaults to ``host.pins()`` when a host is given, otherwise to an explicitly
        unpinned placeholder (all-zero index hash); ``cli_casp`` always passes the real pins.
        """
        if seed < 0:
            raise SdkError("BadSeed", "the seed must be a non-negative integer")
        used_meter: Meter = meter if meter is not None else NullMeter()
        snapshot = EpisodeSnapshot.load(catalog, run_id)
        if pins is not None:
            used_pins = pins
        elif host is not None:
            used_pins = host.pins()
        else:
            used_pins = EvidencePins(
                index_manifest_hash=_DEFAULT_PINS_HASH,
                catalog_run_id=run_id,
                corpus_fingerprint="unpinned",
            )
        return cls(
            catalog=catalog,
            snapshot=snapshot,
            structure=StructureCache(structure, snapshot, used_meter),
            host=host,
            meter=used_meter,
            seed=seed,
            run_id=run_id,
            pins=used_pins,
            trace_id=trace_id,
            provenance=RunProvenance(),
            nms=nms,
            observation_token_cap=observation_token_cap,
        )

    def recheck(self) -> None:
        """Re-read the run's episodes and compare count and digest with the pinned snapshot."""
        self.snapshot.verify(self.catalog)

    def rng_for(self, seed: int | None) -> np.random.Generator:
        """A deterministic generator for one call: depends only on the env seed and ``seed``."""
        return np.random.default_rng([self.seed, 0 if seed is None else seed])

    def ensure_clean(self, segments: SegmentSet) -> SegmentSet:
        """``segments`` after Temporal IoU NMS (a clean set is returned unchanged).

        An unclean set needs the NMS hook of the retrieval part; without one it is refused
        rather than truncated, counted or shown before NMS (invariant 7).
        """
        if segments.nms_clean:
            return segments
        if self.nms is None:
            raise SdkError(
                "NmsRequired",
                "this segment set has not been through Temporal IoU NMS",
                "only searches produce NMS-clean sets; union and sort make them unclean",
            )
        return self.nms(segments)
