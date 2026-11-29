"""Columnar view of a corpus' segments for label generation (vectorised, corpus-size agnostic).

L5 (``ltr``): imports ``schemas`` and ``storage`` only. A :class:`SegmentTable` holds, per segment,
only GROUND-TRUTH scenario metadata (episode parameters and outcomes copied into the segment, the
GT event token sequence, the phase) as numpy columns, so a label rule is a handful of array
comparisons per query instead of a Python loop over (query, segment) pairs.

Columns used by the label rules (all ground truth, none of them is a search-time measurement):

* ``robot_model`` / ``task_type`` / ``ctrl_mode`` / ``object_shape`` / ``failure_mode`` / ``phase``:
  categorical columns with ``-1`` for "unknown". ``object_shape`` is the suffix of the
  ``object_*`` MJCF entity (``object_cylinder`` -> ``cylinder``).
* ``object_mass_kg`` / ``surface_friction`` / ``physics_stability_score``: float64, ``NaN`` unknown.
* ``task_success``: int8 (``-1`` unknown, ``0`` false, ``1`` true).
* ``event_tokens``: the GT ``event_sequence_tokens`` of the segment, interned as ``seq_id``.
* ``phase``: an ``event_phase`` segment's own ``phase_label``; a sliding segment has none, so it
  gets the phase of the episode's event-phase interval with the largest temporal overlap, provided
  that interval covers at least ``phase_min_overlap_frac`` of the segment (else unknown).

``doc_fields`` keeps the remaining numeric document fields (``params.*`` and ``sensor_stats.*``)
for the leakage diagnostics only; label rules and the query generator never read it.

Corpus identity: :func:`load_corpus_table` selects the episodes of the catalog whose ``run_id`` is
the corpus name and reads each episode's ``annotation.json`` (read only). The corpus fingerprint is
the sha256 over the sorted ``episode_id:annotation digest`` lines, so any re-annotation changes it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.tier1_splits import episode_fold, split_name
from robosearch.storage.annotation_store import AnnotationRecord, AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths

__all__ = [
    "CatColumn",
    "LabelDataError",
    "SegmentFacts",
    "SegmentRow",
    "SegmentTable",
    "load_corpus_table",
    "rows_from_record",
    "table_from_annotations",
    "table_from_rows",
]

DEFAULT_PHASE_MIN_OVERLAP_FRAC: Final[float] = 0.5
_OBJECT_PREFIX: Final[str] = "object_"

F64 = NDArray[np.float64]
I8 = NDArray[np.int8]
I16 = NDArray[np.int16]
I32 = NDArray[np.int32]
Str = NDArray[np.str_]


class LabelDataError(RuntimeError):
    """A corpus cannot be turned into a label table (messages carry no filesystem paths)."""


@dataclass(frozen=True, slots=True)
class SegmentRow:
    """One segment's ground-truth metadata (the input of :func:`table_from_rows`)."""

    segment_id: str
    episode_id: str
    segment_type: str
    start_sec: float
    end_sec: float
    phase_label: str | None
    robot_model: str | None
    task_type: str | None
    ctrl_mode: str | None
    object_mass_kg: float | None
    surface_friction: float | None
    failure_mode: str | None
    task_success: bool | None
    physics_stability_score: float | None
    object_shape: str | None
    event_tokens: tuple[str, ...]
    doc_fields: Mapping[str, float] = field(default_factory=lambda: {})


@dataclass(frozen=True, slots=True)
class SegmentFacts:
    """Everything a label rule may read about one segment (the scalar-spec input).

    ``phase`` is the (dominant) phase, see the module docstring. There is deliberately no field
    for rendering or video: labels cannot depend on whether a segment was rendered.
    """

    episode_id: str
    robot_model: str | None
    task_type: str | None
    ctrl_mode: str | None
    object_mass_kg: float | None
    surface_friction: float | None
    failure_mode: str | None
    task_success: bool | None
    physics_stability_score: float | None
    object_shape: str | None
    phase: str | None
    event_tokens: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class CatColumn:
    """A categorical column: ``codes`` index ``vocab`` (``-1`` = unknown)."""

    codes: I16
    vocab: tuple[str, ...]

    def code_of(self, value: str | None) -> int:
        """Code of ``value``; ``-1`` when it is ``None`` or not in the vocabulary."""
        if value is None:
            return -1
        try:
            return self.vocab.index(value)
        except ValueError:
            return -1

    def value_at(self, i: int) -> str | None:
        code = int(self.codes[i])
        return None if code < 0 else self.vocab[code]

    def equals(self, value: str | None) -> NDArray[np.bool_]:
        """Mask of rows equal to ``value``; all-False when ``value`` is unknown to the table.

        Never matches an unknown (``-1``) row: an out-of-vocabulary query value must not equal a
        missing table value.
        """
        code = self.code_of(value)
        if code < 0:
            return np.zeros(self.codes.shape, dtype=np.bool_)
        return self.codes == code

    def isin(self, values: Iterable[str]) -> NDArray[np.bool_]:
        out = np.zeros(self.codes.shape, dtype=np.bool_)
        for v in values:
            out |= self.equals(v)
        return out


def _categorical(values: Sequence[str | None]) -> CatColumn:
    vocab = tuple(sorted({v for v in values if v is not None}))
    index = {v: i for i, v in enumerate(vocab)}
    codes = np.array([-1 if v is None else index[v] for v in values], dtype=np.int16)
    return CatColumn(codes=codes, vocab=vocab)


def _opt_float(values: Sequence[float | None]) -> F64:
    return np.array([np.nan if v is None else v for v in values], dtype=np.float64)


@dataclass(frozen=True, eq=False)
class SegmentTable:
    """Columnar, immutable ground-truth view of one corpus (rows sorted by ``segment_id``)."""

    corpus: str
    fingerprint: str
    phase_min_overlap_frac: float
    segment_ids: Str
    episode_ids: Str
    segment_type: CatColumn
    start_sec: F64
    end_sec: F64
    episodes: tuple[str, ...]  # sorted unique episode ids
    episode_index: I32  # row -> index into ``episodes``
    robot_model: CatColumn
    task_type: CatColumn
    ctrl_mode: CatColumn
    object_shape: CatColumn
    failure_mode: CatColumn
    phase: CatColumn
    object_mass_kg: F64
    surface_friction: F64
    physics_stability_score: F64
    task_success: I8
    seq_id: I32
    sequences: tuple[tuple[str, ...], ...]
    doc_fields: Mapping[str, F64]

    @property
    def n_segments(self) -> int:
        return int(self.segment_ids.shape[0])

    @property
    def n_episodes(self) -> int:
        return len(self.episodes)

    def facts(self, i: int) -> SegmentFacts:
        """The scalar-spec view of row ``i``."""

        def num(arr: F64) -> float | None:
            v = float(arr[i])
            return None if np.isnan(v) else v

        ts = int(self.task_success[i])
        return SegmentFacts(
            episode_id=str(self.episode_ids[i]),
            robot_model=self.robot_model.value_at(i),
            task_type=self.task_type.value_at(i),
            ctrl_mode=self.ctrl_mode.value_at(i),
            object_mass_kg=num(self.object_mass_kg),
            surface_friction=num(self.surface_friction),
            failure_mode=self.failure_mode.value_at(i),
            task_success=None if ts < 0 else bool(ts),
            physics_stability_score=num(self.physics_stability_score),
            object_shape=self.object_shape.value_at(i),
            phase=self.phase.value_at(i),
            event_tokens=self.sequences[int(self.seq_id[i])],
        )

    def split_of_episodes(self, n_folds: int, seed: int) -> Str:
        """Split name of every entry of ``episodes`` (hash assignment, see ``tier1_splits``)."""
        return np.array(
            [split_name(episode_fold(e, n_folds, seed), n_folds) for e in self.episodes],
            dtype="<U5",
        )

    def split_of_segments(self, n_folds: int, seed: int) -> Str:
        """Split name of every row (the split of its episode)."""
        return self.split_of_episodes(n_folds, seed)[self.episode_index]


def _dominant_phases(
    starts: F64, ends: F64, own: Sequence[str | None], is_phase: Sequence[bool], min_frac: float
) -> list[str | None]:
    """Phase of each segment of ONE episode (own label, else largest-overlap event phase)."""
    idx = [i for i, p in enumerate(is_phase) if p and own[i] is not None]
    out: list[str | None] = [own[i] if is_phase[i] else None for i in range(len(own))]
    if not idx:
        return out
    order = sorted(idx, key=lambda i: (float(starts[i]), i))
    p_start, p_end = starts[order], ends[order]
    p_label = [own[i] for i in order]
    for i in range(len(own)):
        if is_phase[i]:
            continue
        overlap = np.minimum(ends[i], p_end) - np.maximum(starts[i], p_start)
        best = int(np.argmax(overlap))  # ties: earliest phase
        length = float(ends[i] - starts[i])
        if overlap[best] > 0.0 and length > 0.0 and overlap[best] / length >= min_frac - 1e-12:
            out[i] = p_label[best]
    return out


def table_from_rows(
    rows: Iterable[SegmentRow],
    *,
    corpus: str,
    fingerprint: str,
    phase_min_overlap_frac: float = DEFAULT_PHASE_MIN_OVERLAP_FRAC,
) -> SegmentTable:
    """Build the columnar table; rows are sorted by ``segment_id`` (deterministic order)."""
    ordered = sorted(rows, key=lambda r: r.segment_id)
    if len({r.segment_id for r in ordered}) != len(ordered):
        raise LabelDataError("duplicate segment_id in the corpus rows")
    n = len(ordered)
    episodes = tuple(sorted({r.episode_id for r in ordered}))
    ep_pos = {e: i for i, e in enumerate(episodes)}
    ep_index = np.array([ep_pos[r.episode_id] for r in ordered], dtype=np.int32)

    phase: list[str | None] = [None] * n
    by_ep: dict[int, list[int]] = {}
    for i, e in enumerate(ep_index.tolist()):
        by_ep.setdefault(e, []).append(i)
    starts_all = np.array([r.start_sec for r in ordered], dtype=np.float64)
    ends_all = np.array([r.end_sec for r in ordered], dtype=np.float64)
    for members in by_ep.values():
        sel = np.array(members, dtype=np.int64)
        got = _dominant_phases(
            starts_all[sel],
            ends_all[sel],
            [ordered[i].phase_label for i in members],
            [ordered[i].segment_type == "event_phase" for i in members],
            phase_min_overlap_frac,
        )
        for i, p in zip(members, got, strict=True):
            phase[i] = p

    sequences = tuple(sorted({r.event_tokens for r in ordered}))
    seq_pos = {s: i for i, s in enumerate(sequences)}
    keys = sorted({k for r in ordered for k in r.doc_fields})
    doc = {
        k: np.array([r.doc_fields.get(k, np.nan) for r in ordered], dtype=np.float64) for k in keys
    }
    task_success = np.array(
        [-1 if r.task_success is None else int(r.task_success) for r in ordered], dtype=np.int8
    )
    return SegmentTable(
        corpus=corpus,
        fingerprint=fingerprint,
        phase_min_overlap_frac=phase_min_overlap_frac,
        segment_ids=np.array([r.segment_id for r in ordered], dtype=np.str_),
        episode_ids=np.array([r.episode_id for r in ordered], dtype=np.str_),
        segment_type=_categorical([r.segment_type for r in ordered]),
        start_sec=starts_all,
        end_sec=ends_all,
        episodes=episodes,
        episode_index=ep_index,
        robot_model=_categorical([r.robot_model for r in ordered]),
        task_type=_categorical([r.task_type for r in ordered]),
        ctrl_mode=_categorical([r.ctrl_mode for r in ordered]),
        object_shape=_categorical([r.object_shape for r in ordered]),
        failure_mode=_categorical([r.failure_mode for r in ordered]),
        phase=_categorical(phase),
        object_mass_kg=_opt_float([r.object_mass_kg for r in ordered]),
        surface_friction=_opt_float([r.surface_friction for r in ordered]),
        physics_stability_score=_opt_float([r.physics_stability_score for r in ordered]),
        task_success=task_success,
        seq_id=np.array([seq_pos[r.event_tokens] for r in ordered], dtype=np.int32),
        sequences=sequences,
        doc_fields=doc,
    )


# ------------------------------------------------------------------------------ lake loading
def _object_shape(entities: Iterable[str]) -> str | None:
    for name in entities:
        if name.startswith(_OBJECT_PREFIX) and len(name) > len(_OBJECT_PREFIX):
            return name[len(_OBJECT_PREFIX) :]
    return None


def rows_from_record(record: AnnotationRecord) -> list[SegmentRow]:
    """Ground-truth rows of one annotation record (one per segment)."""
    rows: list[SegmentRow] = []
    for seg in record.segments:
        p = seg.params
        doc: dict[str, float] = {}
        for prefix, model in (("params", p), ("sensor_stats", seg.sensor_stats)):
            for name, value in model.model_dump().items():
                if isinstance(value, bool | int | float):
                    doc[f"{prefix}.{name}"] = float(value)
        rows.append(
            SegmentRow(
                segment_id=seg.segment_id,
                episode_id=seg.episode_id,
                segment_type=seg.segment_type.value,
                start_sec=seg.start_sec,
                end_sec=seg.end_sec,
                phase_label=None if seg.phase_label is None else seg.phase_label.value,
                robot_model=p.robot_model,
                task_type=p.task_type,
                ctrl_mode=p.ctrl_mode.value,
                object_mass_kg=p.object_mass_kg,
                surface_friction=p.surface_friction,
                failure_mode=p.failure_mode.value,
                task_success=p.task_success,
                physics_stability_score=p.physics_stability_score,
                object_shape=_object_shape(seg.mjcf_entities),
                event_tokens=tuple(t for t in seg.event_sequence_tokens.split(" ") if t),
                doc_fields=doc,
            )
        )
    return rows


def table_from_annotations(
    items: Iterable[tuple[AnnotationRecord, str]],
    *,
    corpus: str,
    phase_min_overlap_frac: float = DEFAULT_PHASE_MIN_OVERLAP_FRAC,
) -> SegmentTable:
    """Table of ``(record, annotation digest)`` pairs; the fingerprint hashes the digests."""
    rows: list[SegmentRow] = []
    lines: list[str] = []
    for record, digest in items:
        rows.extend(rows_from_record(record))
        lines.append(f"{record.episode_id}:{digest}")
    fingerprint = hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    return table_from_rows(
        rows,
        corpus=corpus,
        fingerprint=fingerprint,
        phase_min_overlap_frac=phase_min_overlap_frac,
    )


def load_corpus_table(
    lake: LakePaths,
    corpus: str,
    *,
    phase_min_overlap_frac: float = DEFAULT_PHASE_MIN_OVERLAP_FRAC,
    allow_missing: bool = False,
) -> SegmentTable:
    """Table of the annotated episodes of corpus ``corpus`` (catalog ``run_id``); read only.

    Raises :class:`LabelDataError` when the corpus has no episode, or an episode has no
    annotation record (unless ``allow_missing``, which skips those episodes).
    """
    episodes = Catalog(lake).query_episodes(run_id=corpus)
    if not episodes:
        raise LabelDataError(f"corpus {corpus!r} has no episodes in the catalog")
    store = AnnotationStore(lake)
    items: list[tuple[AnnotationRecord, str]] = []
    missing = 0
    for episode in episodes:
        got = store.read_with_digest(episode.episode_id)
        if got is None:
            missing += 1
            continue
        items.append(got)
    if missing and not allow_missing:
        raise LabelDataError(
            f"{missing} of {len(episodes)} episodes of {corpus!r} are not annotated"
        )
    if not items:
        raise LabelDataError(f"no annotated episode in corpus {corpus!r}")
    return table_from_annotations(
        items, corpus=corpus, phase_min_overlap_frac=phase_min_overlap_frac
    )
