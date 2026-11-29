"""Independent training-serving skew checker (P3-13; CLAUDE.md 1.3, 4.6, invariant 6).

This module was written WITHOUT trusting ``ltr/features.py``, the logger or the reranker. It never
imports ``robosearch.ltr.features``; the feature mapping is re-implemented below
(:func:`reference_features`) with plain Python / numpy from the raw LOGGED inputs (the persisted
query vectors, the logged ``CandidateInputs`` / ``QueryLogRecord``) and the STORED documents, from
the normative definitions in CLAUDE.md 4.6 and ADR-0010 (R3, A5, A7).

Three lines of defence compare against the logged ``FeatureLog.features`` (what training reads):

``online``     the features ``LTRReranker.rerank`` returned (``RerankedCandidate.features``),
               recorded by :class:`RecordingReranker`; tolerance :data:`FEATURE_TOL` (1e-6);
``replay``     ``replay_features``: the production offline recomputation (``compute_features`` on
               the persisted query vectors + stored documents); tolerance :data:`FEATURE_TOL`;
``reference``  the independent re-implementation of this file; tolerance :data:`REFERENCE_TOL`
               (1e-9, deliberately tighter than the 1e-6 contract: every reference value is a
               float64 computation, so anything above 1e-9 is a precision regression such as
               float32 accumulation, which the 1e-6 bound alone would let through);
``score``      model mode: the online score equals ``model.predict`` of the LOGGED feature matrix
               within :data:`SCORE_TOL` (1e-9); RRF mode: the score is ``rrf_score`` exactly.

:func:`check_skew` raises ``AssertionError`` naming every offending feature; the sensitivity tests
inject deviations into the inputs and require exactly that.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr.feature_logger import (
    FeatureLogger,
    FeatureLoggerConfig,
    iter_training_frames,
    load_query_vectors,
    read_feature_logs,
    read_query_log,
    replay_features,
)
from robosearch.ltr.ranker import LTRReranker, score_logged_features
from robosearch.ltr.trainer import (
    LGBMParams,
    SearchConfig,
    TrainedModel,
    TrainerConfig,
    TrainingSet,
    train_profile,
)
from robosearch.schemas import (
    FEATURE_SPEC,
    PRESENCE_FLAG_OF,
    CandidateInputs,
    CandidatePayload,
    FeatureLog,
    QueryLogRecord,
    RankingProfile,
    SegmentDocument,
    TsMatch,
    feature_names,
)
from robosearch.search.ranker import QueryContext, RerankedCandidate

FEATURE_TOL: Final[float] = 1e-6
"""CLAUDE.md 1.3: ``abs(online_feature - offline_feature) <= 1e-6`` for every LTR feature."""
REFERENCE_TOL: Final[float] = 1e-9
SCORE_TOL: Final[float] = 1e-9
FORCE: Final[str] = "total_normal_force_n"
NAMES: Final[tuple[str, ...]] = feature_names()
F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

LINE_ONLINE: Final[str] = "online"
LINE_REPLAY: Final[str] = "replay"
LINE_REFERENCE: Final[str] = "reference"
LINE_SCORE: Final[str] = "score"
LINE_COVERAGE: Final[str] = "coverage"
ALL_LINES: Final[tuple[str, ...]] = (
    LINE_COVERAGE,
    LINE_ONLINE,
    LINE_REPLAY,
    LINE_REFERENCE,
    LINE_SCORE,
)


# ---- independent reference
def _f64(values: Sequence[float] | NDArray[np.float32]) -> F64:
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def ref_cosine(query: NDArray[np.float32], stored: Sequence[float] | None) -> float:
    """cos(query, stored): float64, exactly rounded sums, 0.0 for an absent / zero-norm side.

    The stored document vector is a float16-grid value that is cast to float32 first (CLAUDE.md
    4.1 / ADR-0010 A8); the query vector is the persisted float32 vector (never re-encoded).
    """
    if stored is None:
        return 0.0
    d = _f64(stored)
    q = _f64(query)
    if d.shape != q.shape:
        raise AssertionError(f"query vector has {q.size} dims, the stored vector {d.size}")
    nd = math.sqrt(math.fsum((d * d).tolist()))
    nq = math.sqrt(math.fsum((q * q).tolist()))
    if nd == 0.0 or nq == 0.0:
        return 0.0
    cos = math.fsum((d * q).tolist()) / (nd * nq)
    return min(1.0, max(-1.0, cos))


def reference_levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[len(b)]


def _ordered_match(query: Sequence[str], doc: Sequence[str], max_gap: int) -> bool:
    """Brute force: strictly increasing positions, <= ``max_gap`` tokens strictly between pairs."""
    n = len(doc)

    def go(i: int, last: int) -> bool:
        if i == len(query):
            return True
        lo = 0 if last < 0 else last + 1
        hi = n - 1 if last < 0 else min(n - 1, last + 1 + max_gap)
        return any(doc[p] == query[i] and go(i + 1, p) for p in range(lo, hi + 1))

    return len(query) > 0 and go(0, -1)


def event_match(query: Sequence[str], doc: Sequence[str], max_gap: int, ordered: bool) -> bool:
    if ordered:
        return _ordered_match(query, doc, max_gap)
    if len(query) > 7:  # pragma: no cover - the router keeps queries short
        raise AssertionError("reference unordered match is brute force; query too long")
    return any(_ordered_match(list(p), doc, max_gap) for p in set(itertools.permutations(query)))


def _leg_channel(leg: str) -> str:
    return leg.split(":", 1)[0]


def _component_sum(inputs: CandidateInputs, channel: str, key: str) -> float:
    """Sum of the RAW component ``key`` over the legs of ``channel`` (0.0 when absent)."""
    values = [
        comps[key]
        for leg, comps in inputs.channel_components.items()
        if _leg_channel(leg) == channel and key in comps
    ]
    return math.fsum(values)


def _enum_value(x: object) -> str:
    return str(getattr(x, "value", x))


def reference_features(
    record: QueryLogRecord,
    qvecs: Mapping[str, NDArray[np.float32]],
    doc: SegmentDocument,
    inputs: CandidateInputs,
) -> dict[str, float]:
    """The LTR features of one (query, candidate), from the normative definitions only.

    ``qvecs`` maps ``QueryVectorKey`` VALUES to the persisted query vectors. No import of
    ``robosearch.ltr.features``: this is a second implementation, not a wrapper.
    """
    v = doc.vectors
    f: dict[str, float] = {}
    has_text = "text_to_text_emb" in qvecs
    has_example_video = any(k.startswith("example_video_to_video_") for k in qvecs)
    has_params = len(record.param_targets) > 0
    has_video = v.video_emb_wrist is not None or v.video_emb_third_person is not None
    ts: TsMatch | None = inputs.ts_match

    def cos(key: str, stored: Sequence[float] | None) -> float:
        q = qvecs.get(key)
        return 0.0 if q is None or stored is None else ref_cosine(q, stored)

    # presence flags
    f["has_video_emb"] = 1.0 if has_video else 0.0
    f["has_robot_emb"] = 1.0 if v.motion_sensor_emb_robot is not None else 0.0
    f["has_dtw"] = 1.0 if ts is not None else 0.0
    f["has_query_text"] = 1.0 if has_text else 0.0
    f["has_param_targets"] = 1.0 if has_params else 0.0
    f["has_example_video"] = 1.0 if has_example_video else 0.0

    # lexical / symbolic (raw components, summed over the legs of the channel)
    f["bm25_caption"] = _component_sum(inputs, "bm25f", "caption")
    f["bm25_entities"] = _component_sum(inputs, "bm25f", "entities")
    f["bm25_sax_force"] = _component_sum(inputs, "sax_ngram", "sax_force")
    eq = record.plan.event_query
    if eq is None:
        f["event_jaccard"], f["event_levenshtein_norm"], f["event_order_match"] = 0.0, 1.0, 0.0
    else:
        q_tokens = [_enum_value(t) for t in eq.tokens]
        d_tokens = doc.event_sequence_tokens.split(" ") if doc.event_sequence_tokens else []
        union = set(q_tokens) | set(d_tokens)
        f["event_jaccard"] = len(set(q_tokens) & set(d_tokens)) / len(union) if union else 0.0
        f["event_levenshtein_norm"] = reference_levenshtein(q_tokens, d_tokens) / max(
            len(q_tokens), len(d_tokens)
        )
        f["event_order_match"] = (
            1.0 if event_match(q_tokens, d_tokens, eq.max_gap, eq.ordered) else 0.0
        )

    # dense
    f["cos_text_caption"] = cos("text_to_text_emb", v.text_emb)
    f["cos_text_video_wrist"] = cos("text_to_video_wrist", v.video_emb_wrist)
    f["cos_text_video_third"] = cos("text_to_video_third", v.video_emb_third_person)
    f["cos_video_video_wrist"] = cos("example_video_to_video_wrist", v.video_emb_wrist)
    f["cos_motion_canonical"] = cos("motion_to_canonical", v.motion_sensor_emb_canonical)
    f["cos_motion_robot"] = cos("motion_to_robot", v.motion_sensor_emb_robot)

    # exact time series (force channel only for the *_force features)
    wave = record.plan.ts_query_waveform
    if ts is None:
        for name in ("subseq_dtw_canonical", "subseq_dtw_force", "xcorr_peak_force"):
            f[name] = 0.0
        f["duration_ratio"] = 0.0
    else:
        f["subseq_dtw_canonical"] = ts.distance
        f["subseq_dtw_force"] = ts.channel_distances.get(FORCE, 0.0)
        f["xcorr_peak_force"] = ts.xcorr_peak.get(FORCE, 0.0)
        f["duration_ratio"] = (
            0.0 if not wave else (ts.match_end_sec - ts.match_start_sec) / (len(wave) / 50.0)
        )

    # parameter proximity
    targets = dict(record.param_targets)
    p = doc.params

    def delta(doc_value: float, key: str) -> float:
        t = targets.get(key)
        return 0.0 if t is None or isinstance(t, str) else abs(doc_value - float(t))

    def exact(doc_value: object, key: str) -> float:
        t = targets.get(key)
        return 1.0 if isinstance(t, str) and _enum_value(doc_value) == t else 0.0

    f["delta_mass_abs"] = delta(p.object_mass_kg, "object_mass_kg")
    f["delta_friction_abs"] = delta(p.surface_friction, "surface_friction")
    f["robot_model_exact"] = exact(p.robot_model, "robot_model")
    f["ctrl_mode_exact"] = exact(p.ctrl_mode, "ctrl_mode")
    f["task_type_exact"] = exact(p.task_type, "task_type")

    # item quality
    s = doc.sensor_stats
    f["task_success_flag"] = 1.0 if p.task_success else 0.0
    f["physics_stability_score"] = float(p.physics_stability_score)
    f["sensor_snr_db"] = float(s.sensor_snr_db)
    f["anomaly_score"] = float(s.anomaly_score)
    f["torque_sat_ratio"] = float(s.torque_sat_ratio)
    f["segment_entropy"] = float(s.segment_entropy)

    # cross-modality / fusion
    f["cross_modal_gap_text_video_vs_motion"] = (
        abs(f["cos_text_video_third"] - f["cos_motion_canonical"])
        if has_video and has_text
        else 0.0
    )
    f["rrf_rank_score"] = float(inputs.rrf_score)
    f["channel_hit_count"] = float(len({_leg_channel(leg) for leg in inputs.channel_ranks}))

    # D-004 gating, taken from FEATURE_SPEC.requires_modality: a missing modality zeroes the feature
    for modality, flag in PRESENCE_FLAG_OF.items():
        if f[flag] == 0.0:
            for spec in FEATURE_SPEC:
                if modality in spec.requires_modality:
                    f[spec.name] = 0.0
    missing = [n for n in NAMES if n not in f]
    extra = [n for n in f if n not in NAMES]
    if missing or extra:
        raise AssertionError(
            f"reference covers different features: missing {missing} extra {extra}"
        )
    return {n: f[n] for n in NAMES}


# ---- data under test
@dataclass(frozen=True)
class ServedQuery:
    """What one ``LTRReranker.rerank`` call saw and returned (recorded online)."""

    query_id: str
    ctx: QueryContext
    candidates: tuple[CandidatePayload, ...]
    ranked: tuple[RerankedCandidate, ...]
    displayed: tuple[str, ...] = ()


class RecordingReranker:
    """``Reranker`` proxy: delegates, and records every rerank call and the finalize order."""

    def __init__(self, inner: LTRReranker) -> None:
        self.inner = inner
        self.served: dict[str, ServedQuery] = {}
        self._lock = threading.Lock()

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        ranked = self.inner.rerank(ctx, candidates)
        with self._lock:
            if ctx.query_id in self.served:
                raise AssertionError(f"query id {ctx.query_id!r} served twice")
            self.served[ctx.query_id] = ServedQuery(
                ctx.query_id, ctx, tuple(candidates), tuple(ranked)
            )
        return ranked

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        with self._lock:
            served = self.served.get(ctx.query_id)
            if served is not None:
                self.served[ctx.query_id] = replace(served, displayed=tuple(displayed_ids))
        self.inner.finalize(ctx, displayed_ids)


@dataclass(frozen=True)
class SkewData:
    """Everything the checker needs. ``fetch`` returns the STORED documents of the given ids."""

    records: tuple[QueryLogRecord, ...]
    logs: tuple[FeatureLog, ...]
    served: Mapping[str, ServedQuery]
    fetch: Callable[[Sequence[str]], list[SegmentDocument]]
    log_root: Path
    models: Mapping[RankingProfile, TrainedModel] = field(default_factory=lambda: {})


@dataclass
class SkewReport:
    """Max |deviation| per feature and line, plus the sizes of what was compared."""

    n_queries: int = 0
    n_rows: int = 0
    deviation: dict[str, dict[str, float]] = field(default_factory=lambda: {})
    max_score_gap: float | None = None
    problems: list[str] = field(default_factory=lambda: [])

    def worst(self, line: str) -> float:
        return max(self.deviation.get(line, {}).values(), default=0.0)

    def table(self) -> str:
        lines = [f"{'feature':40s} {'online':>10s} {'replay':>10s} {'reference':>10s}"]
        for name in NAMES:
            cells = [
                self.deviation.get(line, {}).get(name, float("nan"))
                for line in (LINE_ONLINE, LINE_REPLAY, LINE_REFERENCE)
            ]
            lines.append(f"{name:40s} " + " ".join(f"{c:10.3e}" for c in cells))
        score = "n/a" if self.max_score_gap is None else f"{self.max_score_gap:.3e}"
        lines.append(f"queries={self.n_queries} candidate rows={self.n_rows} max score gap={score}")
        return "\n".join(lines)


def _bump(report: SkewReport, line: str, name: str, gap: float) -> None:
    slot = report.deviation.setdefault(line, {n: 0.0 for n in NAMES})
    if gap > slot[name] or gap != gap:
        slot[name] = gap


def _fail(report: SkewReport, line: str, tol: float, name: str, gap: float, where: str) -> None:
    if not gap <= tol:
        report.problems.append(
            f"[{line}] feature {name!r} deviates by {gap:.3e} (> {tol:.0e}) {where}"
        )


def _by_query(logs: Sequence[FeatureLog]) -> dict[str, list[FeatureLog]]:
    out: dict[str, list[FeatureLog]] = {}
    for log in logs:
        out.setdefault(log.query_id, []).append(log)
    for rows in out.values():
        rows.sort(key=lambda r: r.rank_pre_postprocess)
    return out


def vectors_by_value(record: QueryLogRecord, root: Path) -> dict[str, F32]:
    if record.query_vectors_ref is None:
        return {}
    stored = load_query_vectors(record.query_vectors_ref, root)
    return {k.value: v for k, v in stored.items()}


def check_skew(
    data: SkewData,
    *,
    lines: Sequence[str] = ALL_LINES,
    tol: float = FEATURE_TOL,
    reference_tol: float = REFERENCE_TOL,
    score_tol: float = SCORE_TOL,
) -> SkewReport:
    """Run the selected lines of defence; raise ``AssertionError`` listing every violation."""
    report = SkewReport()
    by_query = _by_query(data.logs)
    records = {r.query_id: r for r in data.records}
    report.n_queries = len(by_query)
    report.n_rows = len(data.logs)
    for qid, rows in sorted(by_query.items()):
        record = records.get(qid)
        if record is None:
            report.problems.append(f"[{LINE_COVERAGE}] feature rows of unknown query {qid!r}")
            continue
        served = data.served.get(qid)
        if LINE_COVERAGE in lines:
            _check_coverage(report, data, record, rows, served)
        docs = {d.segment_id: d for d in data.fetch([r.candidate_id for r in rows])}
        missing = [r.candidate_id for r in rows if r.candidate_id not in docs]
        if missing:
            report.problems.append(f"[{LINE_COVERAGE}] stored documents missing: {missing[:3]}")
            continue
        if LINE_ONLINE in lines:
            _check_online(report, tol, rows, served)
        if LINE_REPLAY in lines:
            gaps = replay_features([record], rows, docs.__getitem__, log_root=data.log_root)
            for name, gap in gaps.items():
                _bump(report, LINE_REPLAY, name, gap)
                _fail(report, LINE_REPLAY, tol, name, gap, f"in query {qid} (replay_features)")
        if LINE_REFERENCE in lines:
            _check_reference(report, reference_tol, record, rows, docs, data.log_root)
        if LINE_SCORE in lines:
            _check_scores(report, score_tol, data, record, rows, served)
    if LINE_SCORE in lines:
        _check_frames(report, data, score_tol)
    if report.problems:
        shown = report.problems[:25]
        more = len(report.problems) - len(shown)
        raise AssertionError(
            "training-serving skew detected:\n"
            + "\n".join(shown)
            + (f"\n... and {more} more" if more else "")
        )
    return report


# -------------------------------------------------------------------------------- line: coverage
def _check_coverage(
    report: SkewReport,
    data: SkewData,
    record: QueryLogRecord,
    rows: Sequence[FeatureLog],
    served: ServedQuery | None,
) -> None:
    qid = record.query_id
    if served is None:
        report.problems.append(f"[{LINE_COVERAGE}] query {qid!r} was never served online")
        return
    ids = [c.segment_id for c in served.candidates]
    logged = [r.candidate_id for r in rows]
    if sorted(ids) != sorted(logged):
        report.problems.append(
            f"[{LINE_COVERAGE}] query {qid!r}: {len(ids)} candidates served, "
            f"{len(logged)} logged (set differs: {sorted(set(ids) ^ set(logged))[:3]})"
        )
        return
    by_id = {c.segment_id: c for c in served.candidates}
    shown = {cid: i for i, cid in enumerate(served.displayed, start=1)}
    for row in rows:
        if row.candidate != by_id[row.candidate_id].inputs():
            report.problems.append(
                f"[{LINE_COVERAGE}] query {qid!r} candidate {row.candidate_id!r}: logged "
                "candidate inputs differ from the payload the reranker saw"
            )
        if row.rank_displayed != shown.get(row.candidate_id):
            report.problems.append(
                f"[{LINE_COVERAGE}] query {qid!r} candidate {row.candidate_id!r}: rank_displayed "
                f"{row.rank_displayed} != finalize position {shown.get(row.candidate_id)}"
            )
    if record.plan != served.ctx.plan or dict(record.param_targets) != {
        k: v for k, v in served.ctx.param_targets.items()
    }:
        report.problems.append(f"[{LINE_COVERAGE}] query {qid!r}: logged plan/targets differ")
    online_vectors = {k.value: v for k, v in served.ctx.query_vectors.items()}
    stored = vectors_by_value(record, data.log_root)
    if set(stored) != set(online_vectors) or any(
        not np.array_equal(stored[k], online_vectors[k]) for k in online_vectors if k in stored
    ):
        report.problems.append(
            f"[{LINE_COVERAGE}] query {qid!r}: the persisted query vectors are not the exact "
            "vectors used online (bitwise)"
        )


# -------------------------------------------------------------------------------- line: online
def _check_online(
    report: SkewReport,
    tol: float,
    rows: Sequence[FeatureLog],
    served: ServedQuery | None,
) -> None:
    if served is None:
        return
    online = {r.candidate_id: r.features for r in served.ranked}
    for row in rows:
        feats = online.get(row.candidate_id)
        if feats is None:
            report.problems.append(
                f"[{LINE_ONLINE}] no online features for {row.candidate_id!r} in {row.query_id!r}"
            )
            continue
        for name in NAMES:
            gap = abs(float(feats[name]) - float(row.features[name]))
            _bump(report, LINE_ONLINE, name, gap)
            _fail(
                report,
                LINE_ONLINE,
                tol,
                name,
                gap,
                f"in query {row.query_id} candidate {row.candidate_id}: "
                f"logged={row.features[name]!r} online={feats[name]!r}",
            )


# -------------------------------------------------------------------------------- line: reference
def _check_reference(
    report: SkewReport,
    tol: float,
    record: QueryLogRecord,
    rows: Sequence[FeatureLog],
    docs: Mapping[str, SegmentDocument],
    root: Path,
) -> None:
    qvecs = vectors_by_value(record, root)
    for row in rows:
        doc = docs[row.candidate_id]
        for name, vec in (
            ("text_emb", doc.vectors.text_emb),
            ("video_emb_wrist", doc.vectors.video_emb_wrist),
            ("video_emb_third_person", doc.vectors.video_emb_third_person),
            ("motion_sensor_emb_canonical", doc.vectors.motion_sensor_emb_canonical),
            ("motion_sensor_emb_robot", doc.vectors.motion_sensor_emb_robot),
        ):
            if vec is not None and not np.array_equal(
                np.asarray(vec, dtype=np.float16).astype(np.float64), np.asarray(vec, np.float64)
            ):
                report.problems.append(
                    f"[{LINE_COVERAGE}] stored {name} of {doc.segment_id!r} is not float16-exact"
                )
        expected = reference_features(record, qvecs, doc, row.candidate)
        for name in NAMES:
            gap = abs(expected[name] - float(row.features[name]))
            _bump(report, LINE_REFERENCE, name, gap)
            _fail(
                report,
                LINE_REFERENCE,
                tol,
                name,
                gap,
                f"in query {row.query_id} candidate {row.candidate_id}: "
                f"logged={row.features[name]!r} reference={expected[name]!r}",
            )


# -------------------------------------------------------------------------------- line: score
def _matrix(rows: Sequence[FeatureLog]) -> F64:
    return np.asarray([[float(r.features[n]) for n in NAMES] for r in rows], dtype=np.float64)


def _check_scores(
    report: SkewReport,
    tol: float,
    data: SkewData,
    record: QueryLogRecord,
    rows: Sequence[FeatureLog],
    served: ServedQuery | None,
) -> None:
    qid = record.query_id
    if served is None:
        return
    if [r.candidate_id for r in served.ranked] != [r.candidate_id for r in rows]:
        report.problems.append(
            f"[{LINE_SCORE}] query {qid!r}: logged rank_pre_postprocess order != served order"
        )
        return
    versions = {r.model_version for r in rows}
    online = np.asarray([r.score for r in served.ranked], dtype=np.float64)
    if len(versions) != 1 or {r.model_version for r in served.ranked} != versions:
        report.problems.append(f"[{LINE_SCORE}] query {qid!r}: model_version differs: {versions}")
        return
    version = next(iter(versions))
    if version is None:
        expected = np.asarray([r.candidate.rrf_score for r in rows], dtype=np.float64)
    else:
        model = data.models.get(record.ranking_profile)
        if model is None:
            report.problems.append(f"[{LINE_SCORE}] no model for {record.ranking_profile.value}")
            return
        expected = model.predict(_matrix(rows))
    gap = float(np.max(np.abs(online - expected))) if online.size else 0.0
    report.max_score_gap = gap if report.max_score_gap is None else max(report.max_score_gap, gap)
    if not gap <= tol:
        worst = int(np.argmax(np.abs(online - expected)))
        report.problems.append(
            f"[{LINE_SCORE}] query {qid} candidate {rows[worst].candidate_id}: online score "
            f"{online[worst]!r} != {'model.predict(logged features)' if version else 'rrf_score'} "
            f"{expected[worst]!r} (gap {gap:.3e} > {tol:.0e})"
        )


def _check_frames(report: SkewReport, data: SkewData, tol: float) -> None:
    """The TRAINING read path: ``iter_training_frames`` rebuilds the same feature matrices and the
    model applied to them reproduces the served scores (``score_logged_features``)."""
    by_query = _by_query(data.logs)
    for frame in iter_training_frames(data.log_root):
        rows = by_query.get(frame.query_id)
        if rows is None:
            continue
        gap = float(np.max(np.abs(frame.features - _matrix(rows)))) if rows else 0.0
        if not gap <= tol:
            report.problems.append(
                f"[{LINE_SCORE}] feature matrix of query {frame.query_id!r} read for training "
                f"differs from the FeatureLog rows (gap {gap:.3e})"
            )
        model = data.models.get(RankingProfile(frame.ranking_profile))
        served = data.served.get(frame.query_id)
        if model is None or served is None or frame.model_version is None:
            continue
        offline = score_logged_features(model, [frame])[frame.query_id]
        online = {r.candidate_id: r.score for r in served.ranked}
        sgap = float(np.max(np.abs(offline - np.asarray([online[c] for c in frame.candidate_ids]))))
        if not sgap <= tol:
            report.problems.append(
                f"[{LINE_SCORE}] query {frame.query_id!r}: score_logged_features differs from the "
                f"served score by {sgap:.3e}"
            )


# ---- serving harness
def small_trainer_config() -> TrainerConfig:
    """A small, fast, single-threaded LambdaMART config (seeded; sub-sampling on)."""
    return TrainerConfig.model_validate(
        {
            "seed": 5,
            "num_threads": 1,
            "num_boost_round": 25,
            "early_stopping_rounds": 10,
            "params": LGBMParams(
                num_leaves=7,
                min_data_in_leaf=10,
                learning_rate=0.1,
                feature_fraction=0.8,
                bagging_fraction=0.8,
                bagging_freq=1,
            ),
            "search": SearchConfig(max_configs=1),
        }
    )


def synthetic_training_set(seed: int) -> TrainingSet:
    """Random features over the real FEATURE_SPEC columns with a planted signal (leak-free)."""
    rng = np.random.default_rng(seed)
    col = {n: i for i, n in enumerate(NAMES)}
    counts = {"train": 40, "val": 12, "test": 12}
    n_cand = 24
    xs: list[F64] = []
    ys: list[int] = []
    qids: list[str] = []
    eids: list[str] = []
    splits: list[str] = []
    seeds: list[str] = []
    for split, nq in counts.items():
        for q in range(nq):
            grades = rng.integers(0, 5, size=n_cand)
            grades[0] = 4
            x = rng.normal(size=(n_cand, len(NAMES)))
            for name in ("cos_text_caption", "cos_motion_canonical", "task_success_flag"):
                x[:, col[name]] = grades / 4.0 + 0.3 * rng.normal(size=n_cand)
            xs.append(x)
            ys.extend(int(g) for g in grades)
            qids.extend([f"{split}-q{q}"] * n_cand)
            eids.extend(f"{split}-ep{q}-{c}" for c in range(n_cand))
            splits.extend([split] * n_cand)
            seeds.extend([f"{split}-seed{q}"] * n_cand)
    return TrainingSet(
        X=np.vstack(xs),
        y=np.asarray(ys, dtype=np.int64),
        query_ids=np.asarray(qids, dtype=np.str_),
        episode_ids=np.asarray(eids, dtype=np.str_),
        splits=np.asarray(splits, dtype=np.str_),
        seed_episode_ids=np.asarray(seeds, dtype=np.str_),
    )


def train_models(seed: int = 0) -> dict[RankingProfile, TrainedModel]:
    """One small real model per ranking profile (``train_profile`` on synthetic data)."""
    cfg = small_trainer_config()
    return {
        profile: train_profile(synthetic_training_set(seed + i), profile, cfg)
        for i, profile in enumerate(RankingProfile)
    }


def logger_config() -> FeatureLoggerConfig:
    """A roomy queue and a short flush interval: nothing may be dropped in a test."""
    return FeatureLoggerConfig.model_validate({"queue_max_items": 8192, "flush_interval_sec": 0.2})


def new_reranker(
    root: Path, models: Mapping[RankingProfile, TrainedModel] | None, *, log_only: bool
) -> tuple[RecordingReranker, FeatureLogger]:
    """``LTRReranker`` (RRF log-only or model mode) over a real ``FeatureLogger`` in ``root``."""
    logger = FeatureLogger(root, logger_config())
    inner = LTRReranker(
        None if log_only else dict(models or {}),
        logger,
        {"reaper_interval_sec": 0.0, "log_only": log_only, "pending_ttl_sec": 3600.0},
    )
    return RecordingReranker(inner), logger


def collect(
    recording: RecordingReranker,
    logger: FeatureLogger,
    root: Path,
    fetch: Callable[[Sequence[str]], list[SegmentDocument]],
    models: Mapping[RankingProfile, TrainedModel] | None = None,
) -> SkewData:
    """Close reranker THEN logger (flush order), assert nothing was lost, read the logs back."""
    recording.inner.close()
    logger.close()
    stats = logger.stats
    if stats.dropped or stats.errors:
        raise AssertionError(f"feature logger lost records: {stats}")
    ranker = recording.inner.stats
    if ranker.log_errors or ranker.log_dropped or ranker.feature_errors:
        raise AssertionError(f"reranker could not log or featurize: {ranker}")
    return SkewData(
        records=tuple(read_query_log(root)),
        logs=tuple(read_feature_logs(root)),
        served=dict(recording.served),
        fetch=fetch,
        log_root=root,
        models=dict(models or {}),
    )


# ---- planted DTW double
def fake_dtw_attach(
    ctx: QueryContext, candidates: Sequence[CandidatePayload]
) -> dict[str, TsMatch | None]:
    """Deterministic stand-in for the DTW hook (hash-seeded): ~80% of the candidates match.

    Returns raw per-channel measurements only (the features are mapped by ``ltr/features.py``).
    """
    out: dict[str, TsMatch | None] = {}
    for cand in candidates:
        digest = hashlib.sha256(
            f"{ctx.query_id.split(':')[-1]}|{cand.segment_id}".encode()
        ).digest()
        u = [b / 255.0 for b in digest[:8]]
        if u[0] < 0.2:
            out[cand.segment_id] = None
            continue
        seg = cand.segment
        start = seg.start_sec + u[1] * 0.5
        out[cand.segment_id] = TsMatch(
            distance=0.05 + 3.0 * u[2],
            match_start_sec=start,
            match_end_sec=start + 0.4 + 1.9 * u[3],
            channel_distances={FORCE: 0.1 + 2.0 * u[4], "max_slip_vel_mps": 0.2 + u[5]},
            xcorr_peak={FORCE: 2.0 * u[6] - 1.0, "max_slip_vel_mps": 2.0 * u[7] - 1.0},
        )
    return out
