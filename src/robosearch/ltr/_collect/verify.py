"""``verify_frames``: the checks that make a collected training set trustworthy.

1. **Parity replay.** A random sample (``sample_rows`` rows drawn from ``sample_queries`` random
   queries, stratified by profile) of the LOGGED feature rows is recomputed with
   ``ltr.features.compute_features`` from the stored documents (``fetch``) and the PERSISTED query
   vectors (``replay_features``); the largest deviation of any feature must be ``<= tolerance``.
2. **Join integrity** (all rows): no row of the query's seed episode, no row of a candidate outside
   the query's split, every row's split / seed / profile agree with the Tier 1 query, and no episode
   or query lives in two splits (``assert_no_episode_leak``).
3. **Row integrity** (sampled queries, independent of the join code path): feature values, label
   (the qrels grade, 0 when absent) and candidate episode of every kept row equal what the log and
   the qrels say for the row's ``(query, rank_pre_postprocess)``.
4. **Completeness**: every selected query has at least one candidate row.
5. **Label coverage**: per profile, the share of queries with at least one positive among their
   candidates (reported; a profile without any positive is a failure).

``strict=True`` (default) raises :class:`VerificationError` listing every failed check.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from robosearch.ltr._labels.tier1_qrels import Qrels, episode_of_segment_id
from robosearch.ltr._training.dataset import SplitLeakError, TrainingSet, assert_no_episode_leak
from robosearch.ltr.feature_logger import (
    ReadStats,
    TrainingFrame,
    iter_training_frames,
    read_feature_logs,
    read_query_log,
    replay_features,
)
from robosearch.schemas import RankingProfile, SegmentDocument

__all__ = ["VerificationError", "VerifyReport", "verify_frames"]

_MAX_LISTED = 5


class VerificationError(RuntimeError):
    """One or more verification checks failed (``report.problems`` lists them)."""

    def __init__(self, report: VerifyReport) -> None:
        super().__init__("verification failed: " + "; ".join(report.problems))
        self.report = report


@dataclass(frozen=True, slots=True)
class VerifyReport:
    ok: bool
    problems: tuple[str, ...]
    replay_rows: int
    replay_queries: int
    max_deviation: float
    worst_feature: str
    deviations: dict[str, float] = field(default_factory=lambda: {})
    coverage: dict[str, dict[str, Any]] = field(default_factory=lambda: {})
    checked_rows: int = 0
    log_duplicates: int = 0
    log_orphans: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "problems": list(self.problems),
            "replay_rows": self.replay_rows,
            "replay_queries": self.replay_queries,
            "max_deviation": self.max_deviation,
            "worst_feature": self.worst_feature,
            "coverage": self.coverage,
            "checked_rows": self.checked_rows,
            "log_duplicates": self.log_duplicates,
            "log_orphans": self.log_orphans,
        }


def _listed(items: Sequence[str]) -> str:
    head = ", ".join(items[:_MAX_LISTED])
    return head + (f" (+{len(items) - _MAX_LISTED} more)" if len(items) > _MAX_LISTED else "")


def verify_frames(
    sets: Mapping[RankingProfile, TrainingSet],
    qrels: Qrels,
    *,
    log_root: Path,
    fetch: Callable[[Sequence[str]], Sequence[SegmentDocument]],
    selection: Collection[str],
    sample_rows: int,
    sample_queries: int,
    seed: int,
    tolerance: float,
    strict: bool = True,
) -> VerifyReport:
    """Run the checks of the module docstring and return (or raise, ``strict``) the report."""
    problems: list[str] = []
    present: dict[str, RankingProfile] = {}
    coverage: dict[str, dict[str, Any]] = {}
    checked_rows = 0

    # -- 2. join integrity, 4. completeness, 5. coverage (every row of every set)
    for profile, ts in sets.items():
        checked_rows += ts.n_rows
        _check_join(profile, ts, qrels, problems)
        try:
            assert_no_episode_leak(ts)
        except SplitLeakError as exc:
            problems.append(f"{profile.value}: {exc}")
        queries = ts.query_order().tolist()
        for q in queries:
            present[str(q)] = profile
        positive_queries = {
            str(q) for q, y in zip(ts.query_ids.tolist(), ts.y.tolist(), strict=True) if y >= 1
        }
        n_q = len(queries)
        has_dtw = float(ts.X[:, ts.feature_index("has_dtw")].mean()) if ts.n_rows else float("nan")
        coverage[profile.value] = {
            "queries": n_q,
            "queries_with_positive": len(positive_queries),
            "share_with_positive": (len(positive_queries) / n_q) if n_q else 0.0,
            "rows": ts.n_rows,
            "positive_rows": int((ts.y >= 1).sum()),
            "has_dtw_share": has_dtw,
        }
        if n_q and not positive_queries:
            problems.append(f"{profile.value}: no query has a positive candidate")
    missing = sorted(set(selection) - set(present))
    if missing:
        problems.append(
            f"{len(missing)} selected query(ies) have no candidate row: {_listed(missing)}"
        )
    stray = sorted(set(present) - set(selection))
    if stray:
        problems.append(f"{len(stray)} query(ies) in the sets are not selected: {_listed(stray)}")

    # -- 1. parity replay + 3. row integrity on a stratified random sample of queries
    rng = np.random.default_rng(seed)
    chosen = _choose_queries(present, sample_queries, rng)
    stats = ReadStats()
    replay_rows = 0
    deviations: dict[str, float] = {}
    if chosen:
        frames = {f.query_id: f for f in iter_training_frames(log_root, query_ids=chosen)}
        for q in chosen:
            if q not in frames:
                problems.append(f"query {q} has no logged rows")
        pairs = _sample_rows(frames, sample_rows, rng)
        replay_rows = len(pairs)
        wanted = {(q, c) for q, c in pairs}
        logs = [
            r
            for r in read_feature_logs(log_root, query_ids=chosen, skip_orphans=True, stats=stats)
            if (r.query_id, r.candidate_id) in wanted
        ]
        if len(logs) != replay_rows:
            orphan_note = (
                f" ({stats.orphans} orphan feature row(s) without a query record were skipped)"
                if stats.orphans
                else ""
            )
            problems.append(
                f"sampled {replay_rows} logged rows but only {len(logs)} were readable"
                + orphan_note
            )
        try:
            docs = {d.segment_id: d for d in fetch(sorted({c for _, c in wanted}))}
            missing_docs = sorted({c for _, c in wanted} - set(docs))
            if missing_docs:
                problems.append(
                    f"{len(missing_docs)} candidate document(s) not found: {_listed(missing_docs)}"
                )
            else:
                deviations = replay_features(
                    read_query_log(log_root, query_ids=chosen),
                    logs,
                    lambda sid: docs[sid],
                    log_root=log_root,
                )
        except Exception as exc:
            problems.append(f"replay failed: {type(exc).__name__}: {exc}")
        _check_rows(sets, present, frames, qrels, chosen, problems)
    max_dev = max(deviations.values()) if deviations else 0.0
    worst = max(deviations, key=lambda k: deviations[k]) if max_dev > 0.0 else ""
    if deviations and not (max_dev <= tolerance and math.isfinite(max_dev)):
        problems.append(
            f"replay deviation {max_dev:.3g} (feature {worst}) exceeds the tolerance {tolerance:g}"
        )
    if chosen and replay_rows == 0:
        problems.append("no logged row could be replayed")
    report = VerifyReport(
        ok=not problems,
        problems=tuple(problems),
        replay_rows=replay_rows,
        replay_queries=len(chosen),
        max_deviation=max_dev,
        worst_feature=worst,
        deviations=deviations,
        coverage=coverage,
        checked_rows=checked_rows,
        log_duplicates=stats.duplicates,
        log_orphans=stats.orphans,
    )
    if strict and not report.ok:
        raise VerificationError(report)
    return report


def _check_join(
    profile: RankingProfile, ts: TrainingSet, qrels: Qrels, problems: list[str]
) -> None:
    episodes = ts.episode_ids.tolist()
    seeds = ts.seed_episode_ids.tolist() if ts.seed_episode_ids is not None else None
    splits = ts.splits.tolist()
    if seeds is None:
        problems.append(f"{profile.value}: the set has no seed_episode_ids")
        return
    seed_rows = sum(1 for e, s in zip(episodes, seeds, strict=True) if e == s)
    if qrels.exclude_seed_episode and seed_rows:
        problems.append(f"{profile.value}: {seed_rows} row(s) are candidates of their seed episode")
    if qrels.pool_scope == "split":
        split_of: dict[str, str] = {e: qrels.split_of_episode(e) for e in set(episodes)}
        foreign = sum(1 for e, sp in zip(episodes, splits, strict=True) if split_of[e] != sp)
        if foreign:
            problems.append(f"{profile.value}: {foreign} row(s) are candidates of another split")
    bad_query = 0
    cache: dict[str, tuple[str, str, str]] = {}
    for q, sp, sd in zip(ts.query_ids.tolist(), splits, seeds, strict=True):
        meta = cache.get(q)
        if meta is None:
            try:
                lq = qrels.query(q)
            except KeyError:
                bad_query += 1
                continue
            meta = (lq.split, lq.seed_episode_id, lq.profile.value)
            cache[q] = meta
        if meta[0] != sp or meta[1] != sd or meta[2] != profile.value:
            bad_query += 1
    if bad_query:
        problems.append(
            f"{profile.value}: {bad_query} row(s) disagree with their Tier 1 query "
            "(split/seed/profile)"
        )


def _choose_queries(
    present: Mapping[str, RankingProfile], n_total: int, rng: np.random.Generator
) -> list[str]:
    by_profile: dict[RankingProfile, list[str]] = {}
    for q in sorted(present):
        by_profile.setdefault(present[q], []).append(q)
    if not by_profile:
        return []
    per = max(1, math.ceil(n_total / len(by_profile)))
    chosen: list[str] = []
    for profile in sorted(by_profile, key=lambda p: p.value):
        pool = by_profile[profile]
        take = min(per, len(pool))
        picks = rng.choice(len(pool), size=take, replace=False)
        chosen.extend(pool[int(i)] for i in sorted(picks.tolist()))
    return chosen


def _sample_rows(
    frames: Mapping[str, TrainingFrame], n: int, rng: np.random.Generator
) -> list[tuple[str, str]]:
    universe = [(q, c) for q in sorted(frames) for c in frames[q].candidate_ids]
    if len(universe) <= n:
        return universe
    picks = rng.choice(len(universe), size=n, replace=False)
    return [universe[int(i)] for i in sorted(picks.tolist())]


def _check_rows(
    sets: Mapping[RankingProfile, TrainingSet],
    present: Mapping[str, RankingProfile],
    frames: Mapping[str, TrainingFrame],
    qrels: Qrels,
    chosen: Sequence[str],
    problems: list[str],
) -> None:
    """Features, labels and episodes of the kept rows of ``chosen`` equal log + qrels."""
    bad = 0
    first: str | None = None
    for q in chosen:
        frame = frames.get(q)
        profile = present.get(q)
        if frame is None or profile is None:
            continue
        ts = sets[profile]
        rows = np.flatnonzero(ts.query_ids == q)
        if ts.rank_pre is None:
            problems.append(f"{profile.value}: the set has no rank_pre")
            return
        index = {int(r): i for i, r in enumerate(frame.rank_pre_postprocess.tolist())}
        positives = qrels.positives_of(q)
        for row in rows.tolist():
            i = index.get(int(ts.rank_pre[row]))
            if i is None:
                bad += 1
                first = first or q
                continue
            cid = frame.candidate_ids[i]
            same_x = bool(np.array_equal(ts.X[row], frame.features[i]))
            if (
                not same_x
                or int(ts.y[row]) != positives.get(cid, 0)
                or str(ts.episode_ids[row]) != episode_of_segment_id(cid)
            ):
                bad += 1
                first = first or q
    if bad:
        problems.append(
            f"{bad} sampled row(s) differ from the log/qrels (feature, label or episode), "
            f"first in query {first}"
        )
