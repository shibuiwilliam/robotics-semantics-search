"""Tier 2 (hand-written queries + judge grades) under partial judgments (ADR-0009 D3, D5).

Scoring is on the CONDENSED list (Sakai): the displayed items without a judgment are deleted, the
order is kept, DCG@10 / RR are computed on what is left. The ideal is the feasible oracle over the
JUDGED items of the pool. Coverage columns and the pessimistic ``unjudged = 0`` variant make the
bias of partial judging visible; neither score ever reads the judge strata or the hand-written
``intended`` gates (the gates only define the hard negatives that were SAMPLED for judging).

Skipping depends on the pool's judged items only (no judged item with a positive gain / no judged
relevant item), never on a ranker, so every ranker is scored on the same query set.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import yaml

from robosearch.ltr._eval.bootstrap import (
    BootstrapResult,
    bootstrap_ci,
    cluster_key_tier2,
    cluster_sums,
    make_rng,
)
from robosearch.ltr._eval.config import EvalConfig, Tier2Inputs
from robosearch.ltr._eval.metrics import (
    Display,
    feasible_ideal_grades,
    ndcg_from_lists,
    pool_has_relevant,
    reciprocal_rank,
    rrf_positions,
)
from robosearch.ltr._labels.judge_cache import Tier2Qrels
from robosearch.schemas import query_hash_of

__all__ = [
    "Tier2Data",
    "Tier2Query",
    "Tier2Score",
    "judge_precheck",
    "load_tier2",
    "score_tier2_query",
    "stage_b_pairs",
]

QUERIES_FILE: Final[str] = "queries.yaml"
QRELS_FILE: Final[str] = "qrels.jsonl"
QUERY_MAP_FILE: Final[str] = "query_map.json"
MANIFEST_FILE: Final[str] = "manifest.json"


class Tier2DataError(ValueError):
    """The Tier 2 files are inconsistent (hash mismatch, unknown query, mixed partitions)."""


@dataclass(frozen=True, slots=True)
class Tier2Query:
    query_id: str
    lang: str
    profile: str
    text: str
    query_hash: str
    intended: Mapping[str, Any]

    @property
    def cluster(self) -> str:
        return cluster_key_tier2(self.query_id)


@dataclass(frozen=True, slots=True, eq=False)
class Tier2Data:
    queries: tuple[Tier2Query, ...]
    qrels: Tier2Qrels
    queries_sha256: str
    qrels_files: Mapping[str, str]
    partition_id: str

    def by_hash(self) -> dict[str, dict[str, int]]:
        return self.qrels.by_query()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_tier2(data_dir: Path, inputs: Tier2Inputs) -> Tier2Data:
    """Read the Tier 2 queries and qrels (read only), verifying every recorded sha256.

    Refuses: a ``queries.yaml`` whose sha256 differs from ``eval.yaml``'s, a qrels directory whose
    files differ from its manifest, a query whose ``query_hash`` in ``query_map.json`` is not
    ``query_hash_of(text)``, and a qrels set that mixes judge partitions.
    """
    qdir = data_dir / inputs.queries_dir
    rdir = data_dir / inputs.qrels_dir
    qsha = _sha(qdir / QUERIES_FILE)
    if qsha != inputs.queries_sha256:
        raise Tier2DataError("queries.yaml differs from the sha256 pinned in eval.yaml")
    manifest = cast(
        "dict[str, Any]", json.loads((rdir / MANIFEST_FILE).read_text(encoding="utf-8"))
    )
    files = cast("dict[str, str]", manifest["files"])
    actual: dict[str, str] = {}
    for name, expected in files.items():
        got = _sha(rdir / name)
        if got != expected:
            raise Tier2DataError(f"{name} does not match the sha256 of the qrels manifest")
        actual[name] = got
    if str(manifest.get("queries_sha256")) != qsha:
        raise Tier2DataError("the qrels were judged for another queries.yaml")
    qrels = Tier2Qrels.read(rdir / QRELS_FILE)
    partition = qrels.identity.partition_name()
    if str(manifest.get("partition_id")) != partition:
        raise Tier2DataError("the qrels file and its manifest name different judge partitions")
    qmap = cast("dict[str, str]", json.loads((rdir / QUERY_MAP_FILE).read_text(encoding="utf-8")))
    raw = cast("dict[str, Any]", yaml.safe_load((qdir / QUERIES_FILE).read_text(encoding="utf-8")))
    queries: list[Tier2Query] = []
    for item in cast("list[dict[str, Any]]", raw["queries"]):
        qid = str(item["id"])
        text = str(item["text"])
        qh = qmap.get(qid)
        if qh is None or qh != query_hash_of(text):
            raise Tier2DataError(f"query {qid!r}: query_map hash is not query_hash_of(text)")
        queries.append(
            Tier2Query(
                qid,
                str(item["lang"]),
                str(item["profile"]),
                text,
                qh,
                cast("Mapping[str, Any]", item.get("intended") or {}),
            )
        )
    queries.sort(key=lambda q: q.query_id)
    return Tier2Data(tuple(queries), qrels, qsha, actual, partition)


# ----------------------------------------------------------------------------------- scoring
@dataclass(frozen=True, slots=True)
class Tier2Score:
    """One query, one ranker; ``None`` = undefined for the POOL (identical for all rankers)."""

    ndcg: float | None
    mrr: float | None
    mrr_ge4: float | None
    ndcg_pessimistic: float | None
    mrr_pessimistic: float | None
    top10_coverage: float
    clipped: bool


def score_tier2_query(
    pool_ids: Sequence[str],
    displayed: Sequence[str],
    judged: Mapping[str, int],
    display: Display,
    cfg: EvalConfig,
) -> Tier2Score:
    """Condensed-list NDCG@10 / MRR of ``displayed`` against the judged items of the pool."""
    k = cfg.ndcg_k
    thr = cfg.relevance_threshold
    rrf_pos = rrf_positions(pool_ids)
    judged_pool = [i for i in pool_ids if i in judged]
    ideal = feasible_ideal_grades(judged_pool, judged, rrf_pos, display, k)
    condensed = [judged[i] for i in displayed if i in judged]
    full = [judged.get(i, 0) for i in displayed]
    nd = ndcg_from_lists(condensed, ideal, k, cfg.ndcg_clip_tolerance)
    pess = ndcg_from_lists(full, ideal, k, cfg.ndcg_clip_tolerance)
    pool_grades = [judged[i] for i in judged_pool]
    has_rel = pool_has_relevant(pool_grades, thr)
    has_ge4 = pool_has_relevant(pool_grades, cfg.mrr_diagnostic_threshold)
    top = list(displayed[:k])
    coverage = sum(1 for i in top if i in judged) / len(top) if top else 0.0
    return Tier2Score(
        ndcg=nd.value,
        mrr=reciprocal_rank(condensed, thr) if has_rel else None,
        mrr_ge4=reciprocal_rank(condensed, cfg.mrr_diagnostic_threshold) if has_ge4 else None,
        ndcg_pessimistic=pess.value,
        mrr_pessimistic=reciprocal_rank(full, thr) if has_rel else None,
        top10_coverage=coverage,
        clipped=nd.clipped or pess.clipped,
    )


# --------------------------------------------------------------------------------- stage B pairs
def stage_b_pairs(
    lists: Mapping[tuple[str, str], Mapping[str, Sequence[str]]],
    queries: Mapping[str, Tier2Query],
    judged: Mapping[str, Mapping[str, int]],
    top_n: int,
) -> list[dict[str, Any]]:
    """Pairs of the union of the top-``top_n`` of every ranker that have no judgment yet.

    ``lists[(profile, query_id)] = {ranker: displayed ids}``. Sorted by (query_id, segment_id);
    each entry names the rankers that display the segment in their top ``top_n``.
    """
    out: list[dict[str, Any]] = []
    for (_, qid), by_ranker in sorted(lists.items(), key=lambda kv: kv[0][1]):
        q = queries[qid]
        have = judged.get(q.query_hash, {})
        shown: dict[str, list[str]] = {}
        for ranker, ids in sorted(by_ranker.items()):
            for sid in ids[:top_n]:
                shown.setdefault(sid, []).append(ranker)
        for sid in sorted(shown):
            if sid not in have:
                out.append(
                    {
                        "query_id": qid,
                        "query_hash": q.query_hash,
                        "segment_id": sid,
                        "profile": q.profile,
                        "lang": q.lang,
                        "rankers": shown[sid],
                    }
                )
    return out


# ---------------------------------------------------------------------------- judge precheck
def judge_precheck(profile: str, data: Tier2Data, cfg: EvalConfig) -> dict[str, Any] | None:
    """Paired per-query difference ``mean grade(top) - mean grade(hard_negative)`` (stage-A strata).

    ``ci95`` is the cluster bootstrap (twin pairs, ``make_rng(.., 2, profile, "judge_precheck")``).
    Annotated ``judge_non_discriminative`` when the CI includes 0. ``None`` when no query of the
    profile has both strata.
    """
    by_stratum: dict[str, dict[str, list[int]]] = {}
    for (qh, sid), stratum in data.qrels.strata.items():
        if stratum not in ("top", "hard_negative"):
            continue
        grade = data.qrels.grades.get((qh, sid))
        if grade is not None:
            by_stratum.setdefault(qh, {"top": [], "hard_negative": []})[stratum].append(grade)
    diffs: dict[str, float] = {}
    clusters: dict[str, str] = {}
    for q in data.queries:
        if q.profile != profile:
            continue
        s = by_stratum.get(q.query_hash)
        if s is None or not s["top"] or not s["hard_negative"]:
            continue
        diffs[q.query_id] = math.fsum(s["top"]) / len(s["top"]) - math.fsum(
            s["hard_negative"]
        ) / len(s["hard_negative"])
        clusters[q.query_id] = q.cluster
    if not diffs:
        return None
    res: BootstrapResult = bootstrap_ci(
        cluster_sums(diffs, clusters),
        make_rng(cfg.bootstrap.seed_prefix, 2, profile, "judge_precheck"),
        cfg.bootstrap.B,
        cfg.bootstrap.ci,
    )
    return {
        "diff": res.mean,
        "ci95": [res.ci_lo, res.ci_hi],
        "n_queries": res.n_queries,
        "n_clusters": res.n_clusters,
        "annotation": "judge_non_discriminative" if res.ci_lo <= 0.0 <= res.ci_hi else None,
    }
