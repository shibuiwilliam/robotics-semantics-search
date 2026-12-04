"""The evaluation step of a gate run: every ranker's lists on identical pools of a gate set.

:class:`HarnessGateEvaluator` is the ADR-0009 harness in gate-set mode (ADR-0013 D-8): the real
search stack over the gate corpus, EVERY episode held out (only the query's seed episode is
removed), production recall / NMS / MMR / default filters for all rankers, the Tier 1 qrels with
``pool_scope: corpus`` and the registered Tier 2 queries. It scores explicit models, never
"latest". Records come back WITHOUT Tier 2 grades; the gate judges and attaches them. Loads the
embedders: run under the heavy lock.

The gate depends only on the :class:`GateEvaluator` protocol, so tests drive it with planted
records.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from robosearch.ltr._eval.config import EvalConfig, Spans, load_spans
from robosearch.ltr._eval.groundtruth import GroundTruthIndex
from robosearch.ltr._eval.quality import Dropped
from robosearch.ltr._eval.scoring import QueryRecord
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._promotion.errors import GateSetError
from robosearch.ltr._promotion.gate_sets import GateSetRecord, LakeGateSources, load_gate_tier2
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

__all__ = ["EvaluationRequest", "GateEvaluator", "GateRecords", "HarnessGateEvaluator"]


@dataclass(frozen=True, slots=True, eq=False)
class EvaluationRequest:
    """``models``: ranker name -> model (``candidate``, ``candidate_masked``, ``served``, ...).

    ``vectors_dir``: the run directory whose persisted query vectors must be reused (resume,
    replay); ``out_dir``: where this evaluation may write its own query vectors.

    ADR-0019 D-3: ``models`` may also hold the label-shuffled null models (``null_s_NNN``) and
    ``random_seeds`` maps the names of the random null rankers (``null_r_NNN``) to their seeds; the
    evaluator scores both families on the same pools as every other ranker. The gate removes
    their lists before judging.
    """

    profile: RankingProfile
    gate_set: GateSetRecord
    models: Mapping[str, TrainedModel]
    out_dir: Path
    vectors_dir: Path | None = None
    random_seeds: Mapping[str, int] = field(default_factory=lambda: {})


@dataclass(frozen=True, slots=True, eq=False)
class GateRecords:
    records: tuple[QueryRecord, ...]
    dropped: tuple[Dropped, ...]
    gt: GroundTruthIndex
    spans: Spans
    queries: Mapping[str, Tier2Query]  # the Tier 2 queries by query id
    info: Mapping[str, str]  # hashes of the evaluation's inputs


class GateEvaluator(Protocol):
    def evaluate(self, request: EvaluationRequest) -> GateRecords: ...


class HarnessGateEvaluator:
    """The real harness over the lake and index of ``settings`` (device ``cpu``)."""

    def __init__(self, settings: Settings, cfg: EvalConfig) -> None:
        self._settings = settings
        self._cfg = cfg

    def evaluate(self, request: EvaluationRequest) -> GateRecords:
        from robosearch.ltr._collect.config import load_collect_config
        from robosearch.ltr._eval.config import default_eval_config_path, resolve_collect_config
        from robosearch.ltr._eval.data import ground_truth_from_table, load_tier1_dir
        from robosearch.ltr._eval.runner import (
            ModelScorer,
            RandomScorer,
            ScorerLike,
            SharedFeatureCache,
            SharedModelScorer,
            run_evaluation,
        )
        from robosearch.ltr._eval.stack import open_eval_stack
        from robosearch.ltr._eval.vectors import VectorCache
        from robosearch.ltr._labels.tier1_config import load_tier1_config
        from robosearch.ltr._labels.tier1_table import load_corpus_table
        from robosearch.ltr._promotion.nullz import NULL_SHUFFLED_PREFIX
        from robosearch.ltr.evaluation import omp_guard
        from robosearch.settings import DeviceChoice
        from robosearch.storage.lake_paths import LakePaths

        omp_guard()
        record = request.gate_set
        settings = self._settings
        collect = load_collect_config(
            resolve_collect_config(self._cfg, default_eval_config_path())
        ).model_copy(update={"corpus": record.corpus_name, "index_name": record.index_name})
        tier1_cfg = load_tier1_config()
        t1dir = load_tier1_dir(
            settings.labels_dir / "tier1", record.corpus_name, record.tier1_version
        )
        if t1dir.manifest_sha256 != record.identity.tier1_manifest_sha256:
            raise GateSetError("the Tier 1 qrels changed since the set was registered")
        tier2 = load_gate_tier2(LakeGateSources(settings), record)
        lake = LakePaths.from_settings(settings)
        table = load_corpus_table(
            lake, record.corpus_name, phase_min_overlap_frac=tier1_cfg.phase_min_overlap_frac
        )
        if table.fingerprint != record.identity.corpus_fingerprint:
            raise GateSetError("the annotated gate corpus changed since it was registered")
        gt = ground_truth_from_table(lake, table)
        cache = (
            VectorCache.load(request.vectors_dir)
            if request.vectors_dir is not None
            else VectorCache()
        )
        stack = open_eval_stack(
            settings,
            collect,
            device=DeviceChoice.CPU,
            cache=cache,
            replay=True,
            episode_ids=table.episodes,
        )
        scorers: dict[str, dict[RankingProfile, ScorerLike]] = {}
        shared = SharedFeatureCache()  # one feature computation per query for the null models
        try:
            if stack.index_manifest_sha256 != record.identity.index_manifest_sha256:
                raise GateSetError("the index changed since the gate set was registered")
            omp_guard()
            for name, model in request.models.items():
                scorers[name] = {
                    request.profile: SharedModelScorer(model, shared)
                    if name.startswith(NULL_SHUFFLED_PREFIX)
                    else ModelScorer(model)
                }
            for name, seed in request.random_seeds.items():
                scorers[name] = {request.profile: RandomScorer(seed)}
            qrels = t1dir.qrels
            run = run_evaluation(
                stack,
                cfg=self._cfg,
                qrels=qrels,
                tier1_queries=[q for q in qrels.queries if q.profile is request.profile],
                tier2_queries=[q for q in tier2 if q.profile == request.profile.value],
                tier2_judged={},
                scorers=scorers,
                held_out="corpus",
            )
        finally:
            for by_profile in scorers.values():
                for scorer in by_profile.values():
                    close = getattr(scorer, "close", None)
                    if callable(close):
                        close()
            stack.close()
        request.out_dir.mkdir(parents=True, exist_ok=True)
        vectors_sha = cache.save(request.out_dir)
        info = {
            "index_manifest_sha256": record.identity.index_manifest_sha256,
            "tier1_manifest_sha256": t1dir.manifest_sha256,
            "tier2_queries_sha256": record.identity.tier2_queries_sha256,
            "corpus_fingerprint": table.fingerprint,
            "query_vectors_sha256": vectors_sha,
            "collect_config_sha256": hashlib.sha256(
                collect.model_dump_json().encode("utf-8")
            ).hexdigest(),
        }
        return GateRecords(
            records=tuple(run.records),
            dropped=tuple(run.dropped),
            gt=gt,
            spans=load_spans(tier1_cfg, self._cfg.tau),
            queries={q.query_id: q for q in tier2},
            info=info,
        )
