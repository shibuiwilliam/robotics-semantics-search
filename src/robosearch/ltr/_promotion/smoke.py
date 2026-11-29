"""Runtime smoke test before a counted look: does the gate's native stack survive in one process?

A counted look loads LightGBM, then the search stack on the CPU (index, DuckDB, tantivy, the torch
embedders, the Numba DTW), scores with LightGBM and then loads the local judge. A native-library
crash (OpenMP, MPS / MLX) there would leave the look incomplete. :func:`run_smoke_runtime` does
the same in the same order, on a few queries of data that is NOT of a gate set:

* a BURNED corpus and its index (``promotion.yaml`` ``gate_set.burned_corpora``: it can never be a
  gate set), the v1 Tier 2 queries (pinned sha256) and val-split Tier 1 queries of that corpus;
* the newest published model of each profile under ``models/``;
* the configured local judge for a couple of pairs, with a TEMPORARY judgment cache.

It reads no ledger, gate set, pointer, gate Tier 2 file or judge cache, and writes nothing under
``reports/`` or ``labels/`` (opening the index takes its writer lock: stop the server first). No
metric is computed. Loads model weights: run it under the heavy lock. A crash kills the process;
the last step printed names where.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from robosearch.ltr._eval.runner import Captured, ModelScorer
from robosearch.ltr._promotion.artifacts import VERSION_PATTERN, load_model_version
from robosearch.ltr._promotion.config import PromotionConfig, load_promotion_config
from robosearch.ltr._promotion.errors import PromotionRefusedError
from robosearch.ltr._promotion.gate_data_config import GateDataConfig
from robosearch.ltr._promotion.gate_sets import LakeGateSources, parse_tier2_queries
from robosearch.ltr._promotion.judging import StageBPair, judge_with_local_provider
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

__all__ = ["EpisodeLoader", "SmokeResult", "corpus_episode_ids", "run_smoke_runtime"]

_log = logging.getLogger("robosearch.ltr.promotion")
EpisodeLoader = Callable[[Settings, str], Sequence[str]]
"""``(settings, corpus)``: the episode ids the DTW cache is prewarmed with."""


@dataclass(frozen=True, slots=True)
class SmokeResult:
    """What ran. ``ok`` iff nothing failed (a native crash never returns)."""

    steps: tuple[str, ...]
    problems: tuple[str, ...]
    counts: Mapping[str, int]

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "steps": list(self.steps),
            "counts": dict(self.counts),
            "problems": list(self.problems),
        }

    def lines(self) -> tuple[str, ...]:
        out = [f"smoke-runtime: {'PASS' if self.ok else 'FAIL'}"]
        out.append("  " + ", ".join(f"{name} {n}" for name, n in self.counts.items()))
        out += [f"  problem: {p}" for p in self.problems]
        return tuple(out)


def corpus_episode_ids(settings: Settings, corpus: str) -> Sequence[str]:
    """The annotated episodes of ``corpus`` (what the gate evaluation loads and prewarms)."""
    from robosearch.ltr._labels.tier1_config import load_tier1_config
    from robosearch.ltr._labels.tier1_table import load_corpus_table
    from robosearch.storage.lake_paths import LakePaths

    cfg = load_tier1_config()
    return load_corpus_table(
        LakePaths.from_settings(settings),
        corpus,
        phase_min_overlap_frac=cfg.phase_min_overlap_frac,
    ).episodes


def _print_step(text: str) -> None:
    print(f"[smoke-runtime] {text}", file=sys.stderr, flush=True)


def _check_inputs(settings: Settings, config: GateDataConfig, rules: PromotionConfig) -> bytes:
    """Refuse anything that could belong to a gate set; returns the Tier 2 query file."""
    smoke = config.smoke
    gate = rules.gate_set
    problems: list[str] = []
    if smoke.corpus not in gate.burned_corpora:
        problems.append(
            f"the smoke corpus {smoke.corpus!r} is not a burned corpus "
            f"({', '.join(gate.burned_corpora)}): it could be a gate set"
        )
    if os.environ.get("OMP_NUM_THREADS") != "1":
        problems.append("set OMP_NUM_THREADS=1 (torch and LightGBM share the process)")
    if problems:
        raise PromotionRefusedError(problems)
    held = LakeGateSources(settings).index_corpus_name(smoke.index_name)
    if held != smoke.corpus:
        raise PromotionRefusedError(
            f"index {smoke.index_name!r} holds corpus {held!r}, not {smoke.corpus!r}"
        )
    try:
        blob = (Path(settings.data_dir) / gate.tier2_v1_queries).read_bytes()
    except OSError as exc:
        raise PromotionRefusedError(
            f"the v1 Tier 2 query file cannot be read ({exc.strerror})"
        ) from None
    if hashlib.sha256(blob).hexdigest() != gate.tier2_v1_queries_sha256:
        raise PromotionRefusedError("the v1 Tier 2 query file differs from its pinned sha256")
    return blob


def _published_models(settings: Settings) -> dict[RankingProfile, TrainedModel]:
    """The newest loadable published model of each profile (no pointer is read)."""
    out: dict[RankingProfile, TrainedModel] = {}
    for profile in RankingProfile:
        root = Path(settings.models_dir) / profile.value
        if not root.is_dir():
            continue
        names = sorted(
            (p.name for p in root.iterdir() if VERSION_PATTERN.match(p.name)), reverse=True
        )
        for name in names:
            try:
                out[profile] = load_model_version(root / name).model
                break
            except (OSError, ValueError):
                continue
    return out


def run_smoke_runtime(
    settings: Settings,
    config: GateDataConfig,
    *,
    promotion: PromotionConfig | None = None,
    load_episodes: EpisodeLoader = corpus_episode_ids,
    progress: Callable[[str], None] = _print_step,
) -> SmokeResult:
    """Run the smoke test (module docstring). Writes nothing of the gate.

    :class:`PromotionRefusedError` for inputs that are not allowed (before anything is loaded).
    """
    rules = promotion or load_promotion_config()
    smoke = config.smoke
    tier2_blob = _check_inputs(settings, config, rules)
    steps: list[str] = []
    problems: list[str] = []
    counts = {"models": 0, "queries": 0, "candidates scored": 0, "judged pairs": 0}

    def step(text: str) -> None:
        steps.append(text)
        progress(text)

    step("load the published LightGBM models")
    models = _published_models(settings)
    counts["models"] = len(models)
    if not models:
        return SmokeResult(
            tuple(steps), ("no published model under models/ to score with",), counts
        )
    scorers = {profile: ModelScorer(model) for profile, model in models.items()}
    captured: list[tuple[RankingProfile, Captured]] = []
    pairs: dict[tuple[str, str], StageBPair] = {}

    def score(profile: RankingProfile, found: Captured) -> None:
        scores = scorers[profile].scores(found.ctx, found.candidates)
        counts["candidates scored"] += len(scores)

    try:
        from robosearch.ltr._collect.calls import plan_text_query, run_call
        from robosearch.ltr._collect.config import load_collect_config
        from robosearch.ltr._eval.config import (
            default_eval_config_path,
            load_eval_config,
            resolve_collect_config,
        )
        from robosearch.ltr._eval.data import load_tier1_dir
        from robosearch.ltr._eval.runner import plan_tier1
        from robosearch.ltr._eval.stack import open_eval_stack
        from robosearch.ltr._eval.vectors import VectorCache
        from robosearch.ltr.evaluation import omp_guard
        from robosearch.settings import DeviceChoice

        omp_guard()
        eval_cfg = load_eval_config()
        collect = load_collect_config(
            resolve_collect_config(eval_cfg, default_eval_config_path())
        ).model_copy(update={"corpus": smoke.corpus, "index_name": smoke.index_name})
        tier1: list[Any] = []
        if smoke.tier1_queries_per_profile:
            step("read the Tier 1 queries of the smoke corpus")
            qrels = load_tier1_dir(settings.labels_dir / "tier1", smoke.corpus, None).qrels
            for profile in models:
                mine = sorted(
                    (q for q in qrels.queries if q.profile is profile and q.split == "val"),
                    key=lambda q: q.query_id,
                )
                tier1 += mine[: smoke.tier1_queries_per_profile]
        parsed = parse_tier2_queries(tier2_blob)
        tier2 = [
            q
            for profile in models
            for q in [x for x in parsed if x.profile == profile.value][
                : smoke.tier2_queries_per_profile
            ]
        ]
        step("load the episodes of the smoke corpus")
        episodes = load_episodes(settings, smoke.corpus)
        step("open the search stack (index, embedders on cpu, DTW)")
        stack = open_eval_stack(
            settings,
            collect,
            device=DeviceChoice.CPU,
            cache=VectorCache(),
            replay=True,
            episode_ids=episodes,
        )
        try:
            omp_guard()
            step("search the Tier 1 and Tier 2 queries and score the pools with LightGBM")
            for lq in tier1:
                call, dropped = plan_tier1(stack, lq)
                if call is None:
                    assert dropped is not None
                    problems.append(f"Tier 1 query {lq.query_id}: {dropped.reason}")
                    continue
                run_call(stack.orchestrator, call)
                counts["queries"] += 1
                found = stack.capture.take(call.query_id)
                if found is not None and found.candidates:
                    score(lq.profile, found)
                    captured.append((lq.profile, found))
            for tq in tier2:
                profile = RankingProfile(tq.profile)
                plan = plan_text_query(stack.router, tq.text, profile)
                stack.orchestrator.search(
                    tq.text,
                    plan=plan,
                    profile=profile,
                    query_id=tq.query_id,
                    top_k=eval_cfg.top_k_eval,
                )
                counts["queries"] += 1
                found = stack.capture.take(tq.query_id)
                if found is None or not found.candidates:
                    continue
                score(profile, found)
                captured.append((profile, found))
                for candidate in found.candidates[: max(0, smoke.judge_pairs - len(pairs))]:
                    pair = StageBPair(
                        tq.query_id,
                        tq.query_hash,
                        candidate.segment_id,
                        tq.profile,
                        tq.lang,
                        tq.text,
                    )
                    pairs.setdefault(pair.key, pair)
        finally:
            step("close the search stack")
            stack.close()
        if not counts["candidates scored"]:
            problems.append("no candidate was scored")
        if not pairs:
            problems.append("no Tier 2 pair was found for the judge")
        else:
            step(f"load the local judge and judge {len(pairs)} pair(s) (temporary cache)")
            with tempfile.TemporaryDirectory(prefix="robosearch-smoke-judge-") as tmp:
                grades = judge_with_local_provider(
                    settings,
                    list(pairs.values()),
                    index_name=smoke.index_name,
                    partition_id=rules.gate_set.judge_partition_id,
                    cache_root=Path(tmp),
                    announce=progress,
                )
            counts["judged pairs"] = len(grades)
            if len(grades) < len(pairs):
                problems.append(f"the judge gave no grade for {len(pairs) - len(grades)} pair(s)")
        step("score with LightGBM again after the judge")
        for profile, found in captured:
            score(profile, found)
    except Exception as exc:  # reported with the step it happened in; no path in the message
        _log.warning("the runtime smoke test failed", exc_info=True)
        where = steps[-1] if steps else "the start"
        problems.append(f"failed with {type(exc).__name__} during: {where}")
    finally:
        for scorer in scorers.values():
            scorer.close()
    return SmokeResult(tuple(steps), tuple(problems), counts)
