"""Public facade of the labelers: Tier 1 (physics Silver, task P3-04) and Tier 3 (feedback,
task P4-04) (CLAUDE.md 4.6 "Labels").

L5 (``ltr``). One import point for the trainer, the ranking-eval harness and the CLI. Tier 1:

* :func:`load_corpus_table` / :func:`table_from_rows`: ground-truth view of a corpus;
* :func:`generate_queries`: seeded queries (``LabeledQuery``) per ranking profile;
* :func:`label` / :func:`label_vector`: the total label function (rules documented in
  ``ltr/_labels/tier1_rules.py``), :func:`build_tier1_qrels` / :func:`label_candidates`: qrels;
* :func:`episode_split`: stable episode-level split (queries inherit their seed episode's split;
  candidate pools of held-out evaluation come from held-out episodes only);
* :func:`leakage_report` / :func:`render_markdown`: where rules and features overlap;
* :func:`run_tier1` / :func:`write_tier1_run`: the whole pipeline in memory, then to
  ``<root>/<corpus>/<version>/`` (``qrels.parquet``, ``queries.jsonl``, ``manifest.json``,
  ``leakage_report.json``, ``leakage_report.md``).

Tier 3 (ADR-0008; settings in ``configs/ltr/tier3.yaml``, rules in ``ltr/_labels/tier3_*.py``):

* :func:`load_tier3_config`, :func:`feedback_grades` (play / bookmark / export grade map);
* :func:`build_tier3_set`: typed log records (:class:`Tier3Inputs`) -> :class:`Tier3Build`
  (IPW-weighted training set of one profile, exclusion counts, weight summary);
* :func:`mix_tier1_tier3` / :func:`select_alpha`: the Tier 1 mixing and the choice of ``alpha``
  (``select_alpha`` trains, so it imports LightGBM on first use);
* :class:`ClickModel` / :func:`simulate_actions`: the simulated user of ADR-0008 D-9.

Tier 2 (judge) labels live in ``ltr/_labels/judge*.py`` and are independent of this module. A
profile only beats the RRF baseline if it also wins on the Tier 2 held-out set.
"""

from __future__ import annotations

from dataclasses import dataclass

from robosearch.ltr._labels.leakage import (
    FINDINGS,
    EmpiricalResult,
    Exposure,
    Finding,
    Handling,
    LeakageReport,
    PairSample,
    ablation_feature_mask,
    empirical_check,
    leakage_report,
    pooled_pairs,
    render_markdown,
)
from robosearch.ltr._labels.queries import (
    EventPhrase,
    LabeledQuery,
    QueryIntent,
    WaveformSpec,
    generate_queries,
    materialize_waveform,
    read_waveform_source,
)
from robosearch.ltr._labels.tier1_config import (
    GENERATOR_VERSION,
    LabelConfigError,
    Tier1Config,
    config_sha256,
    load_tier1_config,
)
from robosearch.ltr._labels.tier1_qrels import (
    LabelPoolError,
    ProfileStats,
    Qrels,
    build_tier1_qrels,
    candidate_pool,
    episode_of_segment_id,
    label_candidates,
    read_tier1_qrels,
    write_tier1_qrels,
)
from robosearch.ltr._labels.tier1_rules import RULE_SIGNALS, label, label_vector
from robosearch.ltr._labels.tier1_splits import Split, episode_fold, episode_split, split_name
from robosearch.ltr._labels.tier1_table import (
    LabelDataError,
    SegmentFacts,
    SegmentRow,
    SegmentTable,
    load_corpus_table,
    table_from_annotations,
    table_from_rows,
)
from robosearch.ltr._labels.tier3_clicks import (
    ClickModel,
    SimulatedActions,
    action_grades,
    simulate_actions,
)
from robosearch.ltr._labels.tier3_config import (
    Scheme,
    Tier3Config,
    Tier3ConfigError,
    load_tier3_config,
)
from robosearch.ltr._labels.tier3_config import config_sha256 as tier3_config_sha256
from robosearch.ltr._labels.tier3_dataset import (
    EtaSource,
    Propensity,
    Tier3Build,
    Tier3Exclusions,
    Tier3Inputs,
    Tier3Status,
    build_tier3_set,
    feedback_grades,
)
from robosearch.ltr._labels.tier3_mixing import (
    AlphaSelection,
    InsufficientFeedbackError,
    MixedTrainingSet,
    mix_tier1_tier3,
    select_alpha,
)
from robosearch.ltr._labels.tier3_weights import WeightSummary, ips_weights
from robosearch.schemas.ltr import RankingProfile
from robosearch.storage.uri import join, write_bytes

__all__ = [
    "FINDINGS",
    "GENERATOR_VERSION",
    "RULE_SIGNALS",
    "AlphaSelection",
    "ClickModel",
    "EmpiricalResult",
    "EtaSource",
    "EventPhrase",
    "Exposure",
    "Finding",
    "Handling",
    "InsufficientFeedbackError",
    "LabelConfigError",
    "LabelDataError",
    "LabelPoolError",
    "LabeledQuery",
    "LeakageReport",
    "MixedTrainingSet",
    "PairSample",
    "ProfileStats",
    "Propensity",
    "Qrels",
    "QueryIntent",
    "RankingProfile",
    "Scheme",
    "SegmentFacts",
    "SegmentRow",
    "SegmentTable",
    "SimulatedActions",
    "Split",
    "Tier1Config",
    "Tier1Run",
    "Tier3Build",
    "Tier3Config",
    "Tier3ConfigError",
    "Tier3Exclusions",
    "Tier3Inputs",
    "Tier3Status",
    "WaveformSpec",
    "WeightSummary",
    "ablation_feature_mask",
    "action_grades",
    "build_tier1_qrels",
    "build_tier3_set",
    "candidate_pool",
    "config_sha256",
    "empirical_check",
    "episode_fold",
    "episode_of_segment_id",
    "episode_split",
    "feedback_grades",
    "generate_queries",
    "ips_weights",
    "label",
    "label_candidates",
    "label_vector",
    "leakage_report",
    "load_corpus_table",
    "load_tier1_config",
    "load_tier3_config",
    "materialize_waveform",
    "mix_tier1_tier3",
    "pooled_pairs",
    "read_tier1_qrels",
    "read_waveform_source",
    "render_markdown",
    "run_tier1",
    "select_alpha",
    "simulate_actions",
    "split_name",
    "table_from_annotations",
    "table_from_rows",
    "tier3_config_sha256",
    "write_tier1_qrels",
    "write_tier1_run",
]


@dataclass(frozen=True, eq=False)
class Tier1Run:
    """The in-memory result of :func:`run_tier1`."""

    queries: tuple[LabeledQuery, ...]
    qrels: Qrels
    report: LeakageReport | None


def run_tier1(
    table: SegmentTable,
    *,
    seed: int,
    cfg: Tier1Config | None = None,
    per_profile: dict[RankingProfile, int] | None = None,
    with_leakage: bool = True,
) -> Tier1Run:
    """Queries, qrels and (optionally) the leakage report of one corpus table, deterministically.

    The leakage report's empirical part uses the document-field feature columns of the pooled
    pairs (see ``leakage.pooled_pairs``); the harness re-runs ``empirical_check`` with the full
    feature matrix.
    """
    cfg = cfg or load_tier1_config()
    queries = generate_queries(table, cfg, seed=seed, per_profile=per_profile)
    qrels = build_tier1_qrels(table, queries, cfg, seed=seed)
    report: LeakageReport | None = None
    if with_leakage:
        report = leakage_report(
            cfg,
            pairs=pooled_pairs(table, queries, cfg, seed=seed),
            corpus=table.corpus,
            corpus_fingerprint=table.fingerprint,
            seed=seed,
        )
    return Tier1Run(queries=queries, qrels=qrels, report=report)


def write_tier1_run(run: Tier1Run, root: str, *, version: str | None = None) -> str:
    """Write the qrels directory and, when present, the leakage report beside it."""
    location = write_tier1_qrels(run.qrels, root, version=version)
    if run.report is not None:
        write_bytes(join(_as_uri(location), "leakage_report.json"), run.report.to_json().encode())
        write_bytes(
            join(_as_uri(location), "leakage_report.md"), render_markdown(run.report).encode()
        )
    return location


def _as_uri(location: str) -> str:
    if "://" in location:
        return location
    from pathlib import Path

    from robosearch.schemas.uri import uri_from_local_path

    return uri_from_local_path(Path(location).absolute())
