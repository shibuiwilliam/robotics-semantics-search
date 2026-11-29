"""Label-leakage report (CLAUDE.md 4.6, risk R-6): where the Tier 1 rules and the features overlap.

L5 (``ltr``). The Tier 1 labels are Silver labels synthesised from ground truth. A ranker that
sees a feature computed from the same quantity the rule reads can merely relearn the rule, which
inflates Tier 1 metrics. This module makes every such overlap explicit and machine-readable.

Static part. ``FINDINGS`` lists, for every ground-truth signal a profile's rule reads
(``tier1_rules.RULE_SIGNALS``, verified against the code by a recording-proxy test), every
``FEATURE_SPEC`` feature that carries the same information, with

* ``exposure``: ``direct`` (the feature is, or is a deterministic function of, the signal for this
  profile's queries), ``indirect`` (the feature is derived from text / vectors / statistics that
  describe the same facts), ``proxy`` (an item-static segment statistic such as ``sensor_snr_db``
  or ``segment_entropy`` that is not the signal but correlates with outcome, failure mode or phase,
  which the Tier 1 rules read; it can carry label information even when the direct features are
  constant after the profile's default filters), ``none`` (named for completeness: the feature is
  identically default for this profile's queries, or the signal has no feature);
* ``handling``: ``accepted_by_design`` (the relevance definition of the profile IS this quantity,
  so a ranker using it is doing its job; Tier 1 metrics of that profile are then partly
  definitional), ``different_source`` (the label reads another source than the feature: ground
  truth instead of a search-time measurement), ``masked_in_ablation`` (the feature is dropped in the
  Tier-1 ablation run; ``ablation_feature_mask`` returns the set per profile: the ``direct`` and
  ``proxy`` findings carrying this handling, never empty for the four profiles).

Empirical part. :func:`empirical_check` computes the Spearman correlation between every provided
feature and the label over pooled (query, candidate) pairs and lists the features with
``|rho| > near_rule_abs_rho`` as near-rule warnings. It takes the feature matrix as an ARGUMENT:
this module never imports ``ltr/features.py`` (single source of truth for features, and the label
code must not depend on it). :func:`pooled_pairs` supplies the one family of features that are
verbatim copies of document fields (``schemas.ltr.ITEM_STATIC_FEATURE_SOURCES``); the harness
passes the full matrix logged by ``ltr/features.py`` for everything else, and features that are
not provided are reported as ``not_evaluated`` instead of being silently dropped.

The report always carries the Tier 2 requirement: a profile only beats the unweighted RRF baseline
if it also wins on the Tier 2 (judge) held-out set.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_config import Tier1Config, config_sha256
from robosearch.ltr._labels.tier1_qrels import candidate_pool
from robosearch.ltr._labels.tier1_rules import RULE_SIGNALS, label_vector
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.schemas.ltr import (
    ITEM_STATIC_FEATURE_SOURCES,
    RankingProfile,
    feature_names,
    feature_spec_hash,
)

__all__ = [
    "FINDINGS",
    "REPORT_SCHEMA",
    "TIER2_REQUIREMENT",
    "EmpiricalResult",
    "EmpiricalRow",
    "Exposure",
    "Finding",
    "Handling",
    "LeakageReport",
    "PairSample",
    "ablation_feature_mask",
    "empirical_check",
    "leakage_report",
    "pooled_pairs",
    "render_markdown",
]

REPORT_SCHEMA: Final[str] = "robosearch-leakage-report-v1"
TIER2_REQUIREMENT: Final[str] = (
    "A profile only beats the unweighted RRF baseline if it also wins on the Tier 2 (judge) "
    "held-out set: Tier 1 NDCG@10 / MRR are reported separately and are never sufficient alone."
)

F64 = NDArray[np.float64]
I8 = NDArray[np.int8]
Str = NDArray[np.str_]


class Exposure(StrEnum):
    direct = "direct"
    indirect = "indirect"
    proxy = "proxy"
    none = "none"


class Handling(StrEnum):
    accepted_by_design = "accepted_by_design"
    different_source = "different_source"
    masked_in_ablation = "masked_in_ablation"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Finding(_Frozen):
    """One (profile, rule signal, feature) overlap."""

    profile: str
    signal: str
    feature: str | None
    exposure: Exposure
    handling: tuple[Handling, ...] = ()
    rationale: str


_SD = RankingProfile.scene_discovery.value
_SA = RankingProfile.sensor_anomaly_debug.value
_TM = RankingProfile.training_data_mining.value
_SC = RankingProfile.sim_config_match.value
_D, _I, _P, _N = Exposure.direct, Exposure.indirect, Exposure.proxy, Exposure.none
_ACC, _SRC, _MASK = (
    Handling.accepted_by_design,
    Handling.different_source,
    Handling.masked_in_ablation,
)


def _f(
    profile: str,
    signal: str,
    feature: str | None,
    exposure: Exposure,
    handling: tuple[Handling, ...],
    rationale: str,
) -> Finding:
    return Finding(
        profile=profile,
        signal=signal,
        feature=feature,
        exposure=exposure,
        handling=handling,
        rationale=rationale,
    )


_CAPTION_TEXT = (
    "captions are templated from the same ground-truth facts; the query wording is a paraphrase "
    "from separate pools, and matching described facts is the intended behaviour of scene search"
)
_NO_PARAM_TARGETS = (
    "this profile's queries carry no parameter targets, so the feature is identically 0.0"
)
_PROXY = (
    "item-static segment statistic (copied from the document): not the rule signal, but it "
    "correlates with outcome, failure mode and phase, which the rule reads, so a ranker can "
    "relearn the rule from it; masked in the ablation run"
)
_IDENTITY = "seed-episode exclusion uses episode identity only; no feature carries episode identity"

FINDINGS: Final[tuple[Finding, ...]] = (
    # ------------------------------------------------------------------ scene_discovery
    _f(_SD, "failure_mode", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SD, "failure_mode", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(
        _SD,
        "failure_mode",
        "task_success_flag",
        _P,
        (_ACC, _MASK),
        "success is the binary projection of failure_mode == none; the rule has 5 outcome "
        "classes; masked in ablation",
    ),
    _f(
        _SD,
        "failure_mode",
        "physics_stability_score",
        _P,
        (_ACC, _MASK),
        "stability drops in collision and drop episodes, separating outcome classes; masked in "
        "ablation",
    ),
    _f(_SD, "failure_mode", "sensor_snr_db", _P, (_MASK,), _PROXY),
    _f(_SD, "failure_mode", "segment_entropy", _P, (_MASK,), _PROXY),
    _f(_SD, "failure_mode", "anomaly_score", _P, (_MASK,), _PROXY),
    _f(_SD, "failure_mode", "torque_sat_ratio", _P, (_MASK,), _PROXY),
    _f(_SD, "phase", "sensor_snr_db", _P, (_MASK,), _PROXY),
    _f(_SD, "phase", "segment_entropy", _P, (_MASK,), _PROXY),
    _f(_SD, "robot_model", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SD, "robot_model", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(
        _SD,
        "robot_model",
        "cos_motion_robot",
        _I,
        (_ACC,),
        "embodiment-specific motion embedding separates robots physically",
    ),
    _f(_SD, "robot_model", "robot_model_exact", _N, (), _NO_PARAM_TARGETS),
    _f(_SD, "task_type", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SD, "task_type", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SD, "task_type", "task_type_exact", _N, (), _NO_PARAM_TARGETS),
    _f(
        _SD,
        "object_shape",
        "bm25_entities",
        _I,
        (_ACC,),
        "mjcf_entities hold object_<shape>, the field the rule reads the shape from",
    ),
    _f(_SD, "object_shape", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SD, "object_shape", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(
        _SD,
        "object_shape",
        "cos_text_video_wrist",
        _I,
        (_ACC,),
        "rendered segments show the object; visual match of the described shape is intended",
    ),
    _f(
        _SD,
        "object_shape",
        "cos_text_video_third",
        _I,
        (_ACC,),
        "the third-person view of a rendered segment also shows the object (it varies since B-30); "
        "visual match of the described shape is intended",
    ),
    _f(_SD, "phase", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SD, "phase", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(
        _SD,
        "event_tokens",
        "bm25_caption",
        _I,
        (_ACC, _SRC),
        "captions narrate the GT events; " + _CAPTION_TEXT,
    ),
    _f(
        _SD,
        "event_tokens",
        "event_order_match",
        _I,
        (_ACC, _SRC),
        "scene queries carry narration, not an event_query; the feature is non-default only if "
        "the router parses the narration into one",
    ),
    _f(_SD, "event_tokens", "event_jaccard", _I, (_ACC, _SRC), "see event_order_match"),
    _f(_SD, "episode_id", None, _N, (), _IDENTITY),
    # ------------------------------------------------------------ sensor_anomaly_debug
    _f(
        _SA,
        "event_tokens",
        "event_levenshtein_norm",
        _D,
        (_MASK, _SRC),
        "the label is the Levenshtein similarity of the GT signature and the segment tokens; the "
        "feature is the same distance for the exposed phrase (a subsequence of the signature, "
        "absent for waveform-only queries); masked in the Tier-1 ablation run",
    ),
    _f(
        _SA,
        "event_tokens",
        "event_jaccard",
        _D,
        (_MASK, _SRC),
        "token-set overlap of the exposed phrase with the segment tokens; masked in ablation",
    ),
    _f(
        _SA,
        "event_tokens",
        "event_order_match",
        _D,
        (_MASK, _SRC),
        "ordered occurrence of the exposed phrase in the segment tokens; masked in ablation",
    ),
    _f(
        _SA,
        "event_tokens",
        "subseq_dtw_canonical",
        _I,
        (_ACC, _SRC),
        "the query waveform is cut from the seed segment, whose waveform physically produced the "
        "GT events; finding such matches is what DTW is for, and the label reads events, not the "
        "waveform",
    ),
    _f(_SA, "event_tokens", "subseq_dtw_force", _I, (_ACC, _SRC), "see subseq_dtw_canonical"),
    _f(
        _SA,
        "event_tokens",
        "torque_sat_ratio",
        _I,
        (_ACC,),
        "TORQUE_SATURATION tokens coincide with a positive saturation ratio",
    ),
    _f(
        _SA,
        "event_tokens",
        "anomaly_score",
        _I,
        (_ACC,),
        "anomaly score is a segment statistic that rises with force spikes and slips",
    ),
    _f(
        _SA,
        "failure_mode",
        "task_success_flag",
        _D,
        (_MASK, _ACC),
        "the failure_mode gate is mostly a success / failure split; masked in ablation",
    ),
    _f(
        _SA,
        "failure_mode",
        "physics_stability_score",
        _I,
        (_ACC,),
        "stability is lower in collision and drop episodes",
    ),
    _f(_SA, "failure_mode", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SA, "failure_mode", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_SA, "episode_id", None, _N, (), _IDENTITY),
    # ------------------------------------------------------------ training_data_mining
    _f(
        _TM,
        "task_success",
        "task_success_flag",
        _D,
        (_ACC, _MASK),
        "relevance for this profile IS clean success (CLAUDE.md 1.3): a ranker must use the flag; "
        "Tier 1 metrics are partly definitional, so the masked ablation run and Tier 2 decide",
    ),
    _f(
        _TM,
        "physics_stability_score",
        "physics_stability_score",
        _D,
        (_ACC, _MASK),
        "the corrupted-rollout threshold and the grade-4 requirement read the stability score; "
        "same quantity as the item-quality feature",
    ),
    _f(
        _TM,
        "failure_mode",
        "task_success_flag",
        _I,
        (_ACC,),
        "the divergence guard is subsumed by success; success == (failure_mode == none)",
    ),
    _f(_TM, "robot_model", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_TM, "robot_model", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_TM, "robot_model", "robot_model_exact", _N, (), _NO_PARAM_TARGETS),
    _f(_TM, "task_type", "task_type_exact", _N, (), _NO_PARAM_TARGETS),
    _f(_TM, "task_type", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_TM, "object_shape", "bm25_entities", _I, (_ACC,), "mjcf_entities hold object_<shape>"),
    _f(_TM, "object_shape", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(
        _TM,
        "event_tokens",
        "anomaly_score",
        _P,
        (_ACC, _MASK),
        "anomaly tokens cap a segment's grade at 2; anomaly_score rises with those events; "
        "masked in ablation",
    ),
    _f(_TM, "event_tokens", "torque_sat_ratio", _P, (_ACC, _MASK), "see anomaly_score"),
    _f(_TM, "failure_mode", "sensor_snr_db", _P, (_MASK,), _PROXY),
    _f(_TM, "failure_mode", "segment_entropy", _P, (_MASK,), _PROXY),
    _f(_TM, "phase", "sensor_snr_db", _P, (_MASK,), _PROXY),
    _f(_TM, "phase", "segment_entropy", _P, (_MASK,), _PROXY),
    _f(_TM, "phase", "bm25_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_TM, "phase", "cos_text_caption", _I, (_ACC, _SRC), _CAPTION_TEXT),
    _f(_TM, "episode_id", None, _N, (), _IDENTITY),
    # ---------------------------------------------------------------- sim_config_match
    _f(
        _SC,
        "robot_model",
        "robot_model_exact",
        _D,
        (_ACC, _MASK),
        "the gate of the rule is robot equality, which this feature is; the profile is defined "
        "by parameter proximity",
    ),
    _f(_SC, "ctrl_mode", "ctrl_mode_exact", _D, (_ACC, _MASK), "gate of the rule == feature"),
    _f(_SC, "task_type", "task_type_exact", _D, (_ACC, _MASK), "gate of the rule == feature"),
    _f(
        _SC,
        "object_mass_kg",
        "delta_mass_abs",
        _D,
        (_ACC, _MASK),
        "the grade is a monotone function of the (log-)mass distance; the feature is the absolute "
        "mass difference",
    ),
    _f(
        _SC,
        "surface_friction",
        "delta_friction_abs",
        _D,
        (_ACC, _MASK),
        "the grade is a monotone function of the friction distance; same quantity",
    ),
    _f(_SC, "robot_model", "cos_motion_robot", _I, (_ACC,), "embodiment-specific embedding"),
    _f(
        _SC,
        "object_mass_kg",
        "bm25_caption",
        _I,
        (_ACC, _SRC),
        "captions print the object mass; " + _CAPTION_TEXT,
    ),
    _f(
        _SC,
        "object_mass_kg",
        "cos_motion_canonical",
        _I,
        (_ACC,),
        "dynamics depend physically on the mass (a real signal, not a labelling artefact)",
    ),
    _f(
        _SC,
        "surface_friction",
        "cos_motion_canonical",
        _I,
        (_ACC,),
        "slip behaviour depends physically on friction",
    ),
    _f(_SC, "episode_id", None, _N, (), _IDENTITY),
)

_FEATURES: Final[frozenset[str]] = frozenset(feature_names())
_SIGNALS: Final[dict[str, frozenset[str]]] = {p.value: sigs for p, sigs in RULE_SIGNALS.items()}
for _finding in FINDINGS:  # import-time guards: the table must describe real rules and features
    if _finding.feature is not None and _finding.feature not in _FEATURES:
        raise RuntimeError(f"leakage FINDINGS names an unknown feature {_finding.feature!r}")
    if _finding.signal not in _SIGNALS[_finding.profile]:
        raise RuntimeError(
            f"leakage FINDINGS: {_finding.profile} does not read {_finding.signal!r}"
        )


def ablation_feature_mask(profile: RankingProfile) -> frozenset[str]:
    """Features dropped in the Tier-1 ablation run of ``profile``.

    The union of the ``direct`` and ``proxy`` findings that carry ``masked_in_ablation``. The mask
    is never empty for the four profiles: a profile whose direct features are constant after its
    default filters (training_data_mining) or that has none (scene_discovery) is still exposed to
    the item-static proxies.
    """
    return frozenset(
        f.feature
        for f in FINDINGS
        if f.profile == profile.value
        and f.feature is not None
        and f.exposure in (Exposure.direct, Exposure.proxy)
        and Handling.masked_in_ablation in f.handling
    )


# ------------------------------------------------------------------------------- empirical
@dataclass(frozen=True, eq=False)
class PairSample:
    """Pooled (query, candidate) pairs: profile, label and a column per provided feature."""

    profile: Str
    label: I8
    features: Mapping[str, F64]


class EmpiricalRow(_Frozen):
    profile: str
    feature: str
    n: int
    spearman: FiniteFloat | None
    abs_rho: FiniteFloat | None
    near_rule: bool


class EmpiricalResult(_Frozen):
    status: Literal["evaluated", "not_evaluated"]
    threshold: FiniteFloat
    rows: tuple[EmpiricalRow, ...] = ()
    near_rule: tuple[EmpiricalRow, ...] = ()
    not_evaluated: tuple[str, ...] = ()
    n_pairs: dict[str, int] = Field(default_factory=lambda: {})
    note: str = ""


def _average_ranks(x: F64) -> F64:
    """1-based ranks with ties averaged (vectorised)."""
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    first = np.cumsum(counts) - counts + 1
    return (first + (counts - 1) / 2.0)[inverse.reshape(-1)].astype(np.float64)


def _spearman(a: F64, b: F64) -> float | None:
    """Spearman rho, ``None`` when either side is constant (undefined, never NaN)."""
    ra, rb = _average_ranks(a), _average_ranks(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denom <= 0.0 or not np.isfinite(denom):
        return None
    rho = float((ra * rb).sum() / denom)
    return max(-1.0, min(1.0, rho))


def empirical_check(
    sample: PairSample,
    *,
    near_rule_abs_rho: float,
    max_pairs_per_profile: int = 200_000,
    seed: int = 0,
) -> EmpiricalResult:
    """Spearman correlation of each provided feature with the label, per profile.

    Pairs with a non-finite feature value are skipped for that feature. Profiles with more than
    ``max_pairs_per_profile`` pairs are subsampled deterministically (``default_rng([seed, i])``).
    """
    if not 0.0 <= near_rule_abs_rho <= 1.0:
        raise ValueError("near_rule_abs_rho must be in [0, 1]")
    n = int(sample.label.shape[0])
    if sample.profile.shape[0] != n or any(v.shape[0] != n for v in sample.features.values()):
        raise ValueError("profile, label and every feature column must have the same length")
    rows: list[EmpiricalRow] = []
    n_pairs: dict[str, int] = {}
    for i, profile in enumerate(sorted({str(p) for p in sample.profile})):
        idx = np.flatnonzero(sample.profile == profile)
        if idx.size > max_pairs_per_profile:
            rng = np.random.default_rng([seed, i])
            idx = np.sort(rng.choice(idx, size=max_pairs_per_profile, replace=False))
        n_pairs[profile] = int(idx.size)
        label = sample.label[idx].astype(np.float64)
        for name in sorted(sample.features):
            col = np.asarray(sample.features[name], dtype=np.float64)[idx]
            ok = np.isfinite(col)
            rho = _spearman(label[ok], col[ok]) if ok.sum() >= 2 else None
            rows.append(
                EmpiricalRow(
                    profile=profile,
                    feature=name,
                    n=int(ok.sum()),
                    spearman=rho,
                    abs_rho=None if rho is None else abs(rho),
                    near_rule=rho is not None and abs(rho) > near_rule_abs_rho,
                )
            )
    return EmpiricalResult(
        status="evaluated",
        threshold=near_rule_abs_rho,
        rows=tuple(rows),
        near_rule=tuple(r for r in rows if r.near_rule),
        not_evaluated=tuple(sorted(_FEATURES - set(sample.features))),
        n_pairs=n_pairs,
        note=(
            "Spearman over pooled (query, candidate) pairs of the candidate pools; features not "
            "provided here need the matrix logged by ltr/features.py and are listed in "
            "not_evaluated"
        ),
    )


def pooled_pairs(
    table: SegmentTable, queries: tuple[LabeledQuery, ...], cfg: Tier1Config, *, seed: int
) -> PairSample:
    """Uniform pair sample of the candidate pools, with the document-field feature columns.

    Per query at most ``max_pairs_per_profile / n_queries_of_the_profile`` pairs are drawn
    (``default_rng([seed, query index])``). The feature columns are the item-static features
    (``ITEM_STATIC_FEATURE_SOURCES``: verbatim copies of document fields, ``task_success_flag`` =
    ``float(task_success)``); every other feature is the harness' job (see the module docstring).
    """
    seg_split = table.split_of_segments(cfg.splits.n_folds, cfg.splits.seed)
    per_profile_queries: dict[str, int] = {}
    for q in queries:
        per_profile_queries[q.profile.value] = per_profile_queries.get(q.profile.value, 0) + 1
    columns = {
        name: table.doc_fields[path]
        for name, path in ITEM_STATIC_FEATURE_SOURCES.items()
        if path in table.doc_fields and bool(np.isfinite(table.doc_fields[path]).any())
    }
    profiles: list[Str] = []
    labels: list[I8] = []
    feats: dict[str, list[F64]] = {name: [] for name in columns}
    for qi, q in enumerate(sorted(queries, key=lambda x: x.query_id)):
        pool = np.flatnonzero(candidate_pool(q, table, cfg, seg_split))
        if pool.size == 0:
            continue
        cap = max(1, cfg.leakage.max_pairs_per_profile // per_profile_queries[q.profile.value])
        if pool.size > cap:
            pool = np.sort(np.random.default_rng([seed, qi]).choice(pool, size=cap, replace=False))
        vec = label_vector(q, table, cfg)
        labels.append(vec[pool])
        profiles.append(np.full(pool.size, q.profile.value, dtype=f"<U{len(q.profile.value)}"))
        for name, col in columns.items():
            feats[name].append(col[pool])
    empty: Str = np.array([], dtype=np.str_)
    return PairSample(
        profile=np.concatenate(profiles) if profiles else empty,
        label=np.concatenate(labels) if labels else np.array([], dtype=np.int8),
        features={
            name: (np.concatenate(parts) if parts else np.array([], dtype=np.float64))
            for name, parts in feats.items()
        },
    )


# ----------------------------------------------------------------------------------- report
class LeakageReport(_Frozen):
    """Structured, JSON-serialisable leakage report (see the module docstring)."""

    schema_: str = Field(default=REPORT_SCHEMA, alias="schema")
    config_sha256: str
    feature_spec_hash: str
    corpus: str | None = None
    corpus_fingerprint: str | None = None
    rule_signals: dict[str, tuple[str, ...]]
    findings: tuple[Finding, ...]
    ablation_masks: dict[str, tuple[str, ...]]
    empirical: EmpiricalResult
    instructions: tuple[str, ...]
    tier2_requirement: str

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    def to_json(self) -> str:
        """Canonical JSON (sorted keys, indented, trailing newline)."""
        payload = self.model_dump(mode="json", by_alias=True)
        return (
            json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n"
        )


def leakage_report(
    cfg: Tier1Config,
    *,
    pairs: PairSample | None = None,
    corpus: str | None = None,
    corpus_fingerprint: str | None = None,
    seed: int = 0,
) -> LeakageReport:
    """Build the report; ``pairs`` (optional) enables the empirical near-rule check."""
    threshold = cfg.leakage.near_rule_abs_rho
    if pairs is None:
        empirical = EmpiricalResult(
            status="not_evaluated",
            threshold=threshold,
            not_evaluated=tuple(sorted(_FEATURES)),
            note="no pooled pairs were supplied; run pooled_pairs / the harness feature matrix",
        )
    else:
        empirical = empirical_check(
            pairs,
            near_rule_abs_rho=threshold,
            max_pairs_per_profile=cfg.leakage.max_pairs_per_profile,
            seed=seed,
        )
    return LeakageReport(
        config_sha256=config_sha256(cfg),
        feature_spec_hash=feature_spec_hash(),
        corpus=corpus,
        corpus_fingerprint=corpus_fingerprint,
        rule_signals={p: tuple(sorted(s)) for p, s in sorted(_SIGNALS.items())},
        findings=FINDINGS,
        ablation_masks={p.value: tuple(sorted(ablation_feature_mask(p))) for p in RankingProfile},
        empirical=empirical,
        instructions=(
            TIER2_REQUIREMENT,
            "Run the Tier-1 ablation: train each profile with all features and again without "
            "ablation_masks[profile]; a large gap shows the ranker leans on rule-shared features.",
            "Tier 1 metrics of profiles with direct exposures (training_data_mining, "
            "sim_config_match, sensor_anomaly_debug) are partly definitional, and the item-static "
            "proxies (sensor_snr_db, segment_entropy, anomaly_score, torque_sat_ratio, and for "
            "scene_discovery also the outcome features) can carry the outcome / failure mode / "
            "phase the rules read: quote Tier 1 metrics only next to the ablation run and the "
            "Tier 2 result.",
            f"Features with |Spearman rho| > {threshold} are near-rule warnings: do not cite them "
            "as evidence of ranker skill.",
            "Re-run the empirical check with the full feature matrix logged by ltr/features.py: "
            "every feature listed under not_evaluated has not been checked yet.",
        ),
        tier2_requirement=TIER2_REQUIREMENT,
    )


def render_markdown(report: LeakageReport) -> str:
    """Human-readable rendering of ``report`` (tables per profile)."""
    out: list[str] = ["# Tier 1 label leakage report", ""]
    out.append(f"- config sha256: `{report.config_sha256}`")
    out.append(f"- FEATURE_SPEC hash: `{report.feature_spec_hash}`")
    if report.corpus is not None:
        out.append(f"- corpus: `{report.corpus}` (fingerprint `{report.corpus_fingerprint}`)")
    out += ["", "## Instructions", ""]
    out += [f"{i}. {text}" for i, text in enumerate(report.instructions, start=1)]
    for profile in sorted(report.rule_signals):
        out += ["", f"## {profile}", ""]
        out.append("Rule reads: " + ", ".join(f"`{s}`" for s in report.rule_signals[profile]))
        out += [
            "",
            "| signal | feature | exposure | handling | rationale |",
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
        for f in report.findings:
            if f.profile == profile:
                handling = ", ".join(h.value for h in f.handling) or "-"
                feature = f"`{f.feature}`" if f.feature else "-"
                cells = (f"`{f.signal}`", feature, f.exposure.value, handling, f.rationale)
                out.append("| " + " | ".join(cells) + " |")
        mask = report.ablation_masks.get(profile, ())
        out += [
            "",
            "Features masked in ablation: "
            + (", ".join(f"`{m}`" for m in mask) if mask else "none"),
        ]
    emp = report.empirical
    out += ["", "## Empirical near-rule check (Spearman rho vs label)", ""]
    out.append(f"Status: {emp.status}; threshold |rho| > {emp.threshold}. {emp.note}")
    if emp.rows:
        out += [
            "",
            "| profile | feature | n | rho | near-rule |",
            "| :--- | :--- | ---: | ---: | :--- |",
        ]
        for r in sorted(emp.rows, key=lambda x: (x.profile, -(x.abs_rho or 0.0), x.feature)):
            rho = "n/a" if r.spearman is None else f"{r.spearman:+.3f}"
            out.append(
                f"| {r.profile} | `{r.feature}` | {r.n} | {rho} | {'YES' if r.near_rule else ''} |"
            )
    out += ["", "### Near-rule warnings", ""]
    if emp.near_rule:
        out += [
            f"- {r.profile}: `{r.feature}` (rho {r.spearman:+.3f})"
            for r in emp.near_rule
            if r.spearman is not None
        ]
    else:
        out.append("- none among the evaluated features")
    if emp.not_evaluated:
        out += [
            "",
            "Not evaluated (need the ltr/features.py matrix): "
            + ", ".join(f"`{x}`" for x in emp.not_evaluated),
        ]
    out += ["", "## Tier 2 requirement", "", report.tier2_requirement, ""]
    return "\n".join(out)
