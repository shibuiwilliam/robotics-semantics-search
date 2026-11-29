"""Tier 1 Silver label rules: graded relevance 0-4 from ground-truth scenario metadata only.

L5 (``ltr``). ``label(query, facts, cfg) -> int`` is the SPEC: a total, deterministic function of
the query's **intent** (the ground-truth facts the query asks for, see ``queries.QueryIntent``) and
the segment's :class:`~robosearch.ltr._labels.tier1_table.SegmentFacts`. ``label_vector`` is the
vectorised implementation used on whole corpora; the tests pin ``label_vector == label`` for every
generated query on every segment. A retrieved candidate that is not in the stored qrels has
label 0 because the stored qrels are exactly the positives of this function.

Label-leakage guard (CLAUDE.md 4.6, risk R-6). The rules read ONLY ground-truth scenario metadata:
episode parameters (``robot_model``, ``task_type``, ``ctrl_mode``, ``object_mass_kg``,
``surface_friction``), outcomes (``failure_mode``, ``task_success``, ``physics_stability_score``),
the segment's GT event tokens, its phase, and the seed episode id. They never read a quantity that
is computed from a (query, candidate) pair at search time (DTW distance, BM25 score, cosine, RRF
score, channel hits) and they do not import the feature code; the tests assert both. Some GT
fields are ALSO feature inputs (``task_success`` -> ``task_success_flag``, the stability score,
parameters -> ``*_exact`` / ``delta_*``, event tokens -> ``event_*``); every such overlap is
listed and handled in ``leakage.py`` (``FINDINGS``) and reported by ``leakage_report``.
``RULE_SIGNALS`` declares what each rule reads; ``test_rule_signals_declaration_is_exact`` runs the
rules against a recording proxy so the declaration cannot drift from the code.

Seed episode. A query is a (mutated) copy of its seed segment, so the seed's own episode would
receive free top grades. By default (``exclude_seed_episode``) it is excluded from the candidate
pool and ``label`` returns 0 for its segments; evaluation code must drop those candidates before
scoring (``label_candidates`` does).

Rules (grades 0-4; 0 = irrelevant). "Mentioned" = the intent field is set; unmentioned facts never
restrict a match.

``scene_discovery``  (NL scene / failure-visual search; intent: failure_mode always, robot_model,
task_type, object_shape, phase_label, event_tokens optionally)
    reads: failure_mode, robot_model, task_type, object_shape, phase, event_tokens
    0  outcome differs (``failure_mode`` unequal or unknown)
    1  outcome equal, but a mentioned robot / task / object shape differs (wrong scene)
    2  outcome and scene equal, no mentioned alignment fact matches (or none was mentioned)
    3  some, not all, of the mentioned alignment facts match
    4  every mentioned alignment fact matches
    Alignment facts: the segment's (dominant) phase equals ``phase_label``; the intent's event
    tokens occur in the segment's GT event sequence in order (subsequence).
    Rationale: "same scenario family, graded up by phase / event signature" (CLAUDE.md 4.6 Tier 1).
    The outcome is the defining aspect of failure-visual search, so it is a gate, not a grade.

``sensor_anomaly_debug``  (exact behaviour match; intent: failure_mode, event_tokens = the GT
signature of the seed segment, always set even when the exposed query is a waveform only)
    reads: failure_mode, event_tokens
    0  ``failure_mode`` differs (hard negatives: same robot/task, different failure) or the
       signature is empty
    else with ``lev`` the Levenshtein distance of the two GT token sequences and
    ``s = 1 - lev / max(len(signature), len(segment tokens))``:
    4  lev == 0 (identical sequence)   3  s >= grade3_min_sim   2  s >= grade2_min_sim
    1  s > 0 (some aligned token)      0  otherwise
    Rationale: "same failure mode + shared ground-truth event sequence, Levenshtein graded". The
    labels use the GT sequence, whereas the exposed query is a phrase (a subsequence of it) and / or
    a mutated waveform, so a ranker still has to recover the match from DTW / event features.

``training_data_mining``  (clean demonstrations; intent: robot_model, task_type, object_shape
optionally)
    reads: task_success, failure_mode, physics_stability_score, robot_model, task_type,
    object_shape, event_tokens, phase
    0  not a clean success: ``task_success`` is not true / unknown, ``failure_mode == divergence``,
       or the stability score is unknown or below ``corrupt_stability_below`` (corrupted rollouts
       are labelled 0 explicitly)
    1  clean success but a mentioned robot / task / object shape differs
    2  family match, but the segment contains an anomaly token or lies outside the manipulation
       phases (approach / unknown phase)
    3  family match, clean segment in a contact phase (CONTACT, RELEASE), or in a core phase with
       stability below ``clean_stability_at_least``
    4  family match, clean segment in a core phase (GRASP_LIFT, MANIPULATE) with stability at
       least ``clean_stability_at_least``
    Rationale: curate clean, successful rollouts; segments covering the grasp-and-carry core are
    the most useful demonstration material. Diversity is a list-level property handled by MMR, not
    a per-pair label.

``sim_config_match``  (parameter / setup match; intent: robot_model, task_type, ctrl_mode,
object_mass_kg, surface_friction optionally, taken from a seed episode and perturbed)
    reads: robot_model, task_type, ctrl_mode, object_mass_kg, surface_friction
    0  a mentioned robot / task / ctrl differs or is unknown, or a mentioned numeric field of the
       segment is unknown / non-finite / (mass) non-positive
    else the normalised distance ``d = max`` over the mentioned numeric targets of
    ``|ln(mass / target)| / mass_log_range`` and ``|friction - target| / friction_range``:
    4  d <= band4   3  d <= band3   2  d <= band2   1  d <= band1   0  otherwise
    Rationale: "graded by normalised parameter distance bands plus same robot/task/ctrl"; the
    Chebyshev ``max`` demands that every mentioned parameter is close. Outcomes are not read:
    a setup match is a setup match whether the rollout succeeded.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_config import Tier1Config
from robosearch.ltr._labels.tier1_table import SegmentFacts, SegmentTable
from robosearch.schemas.ltr import RankingProfile

__all__ = [
    "RULE_SIGNALS",
    "is_subsequence",
    "label",
    "label_vector",
    "levenshtein",
]

_DIVERGENCE: Final[str] = "divergence"
_EPS: Final[float] = 1e-12
"""Tolerance of the ``s >= band`` comparisons (identical in the scalar and vector paths)."""

RULE_SIGNALS: Final[Mapping[RankingProfile, frozenset[str]]] = {
    RankingProfile.scene_discovery: frozenset(
        {
            "episode_id",
            "failure_mode",
            "robot_model",
            "task_type",
            "object_shape",
            "phase",
            "event_tokens",
        }
    ),
    RankingProfile.sensor_anomaly_debug: frozenset({"episode_id", "failure_mode", "event_tokens"}),
    RankingProfile.training_data_mining: frozenset(
        {
            "episode_id",
            "task_success",
            "failure_mode",
            "physics_stability_score",
            "robot_model",
            "task_type",
            "object_shape",
            "event_tokens",
            "phase",
        }
    ),
    RankingProfile.sim_config_match: frozenset(
        {
            "episode_id",
            "robot_model",
            "task_type",
            "ctrl_mode",
            "object_mass_kg",
            "surface_friction",
        }
    ),
}
"""``SegmentFacts`` fields each profile's rule reads (``episode_id``: seed-episode exclusion)."""


# ------------------------------------------------------------------------------------ helpers
def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """Edit distance (insert / delete / substitute, unit costs) between two token sequences."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def is_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    """True when ``needle`` occurs in ``haystack`` in order (gaps allowed); ``()`` always does."""
    it = iter(haystack)
    return all(token in it for token in needle)


def _anomaly_grade(lev: int, s: float, g2: float, g3: float) -> int:
    if lev == 0:
        return 4
    if s + _EPS >= g3:
        return 3
    if s + _EPS >= g2:
        return 2
    return 1 if s > 0.0 else 0


def _sim_distance_mass(mass: float, target: float, log_range: float) -> float:
    ratio = np.float64(mass) / np.float64(target)
    return float(abs(np.log(ratio)) / np.float64(log_range))


def _sim_grade(d: float, cfg: Tier1Config) -> int:
    r = cfg.rules.sim_config_match
    if d <= r.band4:
        return 4
    if d <= r.band3:
        return 3
    if d <= r.band2:
        return 2
    return 1 if d <= r.band1 else 0


# ------------------------------------------------------------------------------ scalar (spec)
def label(query: LabeledQuery, facts: SegmentFacts, cfg: Tier1Config) -> int:
    """Grade 0-4 of one (query, segment) pair; total, deterministic (see the module docstring)."""
    if cfg.exclude_seed_episode and facts.episode_id == query.seed_episode_id:
        return 0
    profile = query.profile
    if profile is RankingProfile.scene_discovery:
        return _scene(query, facts)
    if profile is RankingProfile.sensor_anomaly_debug:
        return _anomaly(query, facts, cfg)
    if profile is RankingProfile.training_data_mining:
        return _mining(query, facts, cfg)
    return _sim(query, facts, cfg)


def _scene(q: LabeledQuery, f: SegmentFacts) -> int:
    it = q.intent
    if it.failure_mode is None or f.failure_mode is None or f.failure_mode != it.failure_mode:
        return 0
    if it.robot_model is not None and f.robot_model != it.robot_model:
        return 1
    if it.task_type is not None and f.task_type != it.task_type:
        return 1
    if it.object_shape is not None and f.object_shape != it.object_shape:
        return 1
    mentioned = matched = 0
    if it.phase_label is not None:
        mentioned += 1
        matched += f.phase == it.phase_label
    if it.event_tokens:
        mentioned += 1
        matched += is_subsequence(it.event_tokens, f.event_tokens)
    if mentioned == 0 or matched == 0:
        return 2
    return 4 if matched == mentioned else 3


def _anomaly(q: LabeledQuery, f: SegmentFacts, cfg: Tier1Config) -> int:
    it = q.intent
    if it.failure_mode is None or f.failure_mode is None or f.failure_mode != it.failure_mode:
        return 0
    sig = it.event_tokens
    if not sig:
        return 0
    seq = f.event_tokens
    lev = levenshtein(sig, seq)
    s = 1.0 - lev / max(len(sig), len(seq))
    r = cfg.rules.sensor_anomaly_debug
    return _anomaly_grade(lev, s, r.grade2_min_sim, r.grade3_min_sim)


def _mining(q: LabeledQuery, f: SegmentFacts, cfg: Tier1Config) -> int:
    it = q.intent
    r = cfg.rules.training_data_mining
    if f.task_success is not True:
        return 0
    if f.failure_mode == _DIVERGENCE:
        return 0
    stab = f.physics_stability_score
    if stab is None or not stab >= r.corrupt_stability_below:
        return 0
    if it.robot_model is not None and f.robot_model != it.robot_model:
        return 1
    if it.task_type is not None and f.task_type != it.task_type:
        return 1
    if it.object_shape is not None and f.object_shape != it.object_shape:
        return 1
    if any(t in cfg.anomaly_tokens for t in f.event_tokens):
        return 2
    if f.phase in r.core_phases:
        return 4 if stab >= r.clean_stability_at_least else 3
    return 3 if f.phase in r.contact_phases else 2


def _sim(q: LabeledQuery, f: SegmentFacts, cfg: Tier1Config) -> int:
    it = q.intent
    r = cfg.rules.sim_config_match
    for want, have in (
        (it.robot_model, f.robot_model),
        (it.task_type, f.task_type),
        (it.ctrl_mode, f.ctrl_mode),
    ):
        if want is not None and have != want:
            return 0
    d = 0.0
    if it.object_mass_kg is not None:
        m = f.object_mass_kg
        if m is None or not math.isfinite(m) or m <= 0.0:
            return 0
        d = max(d, _sim_distance_mass(m, it.object_mass_kg, r.mass_log_range))
    if it.surface_friction is not None:
        fr = f.surface_friction
        if fr is None or not math.isfinite(fr):
            return 0
        d = max(d, float(abs(np.float64(fr) - np.float64(it.surface_friction)) / r.friction_range))
    return _sim_grade(d, cfg)


# ----------------------------------------------------------------------------- vectorised
I8 = NDArray[np.int8]
Bool = NDArray[np.bool_]


@lru_cache(maxsize=4096)
def _lev_cached(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    return levenshtein(a, b)


def _seed_mask(query: LabeledQuery, table: SegmentTable) -> Bool:
    pos = bisect_left(table.episodes, query.seed_episode_id)
    if pos >= len(table.episodes) or table.episodes[pos] != query.seed_episode_id:
        return np.zeros(table.n_segments, dtype=np.bool_)
    return table.episode_index == pos


def label_vector(query: LabeledQuery, table: SegmentTable, cfg: Tier1Config) -> I8:
    """Grades of ``query`` against every row of ``table`` (``int8``, shape ``(n_segments,)``).

    Equal to ``[label(query, table.facts(i), cfg) for i in ...]`` (tested) but vectorised: the
    only per-element Python work is over the UNIQUE event sequences of the corpus.
    """
    profile = query.profile
    if profile is RankingProfile.scene_discovery:
        out = _scene_vec(query, table)
    elif profile is RankingProfile.sensor_anomaly_debug:
        out = _anomaly_vec(query, table, cfg)
    elif profile is RankingProfile.training_data_mining:
        out = _mining_vec(query, table, cfg)
    else:
        out = _sim_vec(query, table, cfg)
    if cfg.exclude_seed_episode:
        out = np.where(_seed_mask(query, table), np.int8(0), out)
    return out.astype(np.int8, copy=False)


def _scene_vec(q: LabeledQuery, t: SegmentTable) -> I8:
    it = q.intent
    n = t.n_segments
    if it.failure_mode is None:
        return np.zeros(n, dtype=np.int8)
    outcome = t.failure_mode.equals(it.failure_mode)
    scene_ok = np.ones(n, dtype=np.bool_)
    for col, want in (
        (t.robot_model, it.robot_model),
        (t.task_type, it.task_type),
        (t.object_shape, it.object_shape),
    ):
        if want is not None:
            scene_ok &= col.equals(want)
    mentioned = 0
    matched = np.zeros(n, dtype=np.int8)
    if it.phase_label is not None:
        mentioned += 1
        matched += t.phase.equals(it.phase_label).astype(np.int8)
    if it.event_tokens:
        mentioned += 1
        flags = np.array([is_subsequence(it.event_tokens, s) for s in t.sequences], dtype=np.bool_)
        matched += flags[t.seq_id].astype(np.int8)
    if mentioned == 0:
        graded = np.full(n, 2, dtype=np.int8)
    else:
        graded = np.where(matched == mentioned, 4, np.where(matched > 0, 3, 2)).astype(np.int8)
    return np.where(outcome, np.where(scene_ok, graded, 1), 0).astype(np.int8)


def _anomaly_vec(q: LabeledQuery, t: SegmentTable, cfg: Tier1Config) -> I8:
    it = q.intent
    n = t.n_segments
    sig = it.event_tokens
    if it.failure_mode is None or not sig:
        return np.zeros(n, dtype=np.int8)
    gate = t.failure_mode.equals(it.failure_mode)
    r = cfg.rules.sensor_anomaly_debug
    grades = np.zeros(len(t.sequences), dtype=np.int8)
    for k, seq in enumerate(t.sequences):
        lev = _lev_cached(sig, seq)
        s = 1.0 - lev / max(len(sig), len(seq))
        grades[k] = _anomaly_grade(lev, s, r.grade2_min_sim, r.grade3_min_sim)
    return np.where(gate, grades[t.seq_id], 0).astype(np.int8)


def _mining_vec(q: LabeledQuery, t: SegmentTable, cfg: Tier1Config) -> I8:
    it = q.intent
    n = t.n_segments
    r = cfg.rules.training_data_mining
    stab = t.physics_stability_score
    with np.errstate(invalid="ignore"):
        stab_ok = stab >= r.corrupt_stability_below  # NaN -> False
        stab_clean = stab >= r.clean_stability_at_least
    ok = (t.task_success == 1) & ~t.failure_mode.equals(_DIVERGENCE) & stab_ok
    family = np.ones(n, dtype=np.bool_)
    for col, want in (
        (t.robot_model, it.robot_model),
        (t.task_type, it.task_type),
        (t.object_shape, it.object_shape),
    ):
        if want is not None:
            family &= col.equals(want)
    anomalous = np.array(
        [any(tok in cfg.anomaly_tokens for tok in s) for s in t.sequences], dtype=np.bool_
    )[t.seq_id]
    core = t.phase.isin(r.core_phases)
    contact = t.phase.isin(r.contact_phases)
    base = np.where(core, np.where(stab_clean, 4, 3), np.where(contact, 3, 2))
    graded = np.where(anomalous, 2, base)
    return np.where(ok, np.where(family, graded, 1), 0).astype(np.int8)


def _sim_vec(q: LabeledQuery, t: SegmentTable, cfg: Tier1Config) -> I8:
    it = q.intent
    n = t.n_segments
    r = cfg.rules.sim_config_match
    ok = np.ones(n, dtype=np.bool_)
    for col, want in (
        (t.robot_model, it.robot_model),
        (t.task_type, it.task_type),
        (t.ctrl_mode, it.ctrl_mode),
    ):
        if want is not None:
            ok &= col.equals(want)
    d = np.zeros(n, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        if it.object_mass_kg is not None:
            m = t.object_mass_kg
            ok &= np.isfinite(m) & (m > 0.0)
            ratio = m / np.float64(it.object_mass_kg)
            d = np.maximum(d, np.abs(np.log(ratio)) / np.float64(r.mass_log_range))
        if it.surface_friction is not None:
            fr = t.surface_friction
            ok &= np.isfinite(fr)
            d = np.maximum(
                d, np.abs(fr - np.float64(it.surface_friction)) / np.float64(r.friction_range)
            )
    d = np.where(ok, d, np.inf)
    graded = np.select(
        [d <= r.band4, d <= r.band3, d <= r.band2, d <= r.band1], [4, 3, 2, 1], default=0
    )
    return np.where(ok, graded, 0).astype(np.int8)
