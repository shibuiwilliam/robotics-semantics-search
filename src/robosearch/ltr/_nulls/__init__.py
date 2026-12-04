"""Null models of condition Z (ADR-0019 D-3): label-shuffled model ensemble, random rankers and
the pure statistic that compares a candidate with them.

* :mod:`.spec` sizes and seeds; :mod:`.shuffle` the within-query label shuffle;
* :mod:`.random_family` the hash-ordered random rankers;
* :mod:`.ensemble` building, atomic publication and verification of the shuffled ensemble;
* :mod:`.zstat` the rank and interval tests, ``not_evaluable`` handling and the degenerate-ensemble
  detector (pure functions; the gate supplies the per-query metric values).
"""

from __future__ import annotations

from robosearch.ltr._nulls.ensemble import (
    NULL_CANDIDATES_DIR,
    NULLS_FILE,
    NULLS_SCHEMA,
    TRAINING_SET_FILE,
    NullEnsemble,
    NullEnsembleError,
    NullMember,
    VerifiedNullEnsemble,
    build_null_ensemble,
    load_shuffled_models,
    member_dir_name,
    null_root_of,
    publish_null_ensemble,
    verify_null_ensemble,
)
from robosearch.ltr._nulls.random_family import random_score, random_score_u64, random_scores
from robosearch.ltr._nulls.shuffle import shuffle_labels_within_query
from robosearch.ltr._nulls.spec import (
    BOOTSTRAP_SEED_PREFIX,
    DEFAULT_SPEC,
    N_BOOT,
    N_RANDOM,
    N_SHUFFLED,
    RANDOM_SEED_BASE,
    SHUFFLED_SEED_BASE,
    NullSpec,
)
from robosearch.ltr._nulls.zstat import (
    FAMILIES,
    METRICS,
    ZComparison,
    ZResult,
    ensemble_is_degenerate,
    evaluate_condition_z,
    identical_to_rrf,
    z_compare,
    z_condition_name,
    z_rng,
)

__all__ = [
    "BOOTSTRAP_SEED_PREFIX",
    "DEFAULT_SPEC",
    "FAMILIES",
    "METRICS",
    "NULLS_FILE",
    "NULLS_SCHEMA",
    "NULL_CANDIDATES_DIR",
    "N_BOOT",
    "N_RANDOM",
    "N_SHUFFLED",
    "RANDOM_SEED_BASE",
    "SHUFFLED_SEED_BASE",
    "TRAINING_SET_FILE",
    "NullEnsemble",
    "NullEnsembleError",
    "NullMember",
    "NullSpec",
    "VerifiedNullEnsemble",
    "ZComparison",
    "ZResult",
    "build_null_ensemble",
    "ensemble_is_degenerate",
    "evaluate_condition_z",
    "identical_to_rrf",
    "load_shuffled_models",
    "member_dir_name",
    "null_root_of",
    "publish_null_ensemble",
    "random_score",
    "random_score_u64",
    "random_scores",
    "shuffle_labels_within_query",
    "verify_null_ensemble",
    "z_compare",
    "z_condition_name",
    "z_rng",
]
