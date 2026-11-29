"""Public API of the planted scenarios (see README.md in this directory).

* :func:`build_planted_corpus` - the deterministic ~40-episode / ~400-segment corpus;
* :func:`expected_hits` - brute-force expectations derived from the planted facts alone;
* :func:`assert_scenario_on_backend` - feed, route EN+JA, recall, compare, on ANY ``IndexBackend``;
* :func:`assert_factory_refuses_mismatch` - the factory-level manifest refusal (G2).
"""

from __future__ import annotations

from tests.integration.scenarios.corpus import (
    CONCEPTS,
    VECTOR_FIELDS,
    EpisodeFacts,
    PlantedCorpus,
    build_planted_corpus,
    concept_axis,
    planted_manifest,
)
from tests.integration.scenarios.oracle import (
    NORMATIVE,
    REFERENCE_BACKEND,
    BackendSemantics,
    ExpectedHits,
    expected_hits,
)
from tests.integration.scenarios.runner import (
    ScenarioRun,
    assert_factory_refuses_mismatch,
    assert_hits,
    assert_no_same_episode_overlap,
    assert_scenario_on_backend,
    mismatched_manifests,
    plan_mismatches,
)
from tests.integration.scenarios.specs import (
    ScenarioSpec,
    get_scenario,
    intended_plan,
    load_scenarios,
)

__all__ = [
    "CONCEPTS",
    "NORMATIVE",
    "REFERENCE_BACKEND",
    "VECTOR_FIELDS",
    "BackendSemantics",
    "EpisodeFacts",
    "ExpectedHits",
    "PlantedCorpus",
    "ScenarioRun",
    "ScenarioSpec",
    "assert_factory_refuses_mismatch",
    "assert_hits",
    "assert_no_same_episode_overlap",
    "assert_scenario_on_backend",
    "build_planted_corpus",
    "concept_axis",
    "expected_hits",
    "get_scenario",
    "intended_plan",
    "load_scenarios",
    "mismatched_manifests",
    "plan_mismatches",
    "planted_manifest",
]
