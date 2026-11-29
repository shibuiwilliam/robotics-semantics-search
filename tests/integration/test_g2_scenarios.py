"""Gate G2 scenario assertions on every discovered backend (orchestrator, Phase 2).

The planted scenarios (tests/integration/scenarios) hold known hits; this module runs each of
them against the real backend factories found by ``conftest`` (reference always, local when
``robosearch.index.local_backend`` exists). It covers the G2 checklist items that are about the
index and post-processing layers:

* parameter filters return 0 out-of-range documents (S3: boundary-exact and one-ulp-outside);
* event-proximity queries respect order (S2: reversed twin and slop+1 twin);
* no same-episode pair with IoU > 0.3 survives NMS (S4);
* an index-manifest mismatch is refused (S8);
* a known scenario is retrieved by BOTH a Japanese and an English query (S1; every scenario
  routes both queries through the real router first).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.schemas import uri_from_local_path
from tests.integration.conftest import BackendSpec
from tests.integration.contract_support import dims_of
from tests.integration.scenarios.corpus import PlantedCorpus
from tests.integration.scenarios.planted import (
    NORMATIVE,
    REFERENCE_BACKEND,
    assert_factory_refuses_mismatch,
    assert_scenario_on_backend,
    build_planted_corpus,
    load_scenarios,
)

pytestmark = pytest.mark.integration

SCENARIO_IDS = tuple(load_scenarios())


@pytest.fixture(scope="module")
def planted_corpus() -> PlantedCorpus:
    return build_planted_corpus(dims_of())


@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
def test_planted_scenario_on_backend(
    backend_spec: BackendSpec, planted_corpus: PlantedCorpus, scenario_id: str, tmp_path: Path
) -> None:
    semantics = REFERENCE_BACKEND if backend_spec.name == "reference" else NORMATIVE
    backend = backend_spec.factory(
        uri_from_local_path(tmp_path / "index"), planted_corpus.manifest, create=True
    )
    try:
        assert_scenario_on_backend(backend, scenario_id, corpus=planted_corpus, semantics=semantics)
    finally:
        backend.close()


def test_manifest_mismatch_is_refused(
    backend_spec: BackendSpec, planted_corpus: PlantedCorpus, tmp_path: Path
) -> None:
    assert_factory_refuses_mismatch(
        backend_spec.factory, uri_from_local_path(tmp_path / "mismatch"), planted_corpus
    )
