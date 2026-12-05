"""Regression guard: the planted G2 corpus names entities the way the real lake does (G6-8).

Real ``mjcf_entities`` are read per EPISODE from the stored ``model.xml``
(``pipeline/_annotate/entities.py``): the target body ``object_<shape>`` (ADR-0021 D-3), the
surface ``table_top``, then the scenario environment bodies (``bin``, ``obstacle_<n>``, ...). The
router turns a shape word into an exact ``mjcf_entities`` filter on exactly these names (ADR-0021
D-11). The planted corpus once used ad-hoc names (``box``, ``franka``, ``arm``), so the D-11
filter excluded every planted document and the G2 scenarios failed; these tests keep the
fixture on the real convention and keep the routed entity filters selecting the planted hits.
"""

from __future__ import annotations

import re

import pytest

from robosearch.pipeline._annotate.config import load_annotator_config
from robosearch.sim.robot_descriptor import OBJECT_SHAPES
from tests.integration.contract_support import dims_of
from tests.integration.scenarios.oracle import passes_all
from tests.integration.scenarios.planted import (
    PlantedCorpus,
    build_planted_corpus,
    load_scenarios,
)
from tests.integration.scenarios.specs import LANGS, Lang

pytestmark = pytest.mark.integration

ENTITY_FIELD = "mjcf_entities"


@pytest.fixture(scope="module")
def corpus() -> PlantedCorpus:
    return build_planted_corpus(dims_of())


def test_every_planted_document_follows_the_real_entity_convention(corpus: PlantedCorpus) -> None:
    mjcf = load_annotator_config().mjcf
    objects = {f"{mjcf.object_body_prefix}{shape}" for shape in OBJECT_SHAPES}
    env = re.compile("|".join(f"(?:{p})" for p in mjcf.environment_body_patterns))
    for d in corpus.docs:
        entities = tuple(d.mjcf_entities)
        targets = [e for e in entities if e.startswith(mjcf.object_body_prefix)]
        assert len(targets) == 1 and targets[0] in objects, (d.segment_id, entities)
        assert entities[0] == targets[0], (d.segment_id, "the target body comes first")
        rest = entities[1:]
        surfaces = [e for e in rest if e in mjcf.surface_names]
        assert surfaces == list(rest[: len(surfaces)]), (d.segment_id, "surfaces follow")
        for name in rest[len(surfaces) :]:
            assert env.fullmatch(name), (d.segment_id, name, "not a real environment body")
        assert len(set(entities)) == len(entities), d.segment_id


def test_entities_are_per_episode_like_the_model_xml(corpus: PlantedCorpus) -> None:
    for ref, ep in corpus.episodes.items():
        per_segment = {tuple(corpus.by_id[s].mjcf_entities) for s in ep.segment_ids}
        assert len(per_segment) == 1, (ref, per_segment)


@pytest.mark.parametrize("lang", LANGS)
def test_routed_entity_filters_keep_every_planted_hit(corpus: PlantedCorpus, lang: Lang) -> None:
    from robosearch.search.query_router import route

    n_entity_filters = 0
    for s in load_scenarios().values():
        if s.kind != "retrieval":
            continue
        plan = route(s.queries[lang])
        entity_filters = [f for f in plan.hard_filters if f.field == ENTITY_FIELD]
        n_entity_filters += len(entity_filters)
        for hit in corpus.resolve_all([r for h in s.hits for r in h.refs]):
            assert passes_all(corpus.by_id[hit], entity_filters), (s.id, lang, hit)
    assert n_entity_filters >= 2, "the S1 box and S4 cylinder queries must route to D-11 filters"
