"""The three contract-fixture plans (tests/fixtures/plans) are reproduced from their queries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from robosearch.schemas.channels import QueryVectorKey
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.search import ParsedSearchPlan
from robosearch.search._router.config import load_router_config
from robosearch.search.query_router import QueryRouter

from .gold_support import shape_entities, shape_rule_filter

# the "heavy" bound baked into tests/fixtures/plans/ja_numeric_filter_drop.json
FIXTURE_HEAVY_GTE = 1.5
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def _load(name: str) -> ParsedSearchPlan:
    return ParsedSearchPlan.model_validate_json((FIXTURES / "plans" / f"{name}.json").read_text())


def _queries() -> dict[str, str | None]:
    return cast("dict[str, str | None]", json.loads((FIXTURES / "plan_queries.json").read_text()))


def test_event_order_plan_is_reproduced_exactly(router: QueryRouter) -> None:
    query = _queries()["event_order_spike_then_slip"]
    assert query is not None
    assert router.route(query) == _load("event_order_spike_then_slip")


def test_ja_numeric_filter_plan_is_reproduced(router: QueryRouter) -> None:
    query = _queries()["ja_numeric_filter_drop"]
    assert query is not None
    expected, actual = _load("ja_numeric_filter_drop"), router.route(query)
    # The fixture (an L1 contract example, MANIFEST-pinned, written when "heavy" was mass >= 1.5 kg)
    # keeps its 1.5. The router's "heavy" band was since calibrated to the DR spec
    # (router.yaml qualifiers.heavy, P2-12f1), so the comparison substitutes the calibrated bound
    # for exactly the heavy-band filter and nothing else.
    heavy = load_router_config().qualifiers["heavy"]
    assert heavy.gte is not None and heavy.gte < FIXTURE_HEAVY_GTE
    calibrated = [
        f.model_copy(update={"gte": heavy.gte})
        if f.field == "params.object_mass_kg" and f.gte == FIXTURE_HEAVY_GTE
        else f
        for f in expected.hard_filters
    ]
    assert calibrated != list(expected.hard_filters)  # the substitution really happened
    # ADR-0021 D-11 shape rule: the query names a box, so its mjcf_entities filter is appended
    # (after every pre-Phase-6 filter); the MANIFEST-pinned fixture itself is not edited
    entities = shape_entities(query)
    assert entities == ("object_box",)
    calibrated.append(shape_rule_filter(entities))
    assert actual.hard_filters == tuple(calibrated)  # order included
    assert actual.soft_boosts == expected.soft_boosts
    assert actual.event_query == expected.event_query
    assert actual.ranking_profile is expected.ranking_profile
    assert actual.lexical_query == expected.lexical_query  # "drop box heavy low friction"
    # the fixture's embed_text is a hand-written English sentence ("a heavy box is dropped");
    # rules cannot paraphrase, so the router embeds the query itself plus its English terms
    assert [v.key for v in actual.vector_queries] == [v.key for v in expected.vector_queries]
    (vector,) = actual.vector_queries
    assert vector.embed_text is not None and query in vector.embed_text


def test_waveform_plan_is_reproduced_from_an_explicit_waveform(router: QueryRouter) -> None:
    assert _queries()["waveform_motif"] is None  # no text: the waveform is the query
    expected = _load("waveform_motif")
    raw = cast(
        "dict[str, Any]", json.loads((FIXTURES / "plans" / "waveform_motif.json").read_text())
    )
    plan, diag = router.route_with_diagnostics("", waveform=raw["ts_query_waveform"])
    assert plan == expected
    assert plan.ranking_profile is RankingProfile.sensor_anomaly_debug
    assert diag.safe_default  # nothing in the (empty) text; the waveform is attached as is


def test_router_never_embeds_it_only_requests_vectors(router: QueryRouter) -> None:
    plan = router.route("摩擦が0.3以下で重い箱を落としたシーン")
    assert all(v.vector is None and v.embed_text for v in plan.vector_queries)
    assert {v.key for v in plan.vector_queries} <= {
        QueryVectorKey.text_to_text_emb,
        QueryVectorKey.text_to_video_wrist,
        QueryVectorKey.text_to_video_third,
    }
