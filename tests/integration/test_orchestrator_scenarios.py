"""The planted scenarios END-TO-END through ``SearchOrchestrator.search`` (P2-15, Gate G2).

``test_g2_scenarios.py`` checks single recall legs; this module checks what a USER gets: the real
router, query embedding, parallel recall on every discovered backend (reference and local; vespa
when it exists), RRF, hydration, the identity reranker, per-episode NMS and top-K.

Query embedding: the router emits ``embed_text`` (for Japanese queries the glossary-expanded text),
and the mock embedders are hashed bags of words, which would not place an EN and a JA query near
one planted concept. The doubles below therefore map each ROUTED ``embed_text`` of a scenario
query to the planted query vector the backend suite uses for that scenario, check and language
(``corpus.query_vector(field, concept, "<scenario>/<check>/<lang>")``); any other text falls back
to the plain hashed mock vector.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.index.base import IndexBackend, ManifestMismatchError
from robosearch.providers.base import EmbedRole
from robosearch.schemas import (
    IndexManifest,
    QueryVectorKey,
    RankingProfile,
    SegmentDocument,
    uri_from_local_path,
)
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse
from robosearch.search.query_router import route
from tests.integration.conftest import BackendSpec
from tests.integration.contract_support import dims_of, oracle_passes
from tests.integration.scenarios.corpus import PlantedCorpus
from tests.integration.scenarios.oracle import temporal_iou
from tests.integration.scenarios.planted import (
    assert_no_same_episode_overlap,
    build_planted_corpus,
    load_scenarios,
)
from tests.integration.scenarios.specs import LANGS, Lang
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    info_for,
    profiles_with,
    unify_models,
)

pytestmark = pytest.mark.integration

RETRIEVAL_SCENARIOS = tuple(s.id for s in load_scenarios().values() if s.kind == "retrieval")
TOP_K = 100
Vec = NDArray[np.float32]


# ------------------------------------------------------------------------------ query doubles
class PlantedText(AlignedText):
    """Mock text embedder with planted vectors for the routed texts of the scenarios."""

    def __init__(self, manifest: IndexManifest, planted: dict[str, Vec]) -> None:
        super().__init__(manifest)
        self._planted = planted

    def embed_texts(self, texts: Sequence[str], *, role: EmbedRole = "document") -> Vec:
        rows = super().embed_texts(texts, role=role)
        for i, text in enumerate(texts):
            if text in self._planted:
                rows[i] = self._planted[text]
        return rows


class PlantedImageText(AlignedImageText):
    def __init__(self, manifest: IndexManifest, planted: dict[str, Vec]) -> None:
        super().__init__(manifest)
        self._planted = planted

    def embed_texts(self, texts: Sequence[str], *, role: EmbedRole = "document") -> Vec:
        rows = super().embed_texts(texts, role=role)
        for i, text in enumerate(texts):
            if text in self._planted:
                rows[i] = self._planted[text]
        return rows


def _unit(vector: Sequence[float]) -> Vec:
    v = np.asarray(vector, dtype=np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def planted_query_texts(planted: PlantedCorpus) -> tuple[dict[str, Vec], dict[str, Vec]]:
    """(routed text -> text-space vector, routed text -> wrist-video-space vector)."""
    text: dict[str, Vec] = {}
    wrist: dict[str, Vec] = {}
    for scenario in load_scenarios().values():
        if scenario.kind != "retrieval":
            continue
        for lang in LANGS:
            plan = route(scenario.queries[lang])
            for q in plan.vector_queries:
                if q.embed_text is None:
                    continue
                for check in scenario.checks:
                    if check.concept is None:
                        continue
                    tag = f"{scenario.id}/{check.id}/{lang}"
                    if q.key is QueryVectorKey.text_to_text_emb and check.leg == (
                        "ann_text:text_to_text_emb"
                    ):
                        text[q.embed_text] = _unit(
                            planted.query_vector("text_emb", check.concept, tag)
                        )
                    if (
                        q.key is QueryVectorKey.text_to_video_wrist
                        and check.leg == "ann_video_wrist:text_to_video_wrist"
                        and check.id == "wrist_video"
                    ):
                        wrist[q.embed_text] = _unit(
                            planted.query_vector("video_emb_wrist", check.concept, tag)
                        )
    return text, wrist


# ------------------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def planted() -> PlantedCorpus:
    return build_planted_corpus(dims_of())


@pytest.fixture(scope="module")
def index_manifest(planted: PlantedCorpus) -> IndexManifest:
    """The planted manifest with one model per task (what one query-side embedder can match)."""
    return unify_models(planted.manifest)


@pytest.fixture(scope="module")
def planted_backend(
    backend_spec: BackendSpec,
    planted: PlantedCorpus,
    index_manifest: IndexManifest,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[IndexBackend]:
    path = tmp_path_factory.mktemp("orchestrator_index") / "idx"
    backend = backend_spec.factory(uri_from_local_path(path), index_manifest, create=True)
    report = backend.feed(planted.docs)
    assert report.n_failed == 0 and report.n_docs == len(planted.docs), report.errors
    yield backend
    backend.close()


@pytest.fixture(scope="module")
def orchestrator(
    planted_backend: IndexBackend, planted: PlantedCorpus, index_manifest: IndexManifest
) -> Iterator[SearchOrchestrator]:
    text, wrist = planted_query_texts(planted)
    with SearchOrchestrator(
        planted_backend,
        text_embedder=PlantedText(index_manifest, text),
        image_embedder=PlantedImageText(index_manifest, wrist),
    ) as orch:
        yield orch


def query(scenario_id: str, lang: Lang) -> str:
    return load_scenarios()[scenario_id].queries[lang]


def refs(planted: PlantedCorpus, response: SearchResponse) -> list[str]:
    return [planted.ref_of_id[c.segment_id] for c in response.candidates]


def assert_all_legs_ok(response: SearchResponse) -> None:
    bad = [d for d in response.legs if d.status == "failed"]
    assert not bad, bad


# ------------------------------------------------------------------------------ S1
@pytest.mark.parametrize("lang", LANGS)
def test_s1_japanese_and_english_queries_both_retrieve_the_planted_hit(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus, lang: Lang
) -> None:
    response = orchestrator.search(query("s1_heavy_box_drop", lang), top_k=TOP_K)
    assert_all_legs_ok(response)
    shown = refs(planted, response)
    assert "S01E01:002" in shown[:3], shown
    assert shown[0] == "S01E01:002"  # the only document passing six filters + events + words
    # single-fault twins carry the same payload and vector: only exact hard filters keep them out
    assert not [r for r in shown if r.split(":")[0] in {"S01E02", "S01E03", "S01E04", "S01E05"}]
    # scene_discovery text queries also run the text-to-video legs (B-30, profiles.yaml video_legs)
    assert {d.leg_id for d in response.legs if d.status == "ok"} == {
        "bm25f",
        "event_phrase",
        "ann_text:text_to_text_emb",
        "ann_video_wrist:text_to_video_wrist",
        "ann_video_third:text_to_video_third",
    }
    top = response.candidates[0]
    assert top.channel_hit_count >= 3 and top.rrf_score == pytest.approx(
        sum(1 / (60 + r) for r in top.channel_ranks.values())
    )


@pytest.mark.parametrize("lang", LANGS)
def test_s1_a_caller_plan_with_text_runs_the_same_legs_as_the_routed_query(
    orchestrator: SearchOrchestrator, lang: Lang
) -> None:
    """B-30 / invariant 6: text + ``plan`` (e.g. /v1/search) also gets the text-to-video legs."""
    text = query("s1_heavy_box_drop", lang)
    routed = orchestrator.search(text, top_k=TOP_K)
    given = orchestrator.search(text, plan=route(text), top_k=TOP_K)
    assert given.router is None and given.plan == routed.plan
    assert_all_legs_ok(given)
    assert {"ann_video_wrist:text_to_video_wrist", "ann_video_third:text_to_video_third"} <= {
        d.leg_id for d in given.legs if d.status == "ok"
    }
    assert set(given.context.query_vectors) == set(routed.context.query_vectors)
    assert _signature(given) == _signature(routed)


# ------------------------------------------------------------------------------ S2
@pytest.mark.parametrize("lang", LANGS)
def test_s2_default_profile_gates_events_the_reversed_twin_never_appears(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus, lang: Lang
) -> None:
    """sensor_anomaly_debug enables the event gate (profiles.yaml): order is a hard constraint."""
    response = orchestrator.search(query("s2_force_spike_then_slip", lang), top_k=TOP_K)
    shown = refs(planted, response)
    assert set(shown) == {"S02E01:002", "S02E02:002", "S02E03:002", "S02E07:002"}, shown
    for twin in ("S02E05:002", "S02E04:002", "S02E06:002"):  # reversed, slop+1, wrong axis
        assert twin not in shown


@pytest.mark.parametrize("lang", LANGS)
def test_s2_without_the_gate_the_reversed_twin_gets_no_event_vote_and_ranks_below_every_ordered_hit(
    planted_backend: IndexBackend,
    planted: PlantedCorpus,
    index_manifest: IndexManifest,
    lang: Lang,
) -> None:
    text, wrist = planted_query_texts(planted)
    with SearchOrchestrator(
        planted_backend,
        text_embedder=PlantedText(index_manifest, text),
        image_embedder=PlantedImageText(index_manifest, wrist),
        profiles=profiles_with(event_gate=False),
    ) as ungated:
        response = ungated.search(query("s2_force_spike_then_slip", lang), top_k=TOP_K)
    assert_all_legs_ok(response)
    by_ref = {planted.ref_of_id[c.segment_id]: c for c in response.candidates}
    ordered = ["S02E01:002", "S02E02:002", "S02E03:002", "S02E07:002"]
    for ref in ordered:
        assert "event_phrase" in by_ref[ref].channel_ranks
    for twin in ("S02E05:002", "S02E04:002", "S02E06:002"):  # reversed, slop+1, wrong axis
        if twin in by_ref:  # may surface through the words leg, never through the event leg
            assert "event_phrase" not in by_ref[twin].channel_ranks
    shown = refs(planted, response)
    assert shown[:4] == ordered or set(shown[:4]) == set(ordered)
    for twin in ("S02E05:002", "S02E04:002"):
        if twin in shown:
            assert all(shown.index(o) < shown.index(twin) for o in ordered)


@pytest.mark.parametrize("lang", LANGS)
def test_s2_with_the_event_gate_the_reversed_twin_never_appears(
    planted_backend: IndexBackend,
    planted: PlantedCorpus,
    index_manifest: IndexManifest,
    lang: Lang,
) -> None:
    text, wrist = planted_query_texts(planted)
    with SearchOrchestrator(
        planted_backend,
        text_embedder=PlantedText(index_manifest, text),
        image_embedder=PlantedImageText(index_manifest, wrist),
        profiles=profiles_with(event_gate=True),
    ) as gated:
        response = gated.search(query("s2_force_spike_then_slip", lang), top_k=TOP_K)
    shown = refs(planted, response)
    assert set(shown) == {"S02E01:002", "S02E02:002", "S02E03:002", "S02E07:002"}, shown
    assert "S02E05:002" not in shown


# ------------------------------------------------------------------------------ S3
@pytest.mark.parametrize("lang", LANGS)
def test_s3_parameter_filters_never_leak_out_of_range_documents(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus, lang: Lang
) -> None:
    response = orchestrator.search(query("s3_param_band", lang), top_k=TOP_K)
    assert response.ranking_profile is RankingProfile.sim_config_match
    in_band = {
        d.segment_id
        for d in planted.docs
        if 1.0 <= d.params.object_mass_kg <= 3.0 and 0.2 <= d.params.surface_friction <= 0.6
    }  # the independent oracle: a scan of the facts, boundary values inclusive
    assert in_band, "the oracle must not be vacuous"
    shown = set(response.displayed_ids)
    assert shown <= in_band
    # nothing in the band is lost except what NMS names (same-episode overlapping windows)
    nms = {s.segment_id for s in response.suppressed if s.reason == "nms_overlap"}
    assert shown | nms == in_band
    episodes = {planted.ref_of_id[i].split(":")[0] for i in shown}
    assert episodes == {"S03E01", "S03E02", "S03E03", "S03E04"}  # one ulp outside: E05..E08 absent


@pytest.mark.parametrize("scenario_id", RETRIEVAL_SCENARIOS)
@pytest.mark.parametrize("lang", LANGS)
def test_hard_filters_are_exact_end_to_end_for_every_scenario(
    orchestrator: SearchOrchestrator, scenario_id: str, lang: Lang
) -> None:
    response = orchestrator.search(query(scenario_id, lang), top_k=TOP_K)
    assert_all_legs_ok(response)
    filters = response.plan.hard_filters
    for cand in response.candidates:
        assert oracle_passes(cand.segment, filters), (cand.segment_id, filters)


# ------------------------------------------------------------------------------ S4
@pytest.mark.parametrize("lang", LANGS)
def test_s4_final_top_k_has_no_same_episode_pair_above_the_iou_threshold(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus, lang: Lang
) -> None:
    response = orchestrator.search(query("s4_nms_windows", lang), top_k=TOP_K)
    docs = [c.segment for c in response.candidates]
    # the routed shape filter (ADR-0021 D-11: mjcf_entities contains object_cylinder) pools
    # exactly the 14 S4 segments; each one is either shown or named by NMS (none silently lost).
    # NMS geometry keeps 6..7 of them (E01 >= 2 of 8 windows, E02 both, E03 one, E04 one).
    pool = set(planted.resolve_all(["S04E01:*", "S04E02:*", "S04E03:*", "S04E04:*"]))
    assert len(pool) == 14
    shown = set(response.displayed_ids)
    nms = {s.segment_id for s in response.suppressed if s.reason == "nms_overlap"}
    assert {d.segment_id for d in docs} <= pool and shown | nms == pool
    assert 6 <= len(docs) <= 7 and nms
    assert_no_same_episode_overlap(docs, 0.3)
    by_id = {c.segment_id: c.segment for c in response.candidates}
    by_id.update({d.segment_id: d for d in planted.docs})
    for s in response.suppressed:
        if s.reason != "nms_overlap":
            continue  # top-K cut (none here: TOP_K is not reached) is not NMS
        assert s.by_segment_id in shown and s.iou is not None and s.iou > 0.3
        a, b = by_id[s.segment_id], by_id[s.by_segment_id]
        assert a.episode_id == b.episode_id
        assert temporal_iou((a.start_sec, a.end_sec), (b.start_sec, b.end_sec)) == pytest.approx(
            s.iou
        )
    # boundary cases of the planted facts (docs/ scenarios.yaml S4)
    s4 = [planted.ref_of_id[i] for i in shown if planted.ref_of_id[i].startswith("S04")]
    assert {"S04E02:000", "S04E02:001"} <= set(s4)  # IoU exactly 0.3 is NOT above the threshold
    for episode in ("S04E03", "S04E04"):  # IoU 0.31 and 0.6: exactly one of the pair survives
        assert len([r for r in s4 if r.startswith(episode)]) == 1, (episode, s4)


# ------------------------------------------------------------------------------ S5, S7
@pytest.mark.parametrize("lang", LANGS)
def test_s5_robot_filter_removes_the_franka_twin_and_the_event_hit_leads(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus, lang: Lang
) -> None:
    response = orchestrator.search(query("s5_ur5e_collision", lang), top_k=TOP_K)
    shown = refs(planted, response)
    assert shown[0] == "S05E01:002"
    assert "S05E02:002" not in shown and not [r for r in shown if r.startswith("S05E02")]
    assert "event_phrase" in response.candidates[0].channel_ranks


@pytest.mark.parametrize("lang", LANGS)
def test_s7_video_legs_never_return_unrendered_segments(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus, lang: Lang
) -> None:
    response = orchestrator.search(query("s7_presence_flags", lang), top_k=TOP_K)
    assert_all_legs_ok(response)
    wrist_leg = "ann_video_wrist:text_to_video_wrist"
    with_video = [c for c in response.candidates if wrist_leg in c.channel_ranks]
    assert with_video, "the wrist leg must have returned the rendered episode"
    for cand in with_video:
        assert cand.segment.vectors.video_emb_wrist is not None and cand.has_video_emb
    ep = {planted.ref_of_id[c.segment_id].split(":")[0] for c in with_video}
    assert "S07E01" not in ep and "S07E02" in ep


# ------------------------------------------------------------------------------ similar
def test_similar_to_segment_on_the_planted_corpus(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus
) -> None:
    rendered = planted.id_of_ref["S07E02:000"]
    unrendered = planted.id_of_ref["S07E01:000"]
    for example_id, has_video in ((rendered, True), (unrendered, False)):
        response = orchestrator.similar_to_segment(example_id, top_k=TOP_K)
        assert_all_legs_ok(response)
        assert example_id not in response.displayed_ids
        assert len(response.candidates) > 0
        status = {d.leg_id: d.status for d in response.legs}
        assert status["ann_text:example_text_to_text_emb"] == "ok"
        wrist = status["ann_video_wrist:example_video_to_video_wrist"]
        assert wrist == ("ok" if has_video else "skipped")
        assert (QueryVectorKey.example_video_to_video_wrist in response.context.query_vectors) == (
            has_video
        )
        assert_no_same_episode_overlap([c.segment for c in response.candidates], 0.3)
        assert response.context.example_segment_id == example_id


# ------------------------------------------------------------------------------ manifest
def test_embedders_that_do_not_match_the_index_manifest_are_refused(
    planted_backend: IndexBackend, index_manifest: IndexManifest
) -> None:
    wrong_dims = info_for(index_manifest, "text_emb").model_copy(update={"dims": 12})
    with pytest.raises(ManifestMismatchError, match=r"text_emb: dims 16 \(index\) != 12"):
        SearchOrchestrator(planted_backend, text_embedder=AlignedText(info=wrong_dims))
    wrong_rev = info_for(index_manifest, "video_emb_wrist").model_copy(
        update={"revision": "another-checkpoint"}
    )
    with pytest.raises(ManifestMismatchError, match="video_emb_wrist: revision"):
        SearchOrchestrator(planted_backend, image_embedder=AlignedImageText(info=wrong_rev))


# ------------------------------------------------------------------------------ determinism
def _signature(response: SearchResponse) -> tuple[tuple[str, float, float], ...]:
    return tuple(
        (c.segment_id, c.rrf_score, s)
        for c, s in zip(response.candidates, response.scores, strict=True)
    )


@pytest.mark.parametrize(
    "scenario_id", ["s1_heavy_box_drop", "s4_nms_windows", "s7_presence_flags"]
)
def test_twenty_runs_give_identical_results(
    orchestrator: SearchOrchestrator, scenario_id: str
) -> None:
    text = query(scenario_id, "en")
    runs = {_signature(orchestrator.search(text, top_k=30)) for _ in range(20)}
    assert len(runs) == 1


def test_documents_are_plain_segment_documents(
    orchestrator: SearchOrchestrator, planted: PlantedCorpus
) -> None:
    response = orchestrator.search(query("s1_heavy_box_drop", "en"))
    top: SegmentDocument = response.candidates[0].segment
    assert top == planted.by_id[top.segment_id]  # hydrated exactly as fed
