"""Self-check of the planted scenarios (backend independent, plus the REFERENCE backend).

Layers of evidence:

1. facts: the corpus validates, is deterministic, background is clean, vectors separate;
2. documentation: scenarios.yaml is complete and equals what the brute-force oracle derives from
   the facts alone (so a wrong expectation fails on either side);
3. routing: BOTH the EN and the JA query of every scenario route to a plan that targets it;
4. execution: every scenario passes on the reference backend (exact recall / check counts);
5. sensitivity: the oracle knobs flip expectations, and a set of fault-injecting backends is
   caught by ``assert_scenario_on_backend`` (the harness is not vacuous).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from robosearch.index.base import IndexBackend
from robosearch.schemas import (
    CandidatePayload,
    FeedReport,
    IndexManifest,
    RecallChannel,
    RecallRequest,
    ScoredId,
    SegmentDocument,
    uri_from_local_path,
)
from robosearch.search._router.config import load_router_config
from robosearch.search.postprocess import postprocess
from robosearch.search.query_router import route, route_with_diagnostics
from tests.integration.contract_support import (
    dims_of,
    oracle_cosines,
    oracle_event_match,
)
from tests.integration.reference_backend import ReferenceBackendFactory
from tests.integration.scenarios.corpus import CONCEPTS, concept_axis
from tests.integration.scenarios.episodes import HEAVY_MASS_GTE_KG
from tests.integration.scenarios.oracle import (
    NORMATIVE,
    REFERENCE_BACKEND,
    BackendSemantics,
    event_min_gap,
    passes_all,
    temporal_iou,
)
from tests.integration.scenarios.planted import (
    PlantedCorpus,
    ScenarioRun,
    assert_factory_refuses_mismatch,
    assert_no_same_episode_overlap,
    assert_scenario_on_backend,
    build_planted_corpus,
    expected_hits,
    get_scenario,
    intended_plan,
    load_scenarios,
    mismatched_manifests,
    plan_mismatches,
)
from tests.integration.scenarios.specs import LANGS, Lang

pytestmark = pytest.mark.integration

SCENARIO_IDS = sorted(load_scenarios())
CHECKS = [(s.id, c.id) for s in load_scenarios().values() for c in s.checks]
EXPECTED_RUNS: dict[str, tuple[int, int, int]] = {
    # scenario -> (plan checks, recall legs issued, checks); legs = checks x 2 languages
    "s1_heavy_box_drop": (2, 8, 4),
    "s2_force_spike_then_slip": (2, 12, 6),
    "s3_param_band": (2, 2, 1),
    "s4_nms_windows": (2, 4, 2),
    "s5_ur5e_collision": (2, 6, 3),
    "s6_clean_training_set": (2, 4, 2),
    "s7_presence_flags": (2, 12, 6),
    "s8_manifest_mismatch": (2, 0, 10),  # 8 refused manifests + the wrong-dims feed (+ accept)
}
JA = re.compile(r"[぀-ヿ㐀-鿿]")


@pytest.fixture(scope="module")
def corpus() -> PlantedCorpus:
    return build_planted_corpus(dims_of())


@pytest.fixture(scope="module")
def reference_backend(
    corpus: PlantedCorpus, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[IndexBackend]:
    location = uri_from_local_path(tmp_path_factory.mktemp("planted") / "idx")
    backend = ReferenceBackendFactory()(location, corpus.manifest, create=True)
    report = backend.feed(corpus.docs)
    assert (report.n_docs, report.n_failed) == (len(corpus.docs), 0)
    yield backend
    backend.close()


def _digest(c: PlantedCorpus) -> str:
    h = hashlib.sha256()
    for d in c.docs:
        h.update(d.model_dump_json().encode("utf-8"))
    return h.hexdigest()


# ------------------------------------------------------------------------------------ 1. facts
def test_corpus_shape_and_determinism(corpus: PlantedCorpus) -> None:
    assert len(corpus.episodes) == 40
    assert len(corpus.docs) == 394
    assert len({d.segment_id for d in corpus.docs}) == len(corpus.docs)
    again = build_planted_corpus(dims_of(), use_cache=False)
    assert again is not corpus and _digest(again) == _digest(corpus)
    assert {d.segment_type.value for d in corpus.docs} == {"sliding_2s", "event_phase"}
    # per episode: ids are ULIDs spelling the ref; segments of one episode share params
    for ref, ep in corpus.episodes.items():
        assert ep.episode_id.startswith("01JF5CEN" + ref)
        params = {corpus.by_id[s].params.model_dump_json() for s in ep.segment_ids}
        assert len(params) == 1


def test_every_document_validates_and_matches_the_manifest(corpus: PlantedCorpus) -> None:
    dims = {v.field: v.dims for v in corpus.manifest.vector_fields}
    assert dims == dict(dims_of()) and corpus.manifest.corpus_name == "planted"
    for d in corpus.docs:
        assert SegmentDocument.model_validate(d.model_dump()) == d
        assert d.auto_caption_en.isascii() and JA.search(d.auto_caption_ja), d.segment_id
        for name in type(d.vectors).model_fields:
            vec: list[float] | None = getattr(d.vectors, name)
            if vec is None:
                continue
            assert len(vec) == dims[name]
            f16 = np.asarray(vec, dtype=np.float16).astype(np.float64)
            assert list(f16) == vec, "vector is not on the float16 grid"
            assert abs(float(np.linalg.norm(f16)) - 1.0) < 2e-3
        if d.vectors.video_emb_wrist is None:
            assert d.uris.video_wrist_uri is None
    wrong = corpus.wrong_dims_doc
    assert len(wrong.vectors.text_emb) == dims["text_emb"] + 1


def test_dims_too_small_for_the_concept_axes_are_rejected() -> None:
    bad = dict(dims_of())
    bad["text_emb"] = len(CONCEPTS["text_emb"]) + 1
    with pytest.raises(ValueError, match="too small"):
        build_planted_corpus(bad)


def _query_words() -> set[str]:
    words: set[str] = set()
    for s in load_scenarios().values():
        words |= set((s.plan.lexical_query or "").lower().split())
        for terms in s.plan.lexical_contains.values():
            words |= {t.lower() for t in terms}
    return {w for w in words if w.isascii()}


def _stem_clash(a: str, b: str) -> bool:
    n = min(len(a), len(b))
    return n >= 3 and a[: n - 1] == b[: n - 1]


def test_background_is_clean(corpus: PlantedCorpus) -> None:
    query_words = _query_words()
    assert {"drop", "box", "heavy", "collision", "gripper", "spike", "slip"} <= query_words
    from tests.integration.scenarios.oracle import doc_words

    forbidden_events = {
        "FORCE_SPIKE_X", "FORCE_SPIKE_Y", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "OBJECT_DROP",
        "COLLISION_UNEXPECTED", "GRASP_LOSS",
    }  # fmt: skip
    background = [
        corpus.by_id[sid]
        for ep in corpus.episodes.values()
        if ep.scenario == "BG"
        for sid in ep.segment_ids
    ]
    assert len(background) > 100
    for d in background:
        words = doc_words(d)
        clash = {(w, q) for w in words for q in query_words if w == q or _stem_clash(w, q)}
        assert not clash, f"{d.segment_id}: background shares query words {clash}"
        assert not forbidden_events & set(d.event_sequence_tokens.split())
        assert not 1.0 <= d.params.object_mass_kg <= 3.0 and d.params.object_mass_kg < 5.1
        assert d.params.failure_mode.value in ("none", "timeout")
        if d.params.task_success:
            assert d.params.physics_stability_score <= 0.85
        for f in ("force", "slip", "torque", "ee_vel"):
            assert not set("defgh") & set(getattr(d, f"sax_tokens_{f}")), "SAX letter above c"
        assert d.segment_id not in corpus.concepts


def test_scenario_episodes_have_one_payload_segment_at_most(corpus: PlantedCorpus) -> None:
    for ref, ep in corpus.episodes.items():
        if ep.scenario in ("BG", "S3", "S4", "S6", "S7"):
            continue
        eventful = [s for s in ep.segment_ids if corpus.by_id[s].event_sequence_tokens]
        assert len(eventful) <= 1, ref


def test_concept_vectors_separate_hits_from_everything_else(corpus: PlantedCorpus) -> None:
    # every concept-tagged vector is near its axis; every concept-free vector is orthogonal to all
    for sid, tags in corpus.concepts.items():
        for field, concept in tags.items():
            vec = np.asarray(getattr(corpus.by_id[sid].vectors, field), dtype=np.float64)
            assert float(vec @ concept_axis(field, concept, corpus.dims[field])) > 0.9
    for d in corpus.docs:
        for field, concepts in CONCEPTS.items():
            if corpus.concepts.get(d.segment_id, {}).get(field) is not None:
                continue
            vec_or_none: list[float] | None = getattr(d.vectors, field)
            if vec_or_none is None:
                continue
            for c in concepts:
                cos = float(np.asarray(vec_or_none) @ concept_axis(field, c, corpus.dims[field]))
                assert abs(cos) < 0.05, (d.segment_id, field, c, cos)


def _ann_checks() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for scenario in load_scenarios().values():
        out.extend((scenario.id, c.id) for c in scenario.checks if c.leg.startswith("ann_"))
    return out


@pytest.mark.parametrize(("scenario_id", "check_id"), _ann_checks())
def test_query_vectors_of_both_languages_are_near_the_planted_concept(
    corpus: PlantedCorpus, scenario_id: str, check_id: str
) -> None:
    from robosearch.schemas import VECTOR_KEY_TARGET_FIELD, QueryVectorKey

    check = next(c for c in get_scenario(scenario_id).checks if c.id == check_id)
    assert check.concept is not None
    field = VECTOR_KEY_TARGET_FIELD[QueryVectorKey(check.leg.partition(":")[2])]
    tagged = corpus.concept_ids(field, check.concept)
    assert tagged
    vectors = {
        lang: corpus.query_vector(field, check.concept, f"{scenario_id}/{check_id}/{lang}")
        for lang in LANGS
    }
    en, ja = np.asarray(vectors["en"]), np.asarray(vectors["ja"])
    assert float(en @ ja / np.linalg.norm(en) / np.linalg.norm(ja)) > 0.9, "EN and JA not near"
    assert vectors["en"] != vectors["ja"], "the two languages must differ"
    for lang in LANGS:
        cos = oracle_cosines(corpus.docs, field, vectors[lang])
        inside = [v for sid, v in cos.items() if sid in tagged]
        outside = [v for sid, v in cos.items() if sid not in tagged]
        assert min(inside) > 0.85, (lang, min(inside))
        assert max(outside) < 0.5, (lang, max(outside))
        assert min(inside) - max(outside) > 0.4


# ------------------------------------------------------------------------------ 2. documentation
def test_yaml_is_complete() -> None:
    scenarios = load_scenarios()
    assert len(scenarios) == 8 and set(scenarios) == set(EXPECTED_RUNS)
    for s in scenarios.values():
        assert s.title and len(s.description) > 80
        assert set(s.queries) == set(LANGS) and all(s.queries[lang] for lang in LANGS)
        assert JA.search(s.queries["ja"]) and s.queries["en"].isascii()
        if s.kind == "manifest":
            assert len(s.mismatches) == 8 and not s.checks
            continue
        assert s.hits and s.hard_negatives and s.checks
        assert all(h.why for h in (*s.hits, *s.hard_negatives))
        assert all(c.why for c in s.checks)
        assert len({c.id for c in s.checks}) == len(s.checks)


def test_yaml_refs_resolve_and_negatives_are_exercised(corpus: PlantedCorpus) -> None:
    for s in load_scenarios().values():
        if s.kind == "manifest":
            continue
        hits = set(corpus.resolve_all([r for h in s.hits for r in h.refs]))
        negatives = set(corpus.resolve_all([r for n in s.hard_negatives for r in n.refs]))
        assert hits and negatives and not hits & negatives, s.id
        expected = {i for c in s.checks for i in corpus.resolve_all(c.expected)}
        guarded = {
            i for c in s.checks for i in corpus.resolve_all([*c.absent, *c.outranked, *c.expected])
        }
        assert hits <= expected, f"{s.id}: a headline hit is in no check's expected set"
        assert negatives <= guarded, f"{s.id}: hard negatives never asserted: {negatives - guarded}"
        for c in s.checks:
            overlap = set(corpus.resolve_all(c.expected)) & set(
                corpus.resolve_all([*c.absent, *c.outranked])
            )
            assert not overlap, f"{s.id}/{c.id}: expected and absent/outranked overlap"


@pytest.mark.parametrize(("scenario_id", "check_id"), CHECKS)
@pytest.mark.parametrize(
    "semantics", [NORMATIVE, REFERENCE_BACKEND], ids=["normative", "reference"]
)
def test_yaml_expectations_equal_the_brute_force_oracle(
    corpus: PlantedCorpus, scenario_id: str, check_id: str, semantics: BackendSemantics
) -> None:
    scenario = get_scenario(scenario_id)
    check = next(c for c in scenario.checks if c.id == check_id)
    exp = expected_hits(scenario_id, semantics, corpus=corpus)[check_id]
    listed = corpus.resolve_all(check.expected)
    if check.mode == "filtered":
        assert not listed and check.expected_count == len(exp.ids)
    else:
        assert len(set(listed)) == len(listed) and set(listed) == set(exp.ids), (
            f"{scenario_id}/{check_id}: YAML {sorted(corpus.ref_of_id[i] for i in listed)} != "
            f"oracle {sorted(corpus.ref_of_id[i] for i in exp.ids)}"
        )
        assert exp.ids, "an expectation must not be empty"
    if check.leg == "event_phrase" and semantics is NORMATIVE:
        assert list(listed) == list(exp.ids), "YAML must list event hits in rank order"
    assert not set(exp.ids) & (exp.absent | exp.outranked)


def _fault_group(field: str) -> str:
    # task_success=true implies failure_mode=none, so the outcome filters flip together
    return "outcome" if field in ("params.failure_mode", "params.task_success") else field


def test_s1_heavy_twin_sits_one_ulp_below_the_calibrated_router_band(
    corpus: PlantedCorpus,
) -> None:
    """The planted floor is the router's calibrated ``heavy`` band, not a copy that can drift."""
    heavy = load_router_config().qualifiers["heavy"]
    assert heavy.gte == HEAVY_MASS_GTE_KG
    hit = corpus.by_id[corpus.id_of_ref["S01E01:002"]].params.object_mass_kg
    twin = corpus.by_id[corpus.id_of_ref["S01E03:002"]].params.object_mass_kg
    assert hit >= HEAVY_MASS_GTE_KG
    assert twin == math.nextafter(HEAVY_MASS_GTE_KG, 0.0) < HEAVY_MASS_GTE_KG


def test_single_fault_negatives_break_exactly_one_condition(corpus: PlantedCorpus) -> None:
    scenario = get_scenario("s1_heavy_box_drop")
    check = next(c for c in scenario.checks if c.single_fault)
    plan = intended_plan(scenario, check.patch)
    assert len(plan.hard_filters) == 6  # five parameter filters + the D-11 object_box filter
    assert [f.eq for f in plan.hard_filters if f.field == "mjcf_entities"] == ["object_box"]
    faults: dict[str, set[str]] = {}
    for ref in ("S01E01", "S01E02", "S01E03", "S01E04", "S01E05"):
        doc = corpus.by_id[corpus.id_of_ref[f"{ref}:002"]]
        faults[ref] = {_fault_group(f.field) for f in plan.hard_filters if not passes_all(doc, [f])}
    assert faults == {
        "S01E01": set(),
        "S01E02": {"params.surface_friction"},
        "S01E03": {"params.object_mass_kg"},
        "S01E04": {"params.robot_model"},
        "S01E05": {"outcome"},
    }
    # the payload content (events, captions, vector) is identical across the twins
    hit = corpus.by_id[corpus.id_of_ref["S01E01:002"]]
    for ref in ("S01E02", "S01E03", "S01E05"):
        twin = corpus.by_id[corpus.id_of_ref[f"{ref}:002"]]
        assert (twin.event_sequence_tokens, twin.auto_caption_en, twin.auto_caption_ja) == (
            hit.event_sequence_tokens,
            hit.auto_caption_en,
            hit.auto_caption_ja,
        )
        assert corpus.concepts[twin.segment_id] == corpus.concepts[hit.segment_id]
    assert corpus.concepts[hit.segment_id] == {"text_emb": "heavy_box_drop"}


def test_boundary_values_are_exact(corpus: PlantedCorpus) -> None:
    mass = {r: corpus.by_id[corpus.id_of_ref[f"{r}:000"]].params for r in ("S03E01", "S03E02")}
    assert mass["S03E01"].object_mass_kg == 1.0 and mass["S03E02"].object_mass_kg == 3.0
    for ref, field, bound, sign in (
        ("S03E05", "object_mass_kg", 1.0, -1),
        ("S03E06", "object_mass_kg", 3.0, +1),
        ("S03E07", "surface_friction", 0.2, -1),
        ("S03E08", "surface_friction", 0.6, +1),
    ):
        value: float = getattr(corpus.by_id[corpus.id_of_ref[f"{ref}:000"]].params, field)
        assert value == np.nextafter(bound, bound + sign) and value != bound
    stab = corpus.by_id[corpus.id_of_ref["S06E01:000"]].params.physics_stability_score
    assert stab == 0.9
    below = corpus.by_id[corpus.id_of_ref["S06E05:000"]].params.physics_stability_score
    assert below < 0.9 and below == np.nextafter(0.9, 0.0)


# ------------------------------------------------------------------------------ 3. routing
@pytest.mark.parametrize("lang", LANGS)
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
def test_both_queries_route_to_a_plan_that_targets_the_scenario(
    scenario_id: str, lang: Lang
) -> None:
    scenario = get_scenario(scenario_id)
    plan, diag = route_with_diagnostics(scenario.queries[lang])
    assert not diag.safe_default and not diag.used_fallback
    assert plan_mismatches(plan, scenario.plan, lang) == []
    assert route(scenario.queries[lang]) == plan


def test_routing_check_is_not_vacuous() -> None:
    s1 = get_scenario("s1_heavy_box_drop")
    other = route(get_scenario("s5_ur5e_collision").queries["en"])
    assert plan_mismatches(other, s1.plan, "en")
    assert plan_mismatches(route("friction below 0.5"), s1.plan, "en")


# ------------------------------------------------------------------------------ oracle checks
EVENT_QUERIES = [
    ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"),
    ("TANGENTIAL_SLIP", "FORCE_SPIKE_Z"),
    ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "OBJECT_DROP"),
    ("OBJECT_DROP",),
    ("CONTACT_START", "CONTACT_END"),
    ("GRASP_ACQUIRED", "CONTACT_END", "JOINT_LIMIT_HIT"),
]


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("max_gap", [0, 1, 2, 3])
def test_event_oracle_agrees_with_the_contract_suite_oracle(
    corpus: PlantedCorpus, max_gap: int, ordered: bool
) -> None:
    n_match = 0
    for query in EVENT_QUERIES:
        for d in corpus.docs:
            tokens = d.event_sequence_tokens.split()
            mine = event_min_gap(tokens, query, max_gap, ordered=ordered)
            theirs = oracle_event_match(tokens, query, max_gap, ordered=ordered)
            assert (mine is not None) == theirs, (d.segment_id, query)
            n_match += theirs
    assert n_match > 5


def test_oracle_knobs_flip_expectations(corpus: PlantedCorpus) -> None:
    def ids(sid: str, check: str, sem: BackendSemantics) -> list[str]:
        return [corpus.ref_of_id[i] for i in expected_hits(sid, sem, corpus=corpus)[check].ids]

    s2 = "s2_force_spike_then_slip"
    assert ids(s2, "three_token_chain", NORMATIVE) == ["S02E07:002"]
    assert ids(s2, "three_token_chain", BackendSemantics(event_gap="total_budget")) == []
    assert ids(s2, "unordered", NORMATIVE)[:2] == ["S02E01:002", "S02E05:002"]
    assert ids(s2, "unordered", REFERENCE_BACKEND) == [
        "S02E01:002", "S02E02:002", "S02E03:002", "S02E05:002", "S02E07:002",
    ]  # fmt: skip
    s4 = "s4_nms_windows"
    base = ids(s4, "nms_after_recall", NORMATIVE)
    assert "S04E02:001" in base and "S04E03:001" not in base
    assert "S04E02:001" not in ids(
        s4, "nms_after_recall", BackendSemantics(nms_suppress_on_equal=True)
    )
    tight = ids(s4, "nms_after_recall", BackendSemantics(nms_iou_threshold=0.1))
    assert "S04E01:000" not in tight and "S04E01:006" not in tight
    loose = expected_hits(s4, BackendSemantics(), corpus=corpus)["lexical_members"]
    assert loose.allowed is not None
    relaxed = expected_hits(s4, BackendSemantics(strict_lexical_membership=False), corpus=corpus)
    assert relaxed["lexical_members"].allowed is None


def test_expected_hits_does_not_touch_a_backend_or_the_router() -> None:
    # pure function of (corpus, YAML): identical results with the router replaced by garbage
    import tests.integration.scenarios.oracle as oracle

    assert not hasattr(oracle, "route") and not hasattr(oracle, "IndexBackend")
    a = expected_hits("s3_param_band")
    b = expected_hits("s3_param_band")
    assert a == b and len(a["band"].ids) == 8


# ------------------------------------------------------------------------------ nms facts
def _iou(c: PlantedCorpus, a: str, b: str) -> float:
    da, db = c.by_id[c.id_of_ref[a]], c.by_id[c.id_of_ref[b]]
    return temporal_iou((da.start_sec, da.end_sec), (db.start_sec, db.end_sec))


def test_nms_geometry_is_as_documented(corpus: PlantedCorpus) -> None:
    assert _iou(corpus, "S04E02:000", "S04E02:001") == 0.3  # exactly at the threshold
    assert 0.3 < _iou(corpus, "S04E03:000", "S04E03:001") < 0.32
    assert _iou(corpus, "S04E01:003", "S04E01:002") == pytest.approx(0.6)
    assert _iou(corpus, "S04E01:003", "S04E01:005") == pytest.approx(1 / 3)
    assert _iou(corpus, "S04E01:003", "S04E01:000") == pytest.approx(1 / 7)
    assert _iou(corpus, "S04E01:003", "S04E04:001") == 1.0  # identical window, other episode
    assert corpus.by_id[corpus.id_of_ref["S04E01:003"]].episode_id != (
        corpus.by_id[corpus.id_of_ref["S04E04:001"]].episode_id
    )


def test_nms_is_not_vacuous_and_the_final_list_has_no_overlap(
    corpus: PlantedCorpus, reference_backend: IndexBackend
) -> None:
    scenario = get_scenario("s4_nms_windows")
    check = scenario.checks[0]
    plan = intended_plan(scenario, check.patch)
    raw = reference_backend.recall(
        RecallRequest(channel=RecallChannel.param_only, k=100, plan=plan)
    )
    raw_docs = reference_backend.fetch([s.segment_id for s in raw])
    with pytest.raises(AssertionError, match="IoU"):
        assert_no_same_episode_overlap(raw_docs)  # raw recall contains the near-duplicates
    payloads = [
        CandidatePayload(
            segment=d, channel_scores={"param_only": s.score}, channel_ranks={"param_only": r}
        )
        for r, (d, s) in enumerate(zip(raw_docs, raw, strict=True), start=1)
    ]
    for k in (1, 3, 5, 7, 20):
        shown = [c.segment for c in postprocess(payloads, k=k)]
        assert len(shown) == min(k, 7)
        assert_no_same_episode_overlap(shown)


# ------------------------------------------------------------------------------ 4. execution
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
def test_scenario_passes_on_the_reference_backend(
    reference_backend: IndexBackend, corpus: PlantedCorpus, scenario_id: str
) -> None:
    run = assert_scenario_on_backend(
        reference_backend, scenario_id, corpus=corpus, semantics=REFERENCE_BACKEND
    )
    assert run == ScenarioRun(scenario_id, *EXPECTED_RUNS[scenario_id])


def test_totals_of_the_reference_run() -> None:
    assert sum(r[1] for r in EXPECTED_RUNS.values()) == 48
    assert sum(r[2] for r in EXPECTED_RUNS.values()) == 34


def test_reference_backend_flat_event_scores_differ_from_the_normative_reading(
    reference_backend: IndexBackend, corpus: PlantedCorpus
) -> None:
    """The reference scores every event match 1.0 (A1 says 1/(1+gap)): the normative run fails on
    it, which proves the score and order assertions bite (the local backend must pass them)."""
    with pytest.raises(AssertionError, match=r"ordered_gap2|unordered|gap3"):
        assert_scenario_on_backend(
            reference_backend, "s2_force_spike_then_slip", corpus=corpus, semantics=NORMATIVE
        )


def test_presence_flags_of_the_unrendered_and_robot_less_segments(
    reference_backend: IndexBackend, corpus: PlantedCorpus
) -> None:
    unrendered = [corpus.by_id[i] for i in corpus.resolve("S07E01:*")]
    rendered = [corpus.by_id[i] for i in corpus.resolve("S07E02:*")]
    fetched = {
        d.segment_id: d
        for d in reference_backend.fetch(corpus.resolve("S07E01:*") + corpus.resolve("S07E02:*"))
    }
    for d in unrendered:
        c = CandidatePayload(segment=fetched[d.segment_id])
        assert (c.has_video_emb, c.has_robot_emb, c.has_dtw) == (False, True, False)
        assert d.vectors.video_emb_wrist is None and d.uris.video_wrist_uri is None
        assert d.uris.video_third_person_uri is None
    for d in rendered:
        c = CandidatePayload(segment=fetched[d.segment_id])
        assert (c.has_video_emb, c.has_robot_emb, c.has_dtw) == (True, False, False)
        assert d.uris.video_wrist_uri is not None and d.vectors.motion_sensor_emb_robot is None


def test_factory_refuses_every_mismatched_manifest(corpus: PlantedCorpus, tmp_path: Path) -> None:
    assert len(mismatched_manifests(corpus.manifest)) == 8
    assert_factory_refuses_mismatch(
        ReferenceBackendFactory(), uri_from_local_path(tmp_path / "mm"), corpus
    )


# ------------------------------------------------------------------------------ 5. fault injection
Mutate = Callable[[RecallRequest], RecallRequest]
Post = Callable[[RecallRequest, list[ScoredId]], list[ScoredId]]


class _Faulty:
    """Delegating ``IndexBackend`` applying ``mutate`` to every request and ``post`` to every
    result of ``recall`` (everything else is passed through)."""

    def __init__(
        self, inner: IndexBackend, mutate: Mutate | None = None, post: Post | None = None
    ) -> None:
        self._inner = inner
        self._mutate = mutate
        self._post = post

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        req = request if self._mutate is None else self._mutate(request)
        out = self._inner.recall(req)
        return out if self._post is None else self._post(request, out)

    def feed(self, docs: Iterable[SegmentDocument]) -> FeedReport:
        return self._inner.feed(docs)

    def fetch(self, segment_ids: Sequence[str]) -> list[SegmentDocument]:
        return self._inner.fetch(segment_ids)

    def delete(self, segment_ids: Sequence[str]) -> int:
        return self._inner.delete(segment_ids)

    def delete_episode(self, episode_id: str) -> int:
        return self._inner.delete_episode(episode_id)

    def manifest(self) -> IndexManifest:
        return self._inner.manifest()

    def count(self) -> int:
        return self._inner.count()

    def close(self) -> None:
        return None


def _no_filters(r: RecallRequest) -> RecallRequest:
    return r.model_copy(update={"plan": r.plan.model_copy(update={"hard_filters": ()})})


def _unordered(r: RecallRequest) -> RecallRequest:
    q = r.plan.event_query
    if r.channel is not RecallChannel.event_phrase or q is None:
        return r
    plan = r.plan.model_copy(update={"event_query": q.model_copy(update={"ordered": False})})
    return r.model_copy(update={"plan": plan})


def _gap_plus_one(r: RecallRequest) -> RecallRequest:
    q = r.plan.event_query
    if r.channel is not RecallChannel.event_phrase or q is None:
        return r
    plan = r.plan.model_copy(
        update={"event_query": q.model_copy(update={"max_gap": q.max_gap + 1})}
    )
    return r.model_copy(update={"plan": plan})


def _descending_ties(_: RecallRequest, out: list[ScoredId]) -> list[ScoredId]:
    return sorted(out, key=lambda s: s.segment_id, reverse=True)


def _truncate(_: RecallRequest, out: list[ScoredId]) -> list[ScoredId]:
    return out[:-1]


def _drop_boundary(r: RecallRequest, out: list[ScoredId]) -> list[ScoredId]:
    # an exclusive lower bound: drops documents sitting exactly on a gte bound
    gte = [f for f in r.plan.hard_filters if f.gte is not None]
    if not gte:
        return out
    return [s for s in out if not s.segment_id.startswith("01JF5CENS03E01")]


FAULTS: list[tuple[str, str, Mutate | None, Post | None]] = [
    ("no_hard_filters", "s1_heavy_box_drop", _no_filters, None),
    ("no_hard_filters_band", "s3_param_band", _no_filters, None),
    ("event_order_ignored", "s2_force_spike_then_slip", _unordered, None),
    ("event_gap_plus_one", "s2_force_spike_then_slip", _gap_plus_one, None),
    ("ties_by_descending_id", "s3_param_band", None, _descending_ties),
    ("drops_last_hit", "s5_ur5e_collision", None, _truncate),
    ("exclusive_lower_bound", "s3_param_band", None, _drop_boundary),
]


@pytest.mark.parametrize(
    ("name", "scenario_id", "mutate", "post"), FAULTS, ids=[f[0] for f in FAULTS]
)
def test_fault_injecting_backends_are_caught(
    reference_backend: IndexBackend,
    corpus: PlantedCorpus,
    name: str,
    scenario_id: str,
    mutate: Mutate | None,
    post: Post | None,
) -> None:
    faulty = _Faulty(reference_backend, mutate, post)
    with pytest.raises(AssertionError):
        assert_scenario_on_backend(faulty, scenario_id, corpus=corpus, semantics=REFERENCE_BACKEND)
    # sanity: the same wrapper without a fault passes
    clean = _Faulty(reference_backend)
    assert_scenario_on_backend(clean, scenario_id, corpus=corpus, semantics=REFERENCE_BACKEND)
