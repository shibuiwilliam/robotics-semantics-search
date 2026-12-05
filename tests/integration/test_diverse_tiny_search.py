"""``bench-diverse-tiny`` end to end with mock providers (ADR-0021 D-7, D-8 to D-11; task P6-F1).

The corpus is built with the production ``build_corpus`` (Pass 1 + Pass 2, 30 episodes, 3
rendered) into a temporary data dir, annotated (``annotate_run``, template captions) and indexed
(``index_run``) into the real ``LocalIndexBackend`` with MOCK embedders (no model is loaded or
downloaded); searches go through the real router and ``SearchOrchestrator`` (identity reranker,
no DTW). Checked:

* annotate and index cover every episode; video vectors exist exactly for the rendered episodes;
* every document's ``mjcf_entities`` names its one target ``object_<shape>`` and the scenario's
  environment parts; the template captions carry the scenario vocabulary of D-11 (task, shape,
  material, style, parts; EN and JA);
* the ``mjcf_entities`` filter (D-8) is exact on the backend (``eq``, ``in``, AND, an absent entity)
  and through the orchestrator;
* every example query (EN and JA) of the six presets (D-10) returns hits that satisfy the effective
  hard filters (preset, profile and router) and the preset's per-episode cap; an empty result is
  allowed only for the queries in :data:`EXPECTED_EMPTY`, whose reason is verified;
* ``similar_request`` with keep / vary on the member-0 seed of every family (G6-4 probes):
  keep-equal, vary-different, never the seed segment or its episode, another family member found,
  deterministic; ``outcome=opposite`` and the ``device_recall`` preset hold their relations.

Markers: ``integration`` + ``sim`` + ``models``. ``models`` is the marker the repository uses to
keep heavy real-data tests out of the default run (``tests/ranking_eval``,
``tests/unit/pipeline/test_indexer_real_lake.py``); this test loads NO model (mock providers) but
builds and renders a corpus (about 1 min), so it is deselected by default. Run it under the heavy
lock::

    uv run --no-sync python scripts/heavy_lock.py --label p6-f1 -- env OMP_NUM_THREADS=1 \\
        ROBOSEARCH_WORKERS=4 uv run --no-sync pytest -q -s -p no:cacheprovider \\
        -m "integration and sim" tests/integration/test_diverse_tiny_search.py
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Final

import pytest

from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline.annotator import AnnotateReport, annotate_run
from robosearch.pipeline.indexer import IndexReport, index_run
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas import (
    FRICTION_BIN_EDGES,
    MASS_BIN_EDGES_KG,
    IndexManifest,
    ParsedSearchPlan,
    QueryVectorKey,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    SearchRequest,
    SegmentDocument,
    object_entity,
    uri_from_local_path,
    value_bin,
)
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse
from robosearch.search.usecases import UnknownUseCaseError, default_usecases
from robosearch.storage.annotation_store import AnnotationStore
from tests.integration.contract_support import oracle_passes
from tests.sim_smoke.test_diverse_tiny import CORPUS, N_EPISODES, DiverseTiny, build_diverse_tiny

pytestmark = [
    pytest.mark.integration,
    pytest.mark.sim,
    pytest.mark.models,
    pytest.mark.timeout(900),
]

INDEX: Final[str] = CORPUS
TEXT_DIMS: Final[int] = 48
VIDEO_DIMS: Final[int] = 64
TS_DIMS: Final[int] = 80

TASK_WORDS: Final[dict[str, tuple[str, str]]] = {
    "pick_and_place": ("pick-and-place", "ピック\uff06プレース"),
    "lift_and_hold_with_disturbance": (
        "lift-and-hold with disturbance",
        "外乱付きリフト\uff06ホールド",
    ),
    "cluttered_pick": ("pick from a cluttered table", "散らかったテーブルからのピック"),
    "bin_place": ("bin placement", "ビンへの配置"),
    "shelf_place": ("shelf placement", "棚への配置"),
    "stack": ("stacking", "積み上げ"),
    "push_slide": ("push-and-slide", "押し滑らせ"),
}
"""Caption task phrases (EN, JA): D-11 for the five new tasks, the existing ones for the others."""

SHAPE_WORDS: Final[dict[str, tuple[str, str]]] = {
    "object_box": ("box", "箱"),
    "object_cylinder": ("cylinder", "円柱"),
    "object_sphere": ("sphere", "球"),
    "object_capsule": ("capsule", "カプセル"),
    "object_ellipsoid": ("ellipsoid", "楕円体"),
}
MATERIAL_WORDS: Final[dict[str, tuple[str, str]]] = {
    "wood": ("wooden", "木製"),
    "plastic": ("plastic", "プラスチック製"),
    "metal": ("metal", "金属製"),
    "rubber": ("rubber", "ゴム製"),
}
STYLE_WORDS: Final[dict[str, tuple[str, str]]] = {
    "cautious": ("with a cautious controller", "慎重な制御で"),
    "aggressive": ("with an aggressive controller", "攻撃的な制御で"),
}
PART_WORDS: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "bin_place": (("bin", "ビン"),),
    "shelf_place": (("shelf", "棚"),),
    "cluttered_pick": (("obstacle", "障害物"), ("other objects on the table", "他の物体が")),
    "stack": (("on a stack of", "個の箱の上"),),
}
ENV_PARTS: Final[dict[str, tuple[str, ...]]] = {
    "bin_place": ("bin",),
    "shelf_place": ("shelf_board",),
    "stack": ("stack_base_1",),
    "cluttered_pick": ("obstacle_1", "distractor_1", "distractor_2"),
}

EXPECTED_EMPTY: Final[dict[str, str]] = {
    "failed shelf placements": "filter_only_rendered",
    "棚への配置に失敗したケース": "filter_only_rendered",
    "collisions on a cluttered table": "no_match",
    "散らかったテーブルでの衝突": "no_match",
    "placing a capsule into a bin": "no_match",
    "カプセルをビンに入れる": "no_match",
}
"""Preset example queries allowed to return nothing on the 30-episode corpus, with the reason:

* ``no_match``: no indexed document satisfies the effective hard filters (the tiny corpus has no
  cluttered-pick collision and no capsule in a bin);
* ``filter_only_rendered``: the router consumes every word into filters (``task_type``,
  ``task_success``), so the plan has no lexical query and no ``text_to_text_emb`` vector; only the
  text-to-video legs run (``scene_discovery``), and no RENDERED document satisfies the filters.
"""

PRESET_QUERIES: Final[tuple[tuple[str, str], ...]] = tuple(
    (preset.name, text)
    for preset in default_usecases()
    for example in preset.example_queries
    for text in (example.en, example.ja)
)

FAMILY_PROBES: Final[dict[str, tuple[tuple[str, ...], tuple[str, ...]]]] = {
    "robot_model": (("task_type", "object"), ("robot_model",)),
    "surface_friction": (("robot_model", "task_type", "object"), ("friction_bin",)),
    "object_mass_kg": (("robot_model", "task_type"), ("mass_bin",)),
    "target_object": (("robot_model", "task_type"), ("object",)),
    "controller_style": (("robot_model", "task_type", "object"), ()),
}
"""Family axis -> (keep, vary) of the G6-4 probe of that family kind."""


@dataclass(frozen=True)
class Searchable:
    tiny: DiverseTiny
    annotate: AnnotateReport
    index: IndexReport
    backend: IndexBackend
    orchestrator: SearchOrchestrator
    docs: dict[str, SegmentDocument]
    text: MockTextEmbedder

    def episode_docs(self, episode_id: str) -> list[SegmentDocument]:
        return [d for d in self.docs.values() if d.episode_id == episode_id]


@pytest.fixture(scope="module")
def searchable(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Searchable]:
    tiny = build_diverse_tiny(tmp_path_factory.mktemp("diverse_tiny_search"))
    settings = tiny.settings
    text = MockTextEmbedder(TEXT_DIMS)
    image = MockImageTextEmbedder(VIDEO_DIMS)
    ts = MockTSEmbedder(TS_DIMS)
    annotated = annotate_run(CORPUS, settings=settings)
    report = index_run(
        CORPUS,
        index_name=INDEX,
        settings=settings,
        providers={"text_embed": text, "ts_embed": ts, "video_embed": image},
    )
    path = settings.index_dir / INDEX
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), manifest, create=False)
    try:
        store = AnnotationStore(tiny.paths)
        ids: list[str] = []
        for rec in tiny.records:
            annotation = store.read(rec.episode_id)
            assert annotation is not None, rec.episode_id
            ids.extend(s.segment_id for s in annotation.segments)
        docs = {d.segment_id: d for d in backend.fetch(sorted(ids))}
        with SearchOrchestrator(
            backend, text_embedder=text, image_embedder=image, ts_embedder=ts
        ) as orchestrator:
            yield Searchable(tiny, annotated, report, backend, orchestrator, docs, text)
    finally:
        backend.close()
        for provider in (text, image, ts):
            provider.close()


def _axis(doc: SegmentDocument, axis: str) -> object:
    """A seed / hit value of a variation axis, computed from the document (ADR-0021 D-9)."""
    p = doc.params
    values: dict[str, object] = {
        "robot_model": p.robot_model,
        "task_type": p.task_type,
        "object": object_entity(doc.mjcf_entities),
        "task_success": p.task_success,
        "friction_bin": value_bin(p.surface_friction, FRICTION_BIN_EDGES),
        "mass_bin": value_bin(p.object_mass_kg, MASS_BIN_EDGES_KG),
    }
    return values[axis]


def _hits(response: SearchResponse) -> list[SegmentDocument]:
    return [c.segment for c in response.candidates]


def _entity_filter(*, eq: str | None = None, any_of: Sequence[str] = ()) -> RangeFilter:
    if eq is not None:
        return RangeFilter.model_validate({"field": "mjcf_entities", "eq": eq})
    return RangeFilter.model_validate({"field": "mjcf_entities", "in": list(any_of)})


def _recall_ids(s: Searchable, filters: Sequence[RangeFilter]) -> set[str]:
    vector = s.text.embed_texts(["pick up the object"], role="query")[0]
    hits = s.backend.recall(
        RecallRequest(
            channel=RecallChannel.ann_text,
            k=1000,
            plan=ParsedSearchPlan(hard_filters=tuple(filters)),
            vector_key=QueryVectorKey.text_to_text_emb,
            vector=tuple(float(x) for x in vector),
        )
    )
    return {h.segment_id for h in hits}


def _seed(s: Searchable, axis: str) -> SegmentDocument:
    """The ``sliding_2s`` segment at 2.0 s of member 0 of the family on ``axis`` (G6-4)."""
    members = [
        r
        for r in s.tiny.records
        if r.controller_params.get("variation_axis") == axis
        and r.controller_params.get("variation_member") == 0
    ]
    assert len(members) == 1, (axis, [m.episode_id for m in members])
    seeds = [
        d
        for d in s.episode_docs(members[0].episode_id)
        if d.segment_type.value == "sliding_2s" and d.start_sec == 2.0
    ]
    assert len(seeds) == 1, axis
    return seeds[0]


# ------------------------------------------------------------------------------- annotate + index
def test_annotate_and_index_cover_every_episode(searchable: Searchable) -> None:
    s = searchable
    print(
        f"\nannotate {s.annotate.segments_total} segments; index {s.index.docs_in_index} docs, "
        f"{s.index.vector_fields}"
    )
    assert s.annotate.ok and s.annotate.episodes_total == N_EPISODES
    assert s.annotate.annotated == N_EPISODES and not s.annotate.skipped
    assert s.index.ok and s.index.rejected == 0 and not s.index.failed
    assert s.index.docs_in_index == s.annotate.segments_total == len(s.docs) == s.backend.count()
    assert {d.episode_id for d in s.docs.values()} == {r.episode_id for r in s.tiny.records}
    rendered = {r.episode_id for r in s.tiny.records if r.rendered}
    assert len(rendered) == 3
    for d in s.docs.values():
        has_video = d.vectors.video_emb_wrist is not None
        assert has_video == (d.episode_id in rendered), d.segment_id


def test_documents_name_the_target_and_the_environment_parts(searchable: Searchable) -> None:
    s = searchable
    problems: list[str] = []
    by_id = s.tiny.by_id()
    for d in s.docs.values():
        rec = by_id[d.episode_id]
        entities = set(d.mjcf_entities)
        objects = sorted(e for e in entities if e.startswith("object_"))
        if objects != [f"object_{rec.controller_params['target_object']}"]:
            problems.append(f"{d.segment_id}: objects {objects}")
        if not set(ENV_PARTS.get(rec.task_type, ())) <= entities:
            problems.append(f"{d.segment_id} {rec.task_type}: {sorted(entities)}")
        n_dist = sum(e.startswith("distractor_") for e in entities)
        n_obst = sum(e.startswith("obstacle_") for e in entities)
        params = rec.controller_params
        if (n_dist, n_obst) != (params["n_distractors"], params["n_obstacles"]):
            problems.append(f"{d.segment_id}: {n_dist} distractors, {n_obst} obstacles")
    assert not problems, "\n".join(problems[:20])


def test_captions_contain_the_scenario_vocabulary(searchable: Searchable) -> None:
    s = searchable
    problems: list[str] = []
    by_id = s.tiny.by_id()
    for d in s.docs.values():
        rec = by_id[d.episode_id]
        params = rec.controller_params
        expected: list[tuple[str, str]] = [TASK_WORDS[rec.task_type]]
        target = object_entity(d.mjcf_entities)
        assert target is not None
        expected.append(SHAPE_WORDS[target])
        material = params.get("material_class")
        if isinstance(material, str):
            expected.append(MATERIAL_WORDS[material])
        style = str(params["controller_style"])
        if style in STYLE_WORDS:
            expected.append(STYLE_WORDS[style])
        expected.extend(PART_WORDS.get(rec.task_type, ()))
        for en, ja in expected:
            if en not in d.auto_caption_en:
                problems.append(f"{d.segment_id}: EN lacks {en!r}: {d.auto_caption_en}")
            if ja not in d.auto_caption_ja:
                problems.append(f"{d.segment_id}: JA lacks {ja!r}: {d.auto_caption_ja}")
        if style == "nominal":
            for en, ja in STYLE_WORDS.values():
                if en in d.auto_caption_en or ja in d.auto_caption_ja:
                    problems.append(f"{d.segment_id}: nominal style narrated")
    assert not problems, "\n".join(problems[:20])


# ------------------------------------------------------------------------------- entity filter
def test_entity_filter_is_exact_on_the_backend(searchable: Searchable) -> None:
    s = searchable
    docs = list(s.docs.values())
    entities = sorted({e for d in docs for e in d.mjcf_entities})
    assert {f"object_{x}" for x in ("box", "cylinder", "sphere", "capsule", "ellipsoid")} <= set(
        entities
    )
    cases: list[tuple[RangeFilter, ...]] = [(_entity_filter(eq=e),) for e in entities]
    cases += [
        (_entity_filter(any_of=("obstacle_2", "stack_base_2")),),
        (_entity_filter(eq="object_box"), _entity_filter(eq="stack_base_1")),
        (
            _entity_filter(eq="object_sphere"),
            RangeFilter.model_validate({"field": "params.task_type", "eq": "bin_place"}),
        ),
    ]
    for filters in cases:
        expected = {d.segment_id for d in docs if oracle_passes(d, filters)}
        assert expected, filters
        assert _recall_ids(s, filters) == expected, filters
    for absent in ("object_box_2", "Object_box", "distractor_6"):
        assert _recall_ids(s, (_entity_filter(eq=absent),)) == set()


def test_entity_filter_through_the_orchestrator(searchable: Searchable) -> None:
    s = searchable
    for entity in ("object_capsule", "bin", "shelf_board", "obstacle_1", "stack_base_2"):
        response = s.orchestrator.search(
            "pick up the object", filters=(_entity_filter(eq=entity),), top_k=20
        )
        hits = _hits(response)
        assert hits, entity
        assert all(entity in h.mjcf_entities for h in hits), entity


# ------------------------------------------------------------------------------- presets
@pytest.mark.parametrize(("preset_name", "text"), PRESET_QUERIES)
def test_preset_example_queries(searchable: Searchable, preset_name: str, text: str) -> None:
    s = searchable
    preset = s.orchestrator.usecases.get(preset_name)
    response = s.orchestrator.search_request(SearchRequest(text=text, usecase=preset_name))
    hits = _hits(response)
    filters = response.context.plan.hard_filters
    passing = [d for d in s.docs.values() if oracle_passes(d, filters)]
    print(
        f"\n{preset_name}: {text!r} -> {len(hits)} hits ({response.ranking_profile.value}), "
        f"{len(passing)} docs pass {[f.model_dump(exclude_none=True) for f in filters]}"
    )
    assert any(note == f"usecase applied: {preset_name}" for note in response.notes)
    assert all(oracle_passes(h, filters) for h in hits)
    if preset.top_k is not None:
        assert len(hits) <= preset.top_k
    if preset.max_per_episode is not None:
        per_episode = Counter(h.episode_id for h in hits)
        assert max(per_episode.values(), default=0) <= preset.max_per_episode
    if hits:
        return
    reason = EXPECTED_EMPTY.get(text)
    assert reason is not None, f"{preset_name}: {text!r} returned nothing ({len(passing)} pass)"
    if reason == "no_match":
        assert not passing
    else:
        plan = response.plan
        assert plan.lexical_query is None
        assert QueryVectorKey.text_to_text_emb not in {v.key for v in plan.vector_queries}
        assert not [d for d in passing if d.vectors.video_emb_wrist is not None]


def test_every_preset_but_qa_triage_answers_an_example(searchable: Searchable) -> None:
    answered: set[str] = set()
    for name, text in PRESET_QUERIES:
        response = searchable.orchestrator.search_request(SearchRequest(text=text, usecase=name))
        if response.candidates:
            answered.add(name)
    # qa_failure_triage: both examples are documented empties on the tiny corpus (EXPECTED_EMPTY)
    assert answered == set(default_usecases().names) - {"qa_failure_triage"}


def test_qa_triage_default_filter_applies(searchable: Searchable) -> None:
    response = searchable.orchestrator.search_request(
        SearchRequest(text="pick-and-place", usecase="qa_failure_triage")
    )
    hits = _hits(response)
    assert hits
    assert all(not h.params.task_success for h in hits)
    assert len({h.episode_id for h in hits}) == len(hits)  # max_per_episode = 1


def test_unknown_preset_is_refused(searchable: Searchable) -> None:
    with pytest.raises(UnknownUseCaseError):
        searchable.orchestrator.search_request(SearchRequest(text="stack", usecase="no_such"))


# ------------------------------------------------------------------------------- keep / vary
@pytest.mark.parametrize("axis", tuple(FAMILY_PROBES))
def test_keep_and_vary_on_a_family_seed(searchable: Searchable, axis: str) -> None:
    s = searchable
    keep, vary = FAMILY_PROBES[axis]
    seed = _seed(s, axis)

    def probe() -> SearchResponse:
        return s.orchestrator.similar_request(
            seed.segment_id, keep=keep, vary=vary, exclude_same_episode=True
        )

    response = probe()
    hits = _hits(response)
    print(f"\n{axis}: keep={keep} vary={vary} -> {len(hits)} hits")
    assert hits, axis
    for h in hits:
        assert h.segment_id != seed.segment_id
        assert h.episode_id != seed.episode_id
        for a in keep:
            assert _axis(h, a) == _axis(seed, a), (axis, a, h.segment_id)
        for a in vary:
            assert _axis(h, a) != _axis(seed, a), (axis, a, h.segment_id)
            assert _axis(h, a) is not None
    family = s.tiny.by_id()[seed.episode_id].controller_params["variation_family_id"]
    members = {
        r.episode_id
        for r in s.tiny.records
        if r.controller_params.get("variation_family_id") == family
    } - {seed.episode_id}
    assert members & {h.episode_id for h in hits}, (axis, "no other family member found")
    assert probe().displayed_ids == response.displayed_ids  # deterministic


@pytest.mark.parametrize("axis", tuple(FAMILY_PROBES))
def test_outcome_opposite_and_device_recall(searchable: Searchable, axis: str) -> None:
    s = searchable
    seed = _seed(s, axis)
    opposite = s.orchestrator.similar_request(
        seed.segment_id,
        keep=("robot_model", "task_type", "object"),
        outcome="opposite",
        exclude_same_episode=True,
    )
    for h in _hits(opposite):
        assert h.params.task_success != seed.params.task_success
        for a in ("robot_model", "task_type", "object"):
            assert _axis(h, a) == _axis(seed, a)
    recall = s.orchestrator.similar_request(seed.segment_id, usecase="device_recall")
    hits = _hits(recall)
    assert hits, axis
    episodes: defaultdict[str, int] = defaultdict(int)
    for h in hits:
        episodes[h.episode_id] += 1
        assert h.episode_id != seed.episode_id
        assert (h.params.robot_model, h.params.task_type) == (
            seed.params.robot_model,
            seed.params.task_type,
        )
    assert max(episodes.values()) == 1 and len(hits) <= 10
