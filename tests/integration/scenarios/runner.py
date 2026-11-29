"""Run a scenario against any ``IndexBackend`` (``assert_scenario_on_backend``).

What it does, per scenario:

1. feeds the planted corpus if the backend is empty (and requires a clean feed report);
2. routes the EN and the JA query with the real ``route()`` and asserts that BOTH plans target the
   scenario (filters, event query, lexical words, profile, vector keys);
3. for every check, issues the recall leg the orchestrator would (the ROUTED plan for
   ``plan: routed`` checks, the patched intended plan otherwise; planted query vectors for the ANN
   legs; ``k`` large) once per language, and compares with :func:`expected_hits`;
4. ``nms:<leg>`` checks hydrate the hits with ``fetch``, run the finished
   ``search.postprocess.postprocess`` and compare the displayed list.

Manifest scenarios instead assert that every mismatched manifest is refused by the open index and
that a document with wrong dimensions is rejected by ``feed``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import pytest

from robosearch.index.base import IndexBackend, IndexBackendFactory, check_manifest_compatible
from robosearch.schemas import (
    CHANNEL_VECTOR_KEYS,
    VECTOR_KEY_TARGET_FIELD,
    CandidatePayload,
    IndexManifest,
    ManifestMismatchError,
    ParsedSearchPlan,
    QueryVectorKey,
    RecallChannel,
    RecallRequest,
    SaxField,
    ScoredId,
    SegmentDocument,
    StorageURI,
)
from robosearch.schemas.index import VectorDType
from robosearch.search.postprocess import postprocess
from robosearch.search.query_router import route
from tests.integration.contract_support import (
    drop_vector_field,
    replace_vector_field,
)
from tests.integration.scenarios.corpus import PlantedCorpus
from tests.integration.scenarios.oracle import (
    NORMATIVE,
    BackendSemantics,
    ExpectedHits,
    expected_hits,
)
from tests.integration.scenarios.specs import (
    LANGS,
    LARGE_K,
    CheckSpec,
    Lang,
    PlanSpec,
    ScenarioSpec,
    get_scenario,
    intended_plan,
)

Router = Callable[[str], ParsedSearchPlan]


@dataclass(frozen=True)
class ScenarioRun:
    scenario_id: str
    n_plan_checks: int
    n_recalls: int
    n_checks: int


# ------------------------------------------------------------------------------ routing
def _same_number(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def plan_mismatches(plan: ParsedSearchPlan, spec: PlanSpec, lang: Lang) -> list[str]:
    """Differences between a routed plan and the intended plan (empty = it targets the scenario).

    Filters are compared by field (bounds with rel 1e-9: an exclusive bound is one ulp inside),
    the event query exactly, lexical words by inclusion, vector keys as a set. Soft boosts are not
    compared (the router adds profile-specific ones).
    """
    problems: list[str] = []
    got = {f.field: f for f in plan.hard_filters}
    want = {f.field: f for f in spec.hard_filters}
    if set(got) != set(want):
        problems.append(f"filter fields {sorted(got)} != {sorted(want)}")
    for name in sorted(set(got) & set(want)):
        g, w = got[name], want[name]
        if not (_same_number(g.gte, w.gte) and _same_number(g.lte, w.lte)):
            problems.append(f"{name}: bounds ({g.gte}, {g.lte}) != ({w.gte}, {w.lte})")
        if g.eq != w.eq or (None if g.in_ is None else set(g.in_)) != (
            None if w.in_ is None else set(w.in_)
        ):
            problems.append(f"{name}: eq/in {g.eq}/{g.in_} != {w.eq}/{w.in_}")
    event = plan.event_query
    if spec.event_query is None:
        if event is not None:
            problems.append(f"unexpected event query {event}")
    elif event is None:
        problems.append("missing event query")
    elif (
        tuple(str(t) for t in event.tokens) != spec.event_query.tokens
        or event.max_gap != spec.event_query.max_gap
        or event.ordered != spec.event_query.ordered
    ):
        problems.append(f"event query {event} != {spec.event_query}")
    words = set((plan.lexical_query or "").lower().split())
    needed = {w.lower() for w in spec.lexical_contains.get(lang, ())}
    if not needed <= words:
        problems.append(f"lexical words {sorted(words)} lack {sorted(needed - words)}")
    if not needed and plan.lexical_query:
        problems.append(f"unexpected lexical query {plan.lexical_query!r}")
    if str(plan.ranking_profile) != spec.profile:
        problems.append(f"profile {plan.ranking_profile} != {spec.profile}")
    keys = {str(q.key) for q in plan.vector_queries}
    if keys != set(spec.vector_keys):
        problems.append(f"vector keys {sorted(keys)} != {sorted(spec.vector_keys)}")
    return problems


# ------------------------------------------------------------------------------ requests
def build_request(
    leg: str,
    plan: ParsedSearchPlan,
    *,
    k: int = LARGE_K,
    vector: Sequence[float] | None = None,
    sax: Mapping[str, str] | None = None,
) -> RecallRequest:
    channel_name, _, key = leg.partition(":")
    channel = RecallChannel(channel_name)
    if channel in CHANNEL_VECTOR_KEYS:
        assert vector is not None, f"{leg} needs a query vector"
        return RecallRequest(
            channel=channel, k=k, plan=plan, vector_key=QueryVectorKey(key), vector=tuple(vector)
        )
    if channel is RecallChannel.sax_ngram:
        assert sax, "sax_ngram needs sax tokens"
        return RecallRequest(
            channel=channel,
            k=k,
            plan=plan,
            sax_tokens={SaxField(f): t for f, t in sax.items()},
        )
    return RecallRequest(channel=channel, k=k, plan=plan)


def ensure_fed(backend: IndexBackend, corpus: PlantedCorpus) -> None:
    if backend.count() == 0:
        report = backend.feed(corpus.docs)
        assert report.n_failed == 0, report.errors
        assert report.n_docs == len(corpus.docs)
    assert backend.count() == len(corpus.docs), (
        f"backend holds {backend.count()} documents, planted corpus has {len(corpus.docs)}"
    )


# ------------------------------------------------------------------------------ comparison
def _names(corpus: PlantedCorpus, ids: Sequence[str], limit: int = 8) -> str:
    shown = [corpus.ref_of_id.get(i, i) for i in ids[:limit]]
    return "[" + ", ".join(shown) + (", ..." if len(ids) > limit else "") + "]"


def assert_hits(
    got: Sequence[ScoredId],
    exp: ExpectedHits,
    corpus: PlantedCorpus,
    *,
    context: str,
    semantics: BackendSemantics,
) -> None:
    ids = [s.segment_id for s in got]
    assert len(set(ids)) == len(ids), f"{context}: duplicate ids in the result"
    want = list(exp.ids)
    n = len(want)
    head = ids[:n]
    if exp.mode == "top":
        ok = head == want if exp.ordered else set(head) == set(want)
        assert ok and len(head) == n, (
            f"{context}: top-{n} {_names(corpus, head)} != expected {_names(corpus, want)}"
        )
    else:
        ok = ids == want if exp.ordered else sorted(ids) == sorted(want)
        assert ok, (
            f"{context}: returned {len(ids)} {_names(corpus, ids)} != expected {len(want)} "
            f"{_names(corpus, want)}"
        )
    leaked = sorted(set(ids) & exp.absent)
    assert not leaked, f"{context}: must-be-absent ids returned: {_names(corpus, leaked)}"
    low = sorted(set(head) & exp.outranked)
    assert not low, f"{context}: outranked ids inside the top-{n}: {_names(corpus, low)}"
    if exp.allowed is not None:
        extra = sorted(set(ids) - exp.allowed)
        assert not extra, f"{context}: returned non-matching ids {_names(corpus, extra)}"
    if exp.scores is not None and exp.leg == "event_phrase" and semantics.event_scores != "flat":
        for sid, want_score, scored in zip(want, exp.scores, got, strict=False):
            assert math.isclose(scored.score, want_score, rel_tol=1e-9), (
                f"{context}: {corpus.ref_of_id[sid]} score {scored.score} != {want_score}"
            )


def assert_no_same_episode_overlap(docs: Sequence[SegmentDocument], threshold: float = 0.3) -> None:
    """G2: no pair of same-episode segments with Temporal IoU above ``threshold``."""
    from tests.integration.scenarios.oracle import temporal_iou

    for i, a in enumerate(docs):
        for b in docs[i + 1 :]:
            if a.episode_id == b.episode_id:
                iou = temporal_iou((a.start_sec, a.end_sec), (b.start_sec, b.end_sec))
                assert iou <= threshold, (
                    f"{a.segment_id} and {b.segment_id}: IoU {iou} > {threshold}"
                )


def _displayed(
    backend: IndexBackend, got: Sequence[ScoredId], leg: str, k: int
) -> list[SegmentDocument]:
    """Hydrate the recall hits and apply the finished NMS/top-K (what the user sees)."""
    docs = backend.fetch([s.segment_id for s in got])
    assert [d.segment_id for d in docs] == [s.segment_id for s in got], "fetch lost or reordered"
    payloads = [
        CandidatePayload(segment=d, channel_scores={leg: s.score}, channel_ranks={leg: rank})
        for rank, (d, s) in enumerate(zip(docs, got, strict=True), start=1)
    ]
    return [c.segment for c in postprocess(payloads, k=k)]


# ------------------------------------------------------------------------------ manifests
def mismatched_manifests(manifest: IndexManifest) -> dict[str, tuple[IndexManifest, str]]:
    """name -> (manifest that must be refused, substring expected in the reported differences)."""
    return {
        "text_revision": (
            replace_vector_field(manifest, "text_emb", revision="other-revision"),
            "text_emb: revision",
        ),
        "text_model": (
            replace_vector_field(manifest, "text_emb", model="other-model"),
            "text_emb: model",
        ),
        "motion_dims": (
            replace_vector_field(
                manifest,
                "motion_sensor_emb_canonical",
                dims=next(
                    v.dims
                    for v in manifest.vector_fields
                    if v.field == "motion_sensor_emb_canonical"
                )
                + 1,
            ),
            "motion_sensor_emb_canonical: dims",
        ),
        "video_provider": (
            replace_vector_field(manifest, "video_emb_wrist", provider="hf_local"),
            "video_emb_wrist: provider",
        ),
        "robot_dtype": (
            replace_vector_field(manifest, "motion_sensor_emb_robot", dtype=VectorDType.float32),
            "motion_sensor_emb_robot: dtype",
        ),
        "missing_field": (
            drop_vector_field(manifest, "video_emb_third_person"),
            "video_emb_third_person",
        ),
        "schema_version": (
            manifest.model_copy(update={"schema_version": manifest.schema_version + 1}),
            "schema_version",
        ),
        "feature_spec_hash": (
            manifest.model_copy(update={"feature_spec_hash": "f" * 64}),
            "feature_spec_hash",
        ),
    }


def assert_manifest_refusals(
    backend: IndexBackend, scenario: ScenarioSpec, corpus: PlantedCorpus
) -> int:
    """The open index refuses every mismatched manifest and accepts the planted one."""
    check_manifest_compatible(backend, corpus.manifest)
    variants = mismatched_manifests(corpus.manifest)
    named = {m.name: m.expect_diff for m in scenario.mismatches}
    assert set(named) == set(variants), f"YAML mismatches {sorted(named)} != {sorted(variants)}"
    for name, (manifest, expect) in variants.items():
        assert expect == named[name], f"{name}: YAML expects {named[name]!r}, builder {expect!r}"
        with pytest.raises(ManifestMismatchError) as info:
            check_manifest_compatible(backend, manifest)
        assert any(expect in d for d in info.value.differences), (
            f"{name}: {info.value.differences} lacks {expect!r}"
        )
    before = backend.count()
    report = backend.feed([corpus.wrong_dims_doc])
    assert (report.n_docs, report.n_failed) == (0, 1), report
    assert backend.count() == before and not backend.fetch([corpus.wrong_dims_doc.segment_id])
    return len(variants) + 2


def assert_factory_refuses_mismatch(
    factory: IndexBackendFactory, location: StorageURI, corpus: PlantedCorpus
) -> None:
    """Reopening an index with a mismatched manifest raises (create True and False) and never
    wipes it; reopening with the planted manifest still finds every document (A12)."""
    manifest = corpus.manifest
    first = factory(location, manifest, create=True)
    try:
        ensure_fed(first, corpus)
    finally:
        first.close()
    for name, (variant, expect) in mismatched_manifests(manifest).items():
        for create in (False, True):
            with pytest.raises(ManifestMismatchError) as info:
                factory(location, variant, create=create).close()
            assert any(expect in d for d in info.value.differences), (
                f"{name} create={create}: {info.value.differences}"
            )
    again = factory(location, manifest, create=False)
    try:
        assert again.count() == len(corpus.docs)
    finally:
        again.close()


# ------------------------------------------------------------------------------ entry point
def assert_scenario_on_backend(
    backend: IndexBackend,
    scenario_id: str,
    *,
    corpus: PlantedCorpus | None = None,
    semantics: BackendSemantics = NORMATIVE,
    router: Router = route,
) -> ScenarioRun:
    """Assert scenario ``scenario_id`` on ``backend`` (see the module docstring)."""
    if corpus is None:
        from tests.integration.contract_support import dims_of
        from tests.integration.scenarios.corpus import build_planted_corpus

        corpus = build_planted_corpus(dims_of())
    scenario = get_scenario(scenario_id)
    ensure_fed(backend, corpus)

    routed: dict[Lang, ParsedSearchPlan] = {}
    n_plan = 0
    for lang in LANGS:
        plan = router(scenario.queries[lang])
        problems = plan_mismatches(plan, scenario.plan, lang)
        assert not problems, f"{scenario_id}/{lang}: routed plan misses the scenario: {problems}"
        routed[lang] = plan
        n_plan += 1

    if scenario.kind == "manifest":
        n = assert_manifest_refusals(backend, scenario, corpus)
        return ScenarioRun(scenario_id, n_plan, 0, n)

    expected = expected_hits(scenario_id, semantics, corpus=corpus)
    n_recalls = 0
    for check in scenario.checks:
        exp = expected[check.id]
        for lang in check.languages:
            plan = routed[lang] if check.plan == "routed" else intended_plan(scenario, check.patch)
            n_recalls += _run_check(backend, scenario, check, exp, plan, lang, corpus, semantics)
    return ScenarioRun(scenario_id, n_plan, n_recalls, len(scenario.checks))


def _run_check(
    backend: IndexBackend,
    scenario: ScenarioSpec,
    check: CheckSpec,
    exp: ExpectedHits,
    plan: ParsedSearchPlan,
    lang: Lang,
    corpus: PlantedCorpus,
    semantics: BackendSemantics,
) -> int:
    leg = check.leg.removeprefix("nms:")
    context = f"{scenario.id}/{check.id}/{lang}"
    vector: list[float] | None = None
    if leg.startswith("ann_"):
        field = VECTOR_KEY_TARGET_FIELD[QueryVectorKey(leg.partition(":")[2])]
        assert check.concept is not None, f"{context}: ANN check needs a concept"
        vector = corpus.query_vector(field, check.concept, f"{scenario.id}/{check.id}/{lang}")
    got = backend.recall(build_request(leg, plan, vector=vector, sax=check.sax))
    if check.leg.startswith("nms:"):
        shown = _displayed(backend, got, leg, check.k)
        shown_ids = [d.segment_id for d in shown]
        assert shown_ids == list(exp.ids), (
            f"{context}: displayed {_names(corpus, shown_ids)} != expected "
            f"{_names(corpus, exp.ids)}"
        )
        assert not set(shown_ids) & exp.absent, f"{context}: suppressed ids displayed"
        assert_no_same_episode_overlap(shown, semantics.nms_iou_threshold)
        return 1
    assert_hits(got, exp, corpus, context=context, semantics=semantics)
    return 1
