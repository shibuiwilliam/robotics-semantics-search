"""Backend contract suite: EVERY ``IndexBackend`` implementation must pass this file.

Contract sources: CLAUDE.md sections 3.2, 4.1, 4.5, 4.6 and 7 (Phase 2 gate), ADR-0010 (and its
R2 additions), and the docstrings of ``robosearch.index.base``. Run it with::

    uv run --no-sync pytest tests/integration/test_backend_contract.py -q

The suite is parametrized over the backends found by ``tests/integration/conftest.py``: the
brute-force ``reference`` backend (always; it validates the suite), ``local`` (skipped until
``robosearch.index.local_backend`` exposes ``LocalIndexBackendFactory`` or ``make_local_backend``)
and ``vespa`` (only with ``-m vespa``). See ``tests/integration/README.md``.

Test data are small seeded corpora (hand-computed expectations for the crafted ones, independent
brute-force oracles from ``contract_support`` for the 320-document standard corpus).

READING OF THE CONTRACT. Where the contract is silent the suite asserts only the most
conservative reading. Each such place is tagged ``AMBIGUITY A<n>`` in a docstring; the full
list is in the task report (and ``tests/integration/README.md``):

* A1  ``EventQuery.max_gap`` is applied per adjacent token pair; only two-token boundary cases
      and cases unambiguous under a total-gap reading are asserted.
* A2  ``EventQuery.ordered=False`` is "same tokens in any order, per-pair gap <= max_gap".
* A3  Lexical channels (``bm25f``, ``event_phrase``, ``sax_ngram``) return ONLY documents with a
      positive match; ANN channels return every filtered document that has the vector.
* A4  ``param_only`` with no soft boosts returns the filtered documents (all scores 0.0, ordered
      by id); with boosts, documents with score 0 may or may not be listed (only positive-score
      documents are required).
* A5  ``bm25f`` field mapping: task <- ``params.task_type``; events <- ``event_sequence_tokens``;
      caption <- ``auto_caption_en`` (+ ``auto_caption_ja``); entities <- ``mjcf_entities``.
      Whether ``components`` are boosted or raw is NOT asserted (only zero / non-zero per field);
      the field boost order is asserted on ``score``.
* A6  ``FLAT_0`` is an ordinary SAX term (a ``FLAT_0`` query matches ``FLAT_0`` documents).
* A7  The ``sax_ngram`` ``score`` is a monotone function of the per-field components; equality
      with their sum is not asserted.
* A8  ``fetch`` returns non-vector fields exactly as fed and vectors within float16 tolerance;
      whether stored vectors are returned normalised is not asserted (the corpus is
      near-unit-norm and a separate test checks direction only).
* A9  A document rejected by ``feed`` leaves any existing document with the same id untouched.
* A10 Hard filters do not change BM25 collection statistics in an observable way: only
      membership/count (not scores) are compared between filtered and unfiltered recalls.
* A11 A ``feed`` batch with the same ``segment_id`` twice indexes exactly one of them.
* A12 ``IndexBackendFactory`` with ``create=True`` on an existing, compatible index opens it
      (documents kept) and on an incompatible one raises ``ManifestMismatchError``.
* A13 A recall request whose ANN vector is unresolved (bypassing the validator) raises
      ``ValueError`` or ``TypeError``.
* A14 Japanese lexical matching (tokenisation) is not covered here (tokenizer specific).

Section 12 covers the list field ``mjcf_entities`` (ADR-0021 D-8: ``eq`` = contains, ``in`` =
contains any, exact and case-sensitive, ranges refused) on the Phase 6 fixture corpus of
``tests.p6_fixtures`` (plus its confusable names), against the brute-force oracle.
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from robosearch.index.base import IndexBackend, check_manifest_compatible
from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    BM25F_COMPONENTS,
    COMPONENT_KEYS,
    LIST_FILTERABLE_FIELDS,
    SAX_COMPONENT_KEY,
    VECTOR_KEY_TARGET_FIELD,
    FilterScalar,
    IndexManifest,
    ManifestMismatchError,
    ParsedSearchPlan,
    QueryVectorKey,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    SaxField,
    ScoredId,
    SegmentDocument,
    SoftBoost,
    VectorDType,
    VectorQuery,
    uri_from_local_path,
)
from tests.integration.conftest import BackendSpec, OpenBackend
from tests.integration.contract_support import (
    ALL_LEGS,
    ANN_LEGS,
    NON_ANN_LEGS,
    VEC_ATOL,
    ann_recall,
    base_manifest,
    clone_with,
    dims_of,
    doc_value,
    drop_vector_field,
    event_query,
    filter_scalar_values,
    make_doc,
    make_plan,
    make_request,
    oracle_cosines,
    oracle_event_match,
    oracle_filter,
    oracle_members,
    oracle_passes,
    rebuild,
    replace_vector_field,
    standard_corpus,
    temporal_iou,
)
from tests.p6_fixtures import (
    CONFUSABLE_ENTITIES,
    FIXTURE_DIMS,
    confusable_segments,
    p6_corpus,
)

pytestmark = pytest.mark.integration

A = "FORCE_SPIKE_Z"
B = "TANGENTIAL_SLIP"
C = "CONTACT_START"
X = "CONTACT_END"
Y = "GRASP_LOSS"


# ------------------------------------------------------------------------------------ helpers
def ids_of(hits: Sequence[ScoredId]) -> list[str]:
    return [h.segment_id for h in hits]


def assert_wellformed(hits: Sequence[ScoredId], k: int) -> None:
    """Ordering contract: at most k, unique ids, finite scores, (score desc, id asc)."""
    assert len(hits) <= k
    assert len(set(ids_of(hits))) == len(hits), "duplicate ids in one recall result"
    for h in hits:
        assert math.isfinite(h.score)
        assert all(math.isfinite(v) for v in h.components.values())
        assert set(h.components) <= COMPONENT_KEYS
    for a, b in itertools.pairwise(hits):
        assert (-a.score, a.segment_id) <= (-b.score, b.segment_id), (a, b)


def leg_field(leg: str) -> str:
    return VECTOR_KEY_TARGET_FIELD[QueryVectorKey(leg.split(":")[1])]


def feed_ok(backend: IndexBackend, docs: Sequence[SegmentDocument]) -> None:
    report = backend.feed(docs)
    assert report.n_failed == 0 and report.n_docs == len(docs), report


def build(open_backend: OpenBackend, docs: Sequence[SegmentDocument], **kw: Any) -> IndexBackend:
    backend = open_backend(**kw)
    feed_ok(backend, docs)
    return backend


def event_hits(backend: IndexBackend, *tokens: str, gap: int = 2, ordered: bool = True) -> set[str]:
    plan = make_plan(event_query=event_query(*tokens, max_gap=gap, ordered=ordered))
    hits = backend.recall(make_request("event_phrase", plan=plan))
    assert_wellformed(hits, 1000)
    return set(ids_of(hits))


def assert_membership(
    backend: IndexBackend, request: RecallRequest, docs: Sequence[SegmentDocument]
) -> list[ScoredId]:
    hits = backend.recall(request)
    assert_wellformed(hits, request.k)
    expected = oracle_members(request, docs)
    assert set(ids_of(hits)) == expected, (
        f"{request.leg_id}: extra={sorted(set(ids_of(hits)) - expected)[:3]} "
        f"missing={sorted(expected - set(ids_of(hits)))[:3]}"
    )
    return hits


def f_eq(field: str, value: FilterScalar) -> RangeFilter:
    return RangeFilter(field=field, eq=value)


def f_in(field: str, *values: FilterScalar) -> RangeFilter:
    return RangeFilter.model_validate({"field": field, "in": list(values)})


def f_range(field: str, gte: float | None = None, lte: float | None = None) -> RangeFilter:
    return RangeFilter(field=field, gte=gte, lte=lte)


# ===== 1. hard filters ================================================================
@pytest.mark.parametrize("leg", ALL_LEGS)
def test_filter_numeric_bounds_are_inclusive(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...], leg: str
) -> None:
    """gte / lte are INCLUSIVE (schema: ``gte``/``lte``). A document sitting exactly on a bound
    (non-representable decimals such as 2.347 included) is returned; the next float outside the
    bound excludes it; gte == lte selects exactly the documents with that value."""
    for path in ("params.object_mass_kg", "sensor_stats.peak_contact_force_n", "end_sec"):
        values = sorted(float(str(v)) for v in filter_scalar_values(corpus, path))
        for v in (values[5], values[len(values) // 2], values[-3]):
            for rf in (
                f_range(path, gte=v),
                f_range(path, lte=v),
                f_range(path, gte=v, lte=v),
                f_range(path, gte=math.nextafter(v, math.inf)),
                f_range(path, lte=math.nextafter(v, -math.inf)),
            ):
                assert_membership(shared_backend, make_request(leg, hard_filters=[rf]), corpus)


def _filter_cases(docs: Sequence[SegmentDocument]) -> list[tuple[RangeFilter, ...]]:
    ids = [d.segment_id for d in docs]
    return [
        (f_eq("params.ctrl_mode", "torque"),),
        (f_in("params.ctrl_mode", "position", "velocity"),),
        (f_eq("params.task_success", False),),
        (f_eq("params.task_success", True),),
        (f_in("params.failure_mode", "slip", "drop"),),
        (f_eq("params.task_type", "polishing"),),
        (f_eq("segment_type", "event_phase"),),
        (f_eq("phase_label", "APPROACH"),),  # documents with phase_label None never match
        (f_in("phase_label", "CONTACT", "GRASP_LIFT"),),
        (f_eq("episode_id", docs[17].episode_id),),
        (f_in("segment_id", ids[3], ids[40], ids[41], ids[299]),),
        (f_eq("start_sec", 0.5),),
        (f_in("start_sec", 0.0, 1.5),),
        (f_eq("caption_source", "template"),),
        (f_range("params.physics_stability_score", gte=0.25, lte=0.75),),
    ]


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_filter_eq_in_enum_bool_string_fields(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...], leg: str
) -> None:
    """eq / in on bool, enum, str and numeric fields are exact on every channel; a nullable
    field (``phase_label``) never matches a value filter when the document value is null."""
    for filters in _filter_cases(corpus):
        hits = assert_membership(shared_backend, make_request(leg, hard_filters=filters), corpus)
        assert all(oracle_passes(d, filters) for d in corpus if d.segment_id in set(ids_of(hits)))


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_filter_combined_filters_are_anded(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...], leg: str
) -> None:
    """Several hard filters (also two on the same field) are a conjunction; a contradiction
    yields an empty result, not an error."""
    combined = (
        f_eq("params.task_success", False),
        f_in("params.ctrl_mode", "position", "torque"),
        f_range("params.object_mass_kg", gte=1.0, lte=4.0),
        f_range("params.object_mass_kg", gte=2.0),
    )
    hits = assert_membership(shared_backend, make_request(leg, hard_filters=combined), corpus)
    if leg in ("param_only", "ann_text:text_to_text_emb"):
        assert len(hits) > 0, "the combined filter must not be vacuous"
    contradiction = (f_eq("params.ctrl_mode", "position"), f_eq("params.ctrl_mode", "velocity"))
    assert shared_backend.recall(make_request(leg, hard_filters=contradiction)) == []


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_filter_with_empty_result_returns_empty_list(
    shared_backend: IndexBackend, leg: str
) -> None:
    for rf in (
        f_range("params.object_mass_kg", gte=1e6),
        f_eq("episode_id", "01JDK3M9Q2R7T5V8X1ZB4C9999"),
        f_eq("params.task_type", "no-such-task"),
    ):
        assert shared_backend.recall(make_request(leg, hard_filters=[rf])) == []


def _random_filters(
    rng: np.random.Generator, docs: Sequence[SegmentDocument]
) -> tuple[RangeFilter, ...]:
    numeric = (
        "params.object_mass_kg",
        "params.surface_friction",
        "params.physics_stability_score",
        "sensor_stats.peak_contact_force_n",
        "sensor_stats.sensor_snr_db",
        "start_sec",
        "end_sec",
    )
    categorical = (
        "params.ctrl_mode",
        "params.failure_mode",
        "params.task_type",
        "segment_type",
        "phase_label",
    )
    out: list[RangeFilter] = []
    for _ in range(int(rng.integers(1, 4))):
        kind = int(rng.integers(0, 6))
        if kind <= 2:
            path = str(rng.choice(numeric))
            values = sorted(float(str(v)) for v in filter_scalar_values(docs, path))
            lo, hi = sorted(float(rng.choice(values)) for _ in range(2))
            mode = int(rng.integers(0, 3))  # 0: both bounds, 1: gte only, 2: lte only
            out.append(f_range(path, gte=None if mode == 2 else lo, lte=None if mode == 1 else hi))
        elif kind == 3:
            path = str(rng.choice(numeric))
            nums = [float(str(v)) for v in filter_scalar_values(docs, path)]
            picks = tuple(nums[int(rng.integers(0, len(nums)))] for _ in range(3))
            out.append(f_in(path, *picks))
        elif kind == 4:
            path = str(rng.choice(categorical))
            values = sorted({str(v) for v in filter_scalar_values(docs, path)})
            if rng.random() < 0.5:
                out.append(f_eq(path, str(rng.choice(values))))
            else:
                out.append(f_in(path, *{str(rng.choice(values)) for _ in range(2)}))
        else:
            if rng.random() < 0.5:
                out.append(f_eq("params.task_success", bool(rng.random() < 0.5)))
            else:
                out.append(f_eq("episode_id", docs[int(rng.integers(0, len(docs)))].episode_id))
    return tuple(out)


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_random_filters_return_zero_out_of_range_documents(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...], leg: str
) -> None:
    """60 seeded random filter sets: never an out-of-filter document (CLAUDE.md 3.2 step 2) and
    never a missing in-filter one, on every channel, compared with an independent brute force."""
    rng = np.random.default_rng(7)
    by_id = {d.segment_id: d for d in corpus}
    n_nonempty = 0
    for _ in range(60):
        filters = _random_filters(rng, corpus)
        hits = assert_membership(shared_backend, make_request(leg, hard_filters=filters), corpus)
        assert all(oracle_passes(by_id[i], filters) for i in ids_of(hits))
        n_nonempty += bool(hits)
    assert n_nonempty >= 10, "random filters were too selective to be meaningful"


def test_numeric_range_filters_match_numpy_brute_force(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """``param_only`` with numeric ranges equals a vectorised numpy mask (independent of the
    oracle's per-document loops)."""
    rng = np.random.default_rng(11)
    paths = ("params.object_mass_kg", "params.surface_friction", "sensor_stats.sensor_snr_db")
    ids = np.array([d.segment_id for d in corpus])
    for _ in range(50):
        path = str(rng.choice(paths))
        arr = np.array([float(str(doc_value(d, path))) for d in corpus])
        lo, hi = sorted(float(x) for x in rng.choice(arr, size=2))
        mask = (arr >= lo) & (arr <= hi)
        hits = shared_backend.recall(
            make_request("param_only", hard_filters=[f_range(path, lo, hi)])
        )
        assert set(ids_of(hits)) == set(ids[mask].tolist())


@pytest.mark.parametrize(
    "bad_field", ["params.no_such_field", "auto_caption_en", "vectors.text_emb"]
)
@pytest.mark.parametrize("leg", ALL_LEGS)
def test_unknown_filter_field_raises_value_error_on_every_channel(
    shared_backend: IndexBackend, leg: str, bad_field: str
) -> None:
    """A hard filter on a field outside ``ALL_FILTERABLE_FIELDS`` raises ``ValueError``
    (base.py). ``RangeFilter`` itself rejects such fields, so the invalid filter is built with
    ``model_construct`` (a backend can be handed one by a buggy caller). Also fields that exist
    on the document but are deliberately not filterable (captions, vectors)."""
    assert bad_field not in ALL_FILTERABLE_FIELDS
    bad = RangeFilter.model_construct(field=bad_field, gte=1.0)
    plan = ParsedSearchPlan.model_construct(
        hard_filters=(bad,),
        soft_boosts=(),
        lexical_query="omega",
        event_query=event_query(A, B),
        vector_queries=(),
        ts_query_waveform=None,
    )
    request = make_request(leg, plan=plan)
    with pytest.raises(ValueError):
        shared_backend.recall(request)


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_filters_are_applied_before_top_k_selection(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...], leg: str
) -> None:
    """Filtering after top-k would return fewer than k hits. The filter removes the 3 best hits
    of the unfiltered ranking; k=5 must still return 5 passing documents (AMBIGUITY A10: only
    count and membership are compared, not scores)."""
    full = ids_of(shared_backend.recall(make_request(leg)))
    assert len(full) >= 12
    allowed = full[3:]
    hits = shared_backend.recall(
        make_request(leg, k=5, hard_filters=[f_in("segment_id", *allowed)])
    )
    assert len(hits) == 5
    assert set(ids_of(hits)) <= set(allowed)


# ===== 2. event phrase ================================================================
def _event_docs(sequences: dict[str, str]) -> dict[str, SegmentDocument]:
    docs = {
        name: make_doc(i, overrides={"event_sequence_tokens": seq})
        for i, (name, seq) in enumerate(sequences.items())
    }
    docs["_empty"] = make_doc(90, overrides={"event_sequence_tokens": ""})
    docs["_other"] = make_doc(91, overrides={"event_sequence_tokens": f"{C} {C} {X}"})
    return docs


def _names(docs: dict[str, SegmentDocument], found: set[str]) -> set[str]:
    return {name for name, d in docs.items() if d.segment_id in found}


def test_event_phrase_slop_boundary_is_exact(open_backend: OpenBackend) -> None:
    """Ordered A..B with g intervening tokens matches iff g <= max_gap: distance exactly slop
    passes, slop + 1 fails (EventQuery.max_gap = max intervening tokens)."""
    docs = _event_docs(
        {
            "g0": f"{A} {B}",
            "g1": f"{A} {X} {B}",
            "g2": f"{A} {X} {X} {B}",
            "g3": f"{A} {X} {X} {X} {B}",
        }
    )
    backend = build(open_backend, list(docs.values()))
    expected = {0: {"g0"}, 1: {"g0", "g1"}, 2: {"g0", "g1", "g2"}, 3: {"g0", "g1", "g2", "g3"}}
    for gap, names in expected.items():
        assert _names(docs, event_hits(backend, A, B, gap=gap)) == names, gap


def test_event_phrase_respects_token_order(open_backend: OpenBackend) -> None:
    """B before A does not satisfy the ordered phrase (A, B); it satisfies (B, A)."""
    docs = _event_docs({"ab": f"{A} {B}", "ba": f"{B} {A}", "a_x_b": f"{A} {X} {B}"})
    backend = build(open_backend, list(docs.values()))
    assert _names(docs, event_hits(backend, A, B, gap=5)) == {"ab", "a_x_b"}
    assert _names(docs, event_hits(backend, B, A, gap=5)) == {"ba"}


def test_event_phrase_unordered_matches_both_orders(open_backend: OpenBackend) -> None:
    """AMBIGUITY A2: ``ordered=False`` accepts either order (per-pair gap bound unchanged)."""
    docs = _event_docs(
        {"ab": f"{A} {B}", "ba": f"{B} {A}", "far": f"{B} {X} {X} {X} {A}", "a_only": f"{A} {X}"}
    )
    backend = build(open_backend, list(docs.values()))
    found = event_hits(backend, A, B, gap=1, ordered=False)
    assert _names(docs, found) == {"ab", "ba"}


def test_event_phrase_repeated_tokens(open_backend: OpenBackend) -> None:
    """Repeated tokens: every query token consumes a distinct position, and any occurrence may
    serve (``A A B`` matches (A, B) at gap 0 via the second A)."""
    docs = _event_docs(
        {
            "aab": f"{A} {A} {B}",
            "aba": f"{A} {B} {A}",
            "a_x_a": f"{A} {X} {A}",
            "just_a": f"{A}",
            "bba": f"{B} {B} {A}",
        }
    )
    backend = build(open_backend, list(docs.values()))
    assert _names(docs, event_hits(backend, A, B, gap=0)) == {"aab", "aba"}
    assert _names(docs, event_hits(backend, A, A, gap=0)) == {"aab"}
    assert _names(docs, event_hits(backend, A, A, gap=1)) == {"aab", "aba", "a_x_a"}
    assert _names(docs, event_hits(backend, A, A, gap=9)) == {"aab", "aba", "a_x_a"}
    assert _names(docs, event_hits(backend, A, B, gap=9)) == {"aab", "aba"}


def test_event_phrase_absent_token_never_matches(open_backend: OpenBackend) -> None:
    docs = _event_docs({"ab": f"{A} {B}", "a_only": f"{A} {X}", "b_only": f"{X} {B}"})
    backend = build(open_backend, list(docs.values()))
    assert event_hits(backend, A, Y, gap=9) == set()
    assert event_hits(backend, Y, B, gap=9) == set()
    assert _names(docs, event_hits(backend, A, B, gap=9)) == {"ab"}


def test_event_phrase_single_token_query(open_backend: OpenBackend) -> None:
    docs = _event_docs({"first": f"{A} {X}", "last": f"{X} {X} {A}", "none": f"{X} {B}"})
    backend = build(open_backend, list(docs.values()))
    assert _names(docs, event_hits(backend, A, gap=0)) == {"first", "last"}


def test_event_phrase_documents_without_events_never_match(open_backend: OpenBackend) -> None:
    """Empty ``event_sequence_tokens`` never match, yet the documents stay in the index."""
    docs = _event_docs({"ab": f"{A} {B}"})
    backend = build(open_backend, list(docs.values()))
    for query in ((A,), (A, B), (C, C)):
        assert docs["_empty"].segment_id not in event_hits(backend, *query, gap=9)
    in_param = ids_of(backend.recall(make_request("param_only")))
    assert docs["_empty"].segment_id in in_param


def test_event_phrase_three_tokens_unambiguous_cases(open_backend: OpenBackend) -> None:
    """AMBIGUITY A1: only cases whose outcome is the same under per-pair and total-gap readings."""
    docs = _event_docs(
        {
            "abc": f"{A} {B} {C}",
            "acb": f"{A} {C} {B}",
            "far": f"{A} {X} {X} {X} {B} {C}",
            "cba": f"{C} {B} {A}",
        }
    )
    backend = build(open_backend, list(docs.values()))
    assert _names(docs, event_hits(backend, A, B, C, gap=0)) == {"abc"}
    assert _names(docs, event_hits(backend, A, B, C, gap=2)) == {"abc"}
    assert _names(docs, event_hits(backend, A, B, C, gap=3)) == {"abc", "far"}


def test_event_phrase_agrees_with_oracle_on_corpus(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """Randomised ordered phrases (1-3 tokens, gap 0-3) equal the combinatorial oracle."""
    rng = np.random.default_rng(3)
    vocab = ("CONTACT_START", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "GRASP_LOSS", "CONTACT_END")
    seen_non_trivial = 0
    for _ in range(40):
        query = tuple(str(rng.choice(vocab)) for _ in range(int(rng.integers(1, 4))))
        gap = int(rng.integers(0, 4))
        found = event_hits(shared_backend, *query, gap=gap)
        expected = {
            d.segment_id
            for d in corpus
            if oracle_event_match(d.event_sequence_tokens.split(), query, gap)
        }
        if len(query) == 3 and gap > 0:
            continue  # AMBIGUITY A1: total vs per-pair gap may differ for 3+ tokens
        assert found == expected, (query, gap)
        seen_non_trivial += 0 < len(expected) < len(corpus)
    assert seen_non_trivial >= 8


# ===== 3. SAX n-gram ==================================================================
def _sax_corpus(extra: dict[str, dict[str, str]]) -> dict[str, SegmentDocument]:
    docs: dict[str, SegmentDocument] = {}
    for i in range(30):  # fillers: share no gram with the queries, so idf of query grams is high
        docs[f"filler{i}"] = make_doc(
            i,
            overrides={
                "sax_tokens_force": "ggg hhh ggg",
                "sax_tokens_slip": "ggg hhh ggg",
                "sax_tokens_torque": "ggg hhh ggg",
                "sax_tokens_ee_vel": "ggg hhh ggg",
            },
        )
    for j, (name, fields) in enumerate(extra.items()):
        docs[name] = make_doc(100 + j, overrides={f"sax_tokens_{f}": v for f, v in fields.items()})
    return docs


def _sax_request(tokens: dict[SaxField, str], k: int = 1000) -> RecallRequest:
    plan = make_plan(lexical_query="x")
    return RecallRequest(channel=RecallChannel.sax_ngram, k=k, plan=plan, sax_tokens=tokens)


def test_sax_ngram_ranks_by_overlapping_grams(open_backend: OpenBackend) -> None:
    """More shared 3-grams rank higher (equal-length fields so that length normalisation
    cannot interfere); documents without overlap are absent (AMBIGUITY A3)."""
    docs = _sax_corpus(
        {
            "full": {"force": "aaa bbb ccc"},
            "two": {"force": "aaa bbb hhh"},
            "one": {"force": "aaa ggg hhh"},
            "none": {"force": "fff fff fff"},
        }
    )
    backend = build(open_backend, list(docs.values()))
    hits = backend.recall(_sax_request({SaxField.force: "aaa bbb ccc"}))
    assert_wellformed(hits, 1000)
    assert ids_of(hits) == [docs[n].segment_id for n in ("full", "two", "one")]
    # AMBIGUITY A7: ranking by score equals ranking by the force component.
    comps = [h.components[SAX_COMPONENT_KEY[SaxField.force]] for h in hits]
    assert comps == sorted(comps, reverse=True) and comps[-1] > 0.0


def test_sax_ngram_components_report_each_requested_field(open_backend: OpenBackend) -> None:
    """``components`` has exactly ``SAX_COMPONENT_KEY[f]`` for every field in the request
    (0.0 where that field did not match); a document matching both fields outranks one matching
    a single field."""
    docs = _sax_corpus(
        {
            "both": {"force": "aaa bbb ccc", "slip": "ddd eee fff"},
            "force_only": {"force": "aaa bbb ccc", "slip": "ggg ggg ggg"},
            "slip_only": {"force": "hhh hhh hhh", "slip": "ddd eee fff"},
            "neither": {"force": "hhh hhh hhh", "slip": "ggg ggg ggg"},
        }
    )
    backend = build(open_backend, list(docs.values()))
    tokens = {SaxField.force: "aaa bbb ccc", SaxField.slip: "ddd eee fff"}
    hits = {h.segment_id: h for h in backend.recall(_sax_request(tokens))}
    assert set(hits) == {docs[n].segment_id for n in ("both", "force_only", "slip_only")}
    for h in hits.values():
        assert set(h.components) == {"sax_force", "sax_slip"}
    f_only, s_only, both = (hits[docs[n].segment_id] for n in ("force_only", "slip_only", "both"))
    assert f_only.components["sax_force"] > 0.0 and f_only.components["sax_slip"] == 0.0
    assert s_only.components["sax_slip"] > 0.0 and s_only.components["sax_force"] == 0.0
    assert both.components["sax_force"] > 0.0 and both.components["sax_slip"] > 0.0
    assert both.score > f_only.score and both.score > s_only.score
    # a single-field request reports only that field's key
    single = backend.recall(_sax_request({SaxField.slip: "ddd eee fff"}))
    assert all(set(h.components) == {"sax_slip"} for h in single)


@pytest.mark.parametrize("field", list(SaxField))
def test_sax_ngram_fields_are_isolated(open_backend: OpenBackend, field: SaxField) -> None:
    """A gram present only in field F matches a query on F and on no other SAX field."""
    docs = _sax_corpus({"target": {field.value: "abc bca cab"}})
    backend = build(open_backend, list(docs.values()))
    target = docs["target"].segment_id
    for query_field in SaxField:
        hits = backend.recall(_sax_request({query_field: "abc bca cab"}))
        if query_field is field:
            assert ids_of(hits) == [target]
            assert set(hits[0].components) == {SAX_COMPONENT_KEY[field]}
        else:
            assert hits == [], f"{query_field} query matched a {field} document"


def test_sax_flat0_never_matches_non_flat_documents(open_backend: OpenBackend) -> None:
    """A ``FLAT_0`` query is accepted and never matches real 3-gram fields or empty fields."""
    docs = _sax_corpus(
        {
            "flat": {"force": "FLAT_0"},
            "gram": {"force": "aaa bbb ccc"},
            "empty": {"force": ""},
        }
    )
    backend = build(open_backend, list(docs.values()))
    hits = backend.recall(_sax_request({SaxField.force: "FLAT_0"}))
    assert_wellformed(hits, 1000)
    got = set(ids_of(hits))
    assert docs["gram"].segment_id not in got and docs["empty"].segment_id not in got
    assert docs["flat"].segment_id in got or got == set(), "FLAT_0 handling must be consistent"
    other = backend.recall(_sax_request({SaxField.force: "aaa"}))
    assert docs["flat"].segment_id not in ids_of(other)


def test_sax_flat0_is_an_ordinary_term(open_backend: OpenBackend) -> None:
    """AMBIGUITY A6: ``FLAT_0`` documents are returned for a ``FLAT_0`` query (the field simply
    holds that token)."""
    docs = _sax_corpus({"flat1": {"force": "FLAT_0"}, "flat2": {"force": "FLAT_0"}})
    backend = build(open_backend, list(docs.values()))
    hits = backend.recall(_sax_request({SaxField.force: "FLAT_0"}))
    assert ids_of(hits) == sorted(docs[n].segment_id for n in ("flat1", "flat2"))


def test_sax_ngram_membership_agrees_with_oracle(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    rng = np.random.default_rng(5)
    alphabet = "abc"
    for _ in range(25):
        tokens: dict[SaxField, str] = {}
        for field in rng.choice(list(SaxField), size=int(rng.integers(1, 4)), replace=False):
            grams = ["".join(rng.choice(list(alphabet), size=3)) for _ in range(3)]
            tokens[SaxField(field)] = " ".join(grams)
        request = _sax_request(tokens)
        hits = assert_membership(shared_backend, request, corpus)
        for h in hits:
            assert set(h.components) == {SAX_COMPONENT_KEY[f] for f in tokens}
            assert h.score > 0.0


# ===== 4. bm25f =======================================================================
def _lex_corpus() -> dict[str, SegmentDocument]:
    """30 identical base documents (every field holds ``GRASP_ACQUIRED``) plus one document per
    field that holds ``TANGENTIAL_SLIP`` instead. Field lengths are equal everywhere, so only
    the field boost can order the four hits, whatever the tokenizer."""
    base: dict[str, object] = {
        "params.task_type": "GRASP_ACQUIRED",
        "event_sequence_tokens": "GRASP_ACQUIRED",
        "auto_caption_en": "GRASP_ACQUIRED beta gamma",
        "mjcf_entities": ["GRASP_ACQUIRED"],
    }
    docs = {f"base{i}": make_doc(i, overrides=base) for i in range(30)}
    variants: dict[str, dict[str, object]] = {
        "task": {"params.task_type": "TANGENTIAL_SLIP"},
        "events": {"event_sequence_tokens": "TANGENTIAL_SLIP"},
        "caption": {"auto_caption_en": "TANGENTIAL_SLIP beta gamma"},
        "entities": {"mjcf_entities": ["TANGENTIAL_SLIP"]},
    }
    # Ids DEscend with the expected boost order (task has the largest id), so that a backend
    # ignoring the boosts and breaking ties by ascending id would fail the order assertion.
    for j, (name, over) in enumerate(variants.items()):
        docs[name] = make_doc(103 - j, overrides={**base, **over})
    return docs


def _lex_request(query: str, k: int = 1000) -> RecallRequest:
    return RecallRequest(channel=RecallChannel.bm25f, k=k, plan=make_plan(lexical_query=query))


def test_bm25f_field_boost_order_task_events_caption(open_backend: OpenBackend) -> None:
    """Field boosts task > events > caption (CLAUDE.md 4.5) decide the score order of
    otherwise identical single-field matches. AMBIGUITY A5: raw vs boosted components is not
    asserted; each hit has all four keys, the matched field > 0 and the others exactly 0.0."""
    docs = _lex_corpus()
    backend = build(open_backend, list(docs.values()))
    hits = backend.recall(_lex_request("TANGENTIAL_SLIP"))
    assert_wellformed(hits, 1000)
    by_id = {h.segment_id: h for h in hits}
    assert set(by_id) == {docs[n].segment_id for n in ("task", "events", "caption", "entities")}
    order = ids_of(hits)
    pos = {n: order.index(docs[n].segment_id) for n in ("task", "events", "caption")}
    assert pos["task"] < pos["events"] < pos["caption"]
    for name in ("task", "events", "caption", "entities"):
        h = by_id[docs[name].segment_id]
        assert set(h.components) == set(BM25F_COMPONENTS)
        for field in BM25F_COMPONENTS:
            if field == name:
                assert h.components[field] > 0.0, (name, h.components)
            else:
                assert h.components[field] == 0.0, (name, h.components)


def test_bm25f_components_follow_field_matches(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """On the standard corpus ``components[f] > 0`` exactly when field f contains a query word;
    every hit carries all four keys; membership equals the oracle (AMBIGUITY A3, A5)."""
    query = "omega theta cuboid pickplace"
    request = make_request("bm25f", plan=make_plan(lexical_query=query))
    hits = assert_membership(shared_backend, request, corpus)
    by_id = {d.segment_id: d for d in corpus}
    qwords = set(query.split())
    assert len(hits) > 50
    for h in hits:
        d = by_id[h.segment_id]
        assert set(h.components) == set(BM25F_COMPONENTS)
        assert all(v >= 0.0 for v in h.components.values())
        assert (h.components["caption"] > 0.0) == bool(qwords & set(d.auto_caption_en.split()))
        assert (h.components["entities"] > 0.0) == bool(qwords & set(d.mjcf_entities))
        assert (h.components["task"] > 0.0) == (d.params.task_type in qwords)
        assert h.components["events"] == 0.0
        assert h.score > 0.0


def test_bm25f_more_matching_terms_rank_higher(open_backend: OpenBackend) -> None:
    """With equal-length captions a document containing both query terms is first; single-term
    documents may follow (OR semantics are not required), non-matching ones are absent."""
    docs: dict[str, SegmentDocument] = {
        f"f{i}": make_doc(i, overrides={"auto_caption_en": "alpha beta gamma"}) for i in range(20)
    }
    docs["both"] = make_doc(50, overrides={"auto_caption_en": "omega theta kappa"})
    docs["one"] = make_doc(51, overrides={"auto_caption_en": "omega kappa kappa"})
    backend = build(open_backend, list(docs.values()))
    order = ids_of(backend.recall(_lex_request("omega theta")))
    assert order[0] == docs["both"].segment_id
    assert set(order) <= {docs["both"].segment_id, docs["one"].segment_id}


def test_bm25f_term_frequency_raises_score(open_backend: OpenBackend) -> None:
    docs: dict[str, SegmentDocument] = {
        f"f{i}": make_doc(i, overrides={"auto_caption_en": "alpha beta gamma"}) for i in range(20)
    }
    docs["tf2"] = make_doc(50, overrides={"auto_caption_en": "omega omega kappa"})
    docs["tf1"] = make_doc(51, overrides={"auto_caption_en": "omega kappa gamma"})
    backend = build(open_backend, list(docs.values()))
    order = ids_of(backend.recall(_lex_request("omega")))
    assert order == [docs["tf2"].segment_id, docs["tf1"].segment_id]


def test_bm25f_membership_agrees_with_oracle(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    for query in ("alpha", "omega kappa", "cylinder", "polishing delta", "sigma pallet insertion"):
        request = make_request("bm25f", plan=make_plan(lexical_query=query))
        hits = assert_membership(shared_backend, request, corpus)
        assert 0 < len(hits) < len(corpus)


# ===== 5. param_only ==================================================================
def _boosts() -> tuple[SoftBoost, ...]:
    return (
        SoftBoost(filter=f_eq("params.ctrl_mode", "position"), weight=2.0),
        SoftBoost(filter=f_eq("params.task_success", True), weight=0.5),
        SoftBoost(filter=f_range("params.physics_stability_score", gte=0.5), weight=0.25),
        SoftBoost(filter=f_range("sensor_stats.peak_contact_force_n", lte=30.0), weight=1.0),
    )


def _expected_boost_scores(
    docs: Sequence[SegmentDocument], boosts: Sequence[SoftBoost], filters: Sequence[RangeFilter]
) -> dict[str, float]:
    return {
        d.segment_id: sum(b.weight for b in boosts if oracle_filter(d, b.filter))
        for d in docs
        if oracle_passes(d, filters)
    }


def test_param_only_score_is_sum_of_matched_boost_weights(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """Score = sum of the weights of the matched soft boosts, over documents that pass the hard
    filters (AMBIGUITY A4: zero-score documents may be listed, positives are required)."""
    boosts = _boosts()
    filters = (f_in("params.failure_mode", "none", "slip", "drop"),)
    expected = _expected_boost_scores(corpus, boosts, filters)
    request = make_request("param_only", hard_filters=filters, soft_boosts=boosts)
    hits = shared_backend.recall(request)
    assert_wellformed(hits, 1000)
    for h in hits:
        assert h.segment_id in expected, "document outside the hard filters"
        assert h.score == pytest.approx(expected[h.segment_id], abs=1e-9)
    positives = {i for i, s in expected.items() if s > 0.0}
    assert positives <= set(ids_of(hits))
    assert len(positives) > 100


def test_param_only_top_k_matches_oracle_ranking_with_id_tiebreak(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """Many documents share a boost sum; the top-k must be the oracle ranking
    ``(-score, segment_id)`` exactly."""
    boosts = _boosts()
    expected = _expected_boost_scores(corpus, boosts, ())
    ranking = sorted(expected.items(), key=lambda kv: (-kv[1], kv[0]))
    for k in (1, 7, 40, 150):
        hits = shared_backend.recall(make_request("param_only", k=k, soft_boosts=boosts))
        assert ids_of(hits) == [i for i, _ in ranking[:k]]
        assert [h.score for h in hits] == pytest.approx([s for _, s in ranking[:k]])


def test_param_only_without_boosts_lists_filtered_documents_by_id(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """AMBIGUITY A4: a pure hard-filter query returns the filtered documents (score 0.0), in
    ``segment_id`` order, truncated to k."""
    filters = (f_eq("params.ctrl_mode", "velocity"),)
    expected = sorted(d.segment_id for d in corpus if oracle_passes(d, filters))
    hits = shared_backend.recall(make_request("param_only", hard_filters=filters))
    assert ids_of(hits) == expected
    assert all(h.score == 0.0 for h in hits)
    top = shared_backend.recall(make_request("param_only", k=4, hard_filters=filters))
    assert ids_of(top) == expected[:4]


@pytest.mark.parametrize("leg", [leg for leg in ALL_LEGS if leg != "param_only"])
def test_soft_boosts_are_ignored_by_every_other_channel(
    shared_backend: IndexBackend, leg: str
) -> None:
    plain = shared_backend.recall(make_request(leg, k=60))
    boosted = shared_backend.recall(make_request(leg, k=60, soft_boosts=_boosts()))
    assert boosted == plain


# ===== 6. ANN channels ================================================================
@pytest.mark.parametrize("k", [10, 50])
@pytest.mark.parametrize("leg", ANN_LEGS)
def test_ann_recall_matches_exact_brute_force(
    shared_backend: IndexBackend,
    backend_spec: BackendSpec,
    corpus: tuple[SegmentDocument, ...],
    leg: str,
    k: int,
) -> None:
    """Tolerant recall@k against exact cosine over the float16-rounded vectors: 1.0 for exact
    backends, ``backend_spec.ann_recall_floor`` (default 0.95) for approximate ones. Returned
    scores are cosines (within float16 tolerance), also under a hard filter."""
    field = leg_field(leg)
    filters_variants: list[tuple[RangeFilter, ...]] = [(), (f_eq("params.task_success", True),)]
    for filters in filters_variants:
        pool = [d for d in corpus if oracle_passes(d, filters)]
        for seed in range(5):
            request = make_request(leg, k=k, seed=seed, hard_filters=filters)
            assert request.vector is not None
            exact = oracle_cosines(pool, field, request.vector)
            hits = shared_backend.recall(request)
            assert_wellformed(hits, k)
            assert len(hits) == min(k, len(exact))
            assert set(ids_of(hits)) <= set(exact), "doc without the vector or outside the filter"
            for h in hits:
                assert h.score == pytest.approx(exact[h.segment_id], abs=VEC_ATOL)
            recall = ann_recall(ids_of(hits), exact, k)
            floor = 1.0 if backend_spec.exact_ann else backend_spec.ann_recall_floor
            assert recall >= floor, f"{leg} k={k} seed={seed}: recall {recall}"


@pytest.mark.parametrize("leg", ANN_LEGS)
def test_ann_score_is_scale_invariant_cosine(shared_backend: IndexBackend, leg: str) -> None:
    """The request vector need not be normalised: scaling it changes no score."""
    base = make_request(leg, k=30)
    assert base.vector is not None
    scaled = rebuild(base, vector=tuple(7.5 * x for x in base.vector))
    a, b = shared_backend.recall(base), shared_backend.recall(scaled)
    assert ids_of(a) == ids_of(b)
    assert [h.score for h in a] == pytest.approx([h.score for h in b], abs=1e-4)
    assert all(-1.0 - VEC_ATOL <= h.score <= 1.0 + VEC_ATOL for h in a)


@pytest.mark.parametrize("leg", ANN_LEGS)
def test_ann_excludes_documents_without_the_vector(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...], leg: str
) -> None:
    """Null video / robot vectors are never returned by the matching channel (AMBIGUITY A3:
    every document that has the vector is returned when k is large)."""
    field = leg_field(leg)
    have = {d.segment_id for d in corpus if getattr(d.vectors, field) is not None}
    assert 0 < len(have) < len(corpus) or field in ("text_emb", "motion_sensor_emb_canonical")
    hits = shared_backend.recall(make_request(leg))
    assert set(ids_of(hits)) == have


@pytest.mark.parametrize("leg", ANN_LEGS)
def test_ann_wrong_query_dimension_raises_value_error(
    shared_backend: IndexBackend, leg: str
) -> None:
    dim = dims_of()[leg_field(leg)]
    for bad_len in (dim - 1, dim + 1, 2 * dim):
        request = make_request(leg, vector=[0.1 * (i + 1) for i in range(bad_len)])
        with pytest.raises(ValueError):
            shared_backend.recall(request)


def test_ann_query_keys_of_one_channel_share_the_document_space(
    shared_backend: IndexBackend,
) -> None:
    """text_to_text_emb and example_text_to_text_emb (likewise video keys) differ only in the
    leg identity: the same vector gives the same ranking."""
    for a, b in (
        ("ann_text:text_to_text_emb", "ann_text:example_text_to_text_emb"),
        ("ann_video_wrist:text_to_video_wrist", "ann_video_wrist:example_video_to_video_wrist"),
        ("ann_video_third:text_to_video_third", "ann_video_third:example_video_to_video_third"),
    ):
        vec = make_request(a).vector
        assert vec is not None
        ra = shared_backend.recall(make_request(a, k=40, vector=vec))
        rb = shared_backend.recall(make_request(b, k=40, vector=vec))
        assert ra == rb


def test_ann_zero_and_degenerate_stored_vectors_never_produce_nan(
    open_backend: OpenBackend,
) -> None:
    """Zero (and underflowing-to-zero) stored vectors score a finite 0.0 or are skipped; the
    other documents are ranked exactly as without them; a zero-norm QUERY is refused by the
    request validator."""
    d = dims_of()
    normal = [make_doc(i) for i in range(20)]
    zero = make_doc(30, overrides={"vectors.text_emb": [0.0] * d["text_emb"]})
    tiny = make_doc(31, overrides={"vectors.text_emb": [1e-9] * d["text_emb"]})
    backend = build(open_backend, [*normal, zero, tiny])
    request = make_request("ann_text:text_to_text_emb", k=100)
    hits = backend.recall(request)
    assert_wellformed(hits, 100)
    by_id = {h.segment_id: h for h in hits}
    for doc in (zero, tiny):
        if doc.segment_id in by_id:
            assert abs(by_id[doc.segment_id].score) <= 1e-6
    assert request.vector is not None
    exact = oracle_cosines(normal, "text_emb", request.vector)
    for doc in normal:
        assert by_id[doc.segment_id].score == pytest.approx(exact[doc.segment_id], abs=VEC_ATOL)
    with pytest.raises(ValueError):
        make_request("ann_text:text_to_text_emb", vector=[0.0] * d["text_emb"])


def test_ann_scores_are_cosine_for_unnormalised_stored_vectors(open_backend: OpenBackend) -> None:
    """The backend normalises stored vectors: documents fed with norm ~4 score true cosines."""
    d = dims_of()
    rng = np.random.default_rng(99)
    docs: list[SegmentDocument] = []
    for i in range(30):
        raw = rng.normal(size=d["text_emb"])
        raw = 4.0 * raw / np.linalg.norm(raw)
        docs.append(make_doc(i, overrides={"vectors.text_emb": [float(x) for x in raw]}))
    backend = build(open_backend, docs)
    request = make_request("ann_text:text_to_text_emb", k=30)
    assert request.vector is not None
    exact = oracle_cosines(docs, "text_emb", request.vector)
    hits = backend.recall(request)
    for h in hits:
        assert h.score == pytest.approx(exact[h.segment_id], abs=VEC_ATOL)
    assert all(abs(h.score) <= 1.0 + VEC_ATOL for h in hits)


# ===== 7. ordering / determinism ======================================================
@pytest.mark.parametrize("leg", ALL_LEGS)
def test_results_are_sorted_unique_and_k_is_honoured(
    shared_backend: IndexBackend, backend_spec: BackendSpec, leg: str
) -> None:
    full = shared_backend.recall(make_request(leg))
    assert_wellformed(full, 1000)
    assert len(full) >= 12
    exact = backend_spec.exact_ann or not leg.startswith("ann_")
    for k in (1, 2, 3, 10, 50):
        part = shared_backend.recall(make_request(leg, k=k))
        assert_wellformed(part, k)
        assert len(part) == min(k, len(full))
        if exact:
            assert part == full[:k], "top-k must be a prefix of the full ranking"


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_repeated_calls_are_identical(shared_backend: IndexBackend, leg: str) -> None:
    first = shared_backend.recall(make_request(leg, k=40))
    for _ in range(3):
        assert shared_backend.recall(make_request(leg, k=40)) == first


def test_results_do_not_depend_on_feed_order_or_batching(
    open_backend: OpenBackend,
    shared_backend: IndexBackend,
    backend_spec: BackendSpec,
    corpus: tuple[SegmentDocument, ...],
) -> None:
    """Feeding the corpus reversed / shuffled / in odd-sized batches yields the same rankings."""
    reversed_backend = build(open_backend, list(reversed(corpus)), name="rev")
    shuffled = list(corpus)
    np.random.default_rng(4).shuffle(shuffled)  # type: ignore[arg-type]
    batched = open_backend(name="batched")
    for i in range(0, len(shuffled), 37):
        feed_ok(batched, shuffled[i : i + 37])
    for leg in ALL_LEGS:
        if leg.startswith("ann_") and not backend_spec.exact_ann:
            continue
        baseline = shared_backend.recall(make_request(leg, k=60))
        for other in (reversed_backend, batched):
            got = other.recall(make_request(leg, k=60))
            assert ids_of(got) == ids_of(baseline), leg
            assert [h.score for h in got] == pytest.approx([h.score for h in baseline], rel=1e-6)
            assert [h.components for h in got] == [h.components for h in baseline] or all(
                set(a.components) == set(b.components) for a, b in zip(got, baseline, strict=True)
            )


def test_ties_are_broken_by_ascending_segment_id_on_lexical_channels(
    open_backend: OpenBackend,
) -> None:
    """Identical documents tie on every non-ANN channel; they come back in ascending id order
    whatever the feed order (``param_only`` boosts, ``bm25f``, ``event_phrase``, ``sax_ngram``)."""
    over: dict[str, object] = {
        "auto_caption_en": "omega theta kappa",
        "event_sequence_tokens": f"{A} {B}",
        "sax_tokens_force": "aaa aab abc",
        "sax_tokens_slip": "bca cab",
    }
    docs = [make_doc(i, episode=i % 3, start_sec=0.5, overrides=over) for i in range(10)]
    filler = [make_doc(50 + i) for i in range(10)]
    shuffled = [*docs]
    np.random.default_rng(8).shuffle(shuffled)  # type: ignore[arg-type]
    backend = build(open_backend, [*filler, *shuffled])
    expected = sorted(d.segment_id for d in docs)
    boosts = (SoftBoost(filter=f_eq("params.task_type", "pickplace"), weight=1.0),)
    for leg in NON_ANN_LEGS:
        hits = backend.recall(make_request(leg, soft_boosts=boosts if leg == "param_only" else ()))
        tied = [h for h in hits if h.segment_id in set(expected)]
        assert [h.segment_id for h in tied] == expected, leg
        assert len({h.score for h in tied}) == 1, f"{leg}: identical documents must tie"
        for k in (1, 4):
            top = backend.recall(
                make_request(leg, k=k, soft_boosts=boosts if leg == "param_only" else ())
            )
            if leg != "param_only":
                assert ids_of(top) == expected[:k], leg


def test_identical_vectors_tie_in_ascending_segment_id_order(open_backend: OpenBackend) -> None:
    d = dims_of()
    vec = [1.0] + [0.0] * (d["text_emb"] - 1)
    twins = [make_doc(i, overrides={"vectors.text_emb": vec}) for i in (9, 3, 7, 1, 5)]
    others = [
        make_doc(20 + i, overrides={"vectors.text_emb": [0.0, 1.0] + [0.0] * (d["text_emb"] - 2)})
        for i in range(5)
    ]
    backend = build(open_backend, [*twins, *others])
    request = make_request("ann_text:text_to_text_emb", k=5, vector=vec)
    hits = backend.recall(request)
    assert ids_of(hits) == sorted(t.segment_id for t in twins)
    assert [h.score for h in hits] == pytest.approx([1.0] * 5, abs=1e-3)


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_unused_plan_fields_do_not_change_results(shared_backend: IndexBackend, leg: str) -> None:
    """A leg consumes only what its request carries. ``ranking_profile``, ``ts_query_waveform``,
    ``vector_queries`` (incl. text for the router to embed), the other legs' lexical / event
    inputs and the soft boosts (except ``param_only``) are ignored; backends never embed text."""
    channel = RecallChannel(leg.split(":")[0])
    baseline = shared_backend.recall(make_request(leg, k=50))
    extras: dict[str, Any] = {
        "ranking_profile": "sensor_anomaly_debug",
        "ts_query_waveform": [[0.1 * j for j in range(16)] for _ in range(12)],
        "vector_queries": (
            VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text="grasp the cylinder"),
            VectorQuery(key=QueryVectorKey.motion_to_canonical, vector=[0.5] * 8),
        ),
    }
    if channel is not RecallChannel.bm25f:
        extras["lexical_query"] = "kappa sigma beta"
    if channel is not RecallChannel.event_phrase:
        extras["event_query"] = event_query(Y, X, max_gap=0)
    assert shared_backend.recall(make_request(leg, k=50, **extras)) == baseline


# ===== 8. feed / fetch / delete =======================================================
def test_feed_report_and_visibility_on_return(empty_backend: IndexBackend) -> None:
    """Everything fed is durable AND visible when ``feed`` returns (no refresh call)."""
    docs = [make_doc(i, overrides={"auto_caption_en": "zorblax beta gamma"}) for i in range(5)]
    assert empty_backend.count() == 0
    report = empty_backend.feed(docs)
    assert (report.n_docs, report.n_failed, report.errors) == (5, 0, ())
    assert empty_backend.count() == 5
    assert len(empty_backend.fetch([d.segment_id for d in docs])) == 5
    hits = empty_backend.recall(make_request("bm25f", plan=make_plan(lexical_query="zorblax")))
    assert set(ids_of(hits)) == {d.segment_id for d in docs}
    more = empty_backend.feed([make_doc(9, overrides={"auto_caption_en": "zorblax beta gamma"})])
    assert more.n_docs == 1 and empty_backend.count() == 6
    hits = empty_backend.recall(make_request("bm25f", plan=make_plan(lexical_query="zorblax")))
    assert len(hits) == 6


def test_feed_empty_batch_is_a_no_op(empty_backend: IndexBackend) -> None:
    report = empty_backend.feed([])
    assert (report.n_docs, report.n_failed) == (0, 0)
    assert empty_backend.count() == 0


def test_recall_on_empty_index_returns_empty_lists(empty_backend: IndexBackend) -> None:
    for leg in ALL_LEGS:
        assert empty_backend.recall(make_request(leg)) == []
    assert empty_backend.fetch(["nope"]) == []


def test_feed_accepts_a_generator(empty_backend: IndexBackend) -> None:
    report = empty_backend.feed(make_doc(i) for i in range(4))
    assert report.n_docs == 4 and empty_backend.count() == 4


def test_upsert_replaces_every_field_without_duplicates(loaded_backend: IndexBackend) -> None:
    """Re-feeding a ``segment_id`` replaces the document in all channels: count unchanged, the new
    text is findable, the old one is not, filters / vectors / events follow the new version."""
    corpus = standard_corpus()
    target = corpus[10]
    d = dims_of()
    unit = [0.0, 0.0, 1.0] + [0.0] * (d["text_emb"] - 3)
    new = clone_with(
        target,
        {
            "auto_caption_en": "quuxtor beta gamma",
            "params.task_type": "quuxtask",
            "params.object_mass_kg": 4.999,
            "event_sequence_tokens": f"{Y} {Y} {Y}",
            "vectors.text_emb": unit,
        },
    )
    old = clone_with(target, {"auto_caption_en": "zorblax beta gamma"})
    loaded_backend.feed([old])
    assert loaded_backend.count() == len(corpus)
    zor = make_request("bm25f", plan=make_plan(lexical_query="zorblax"))
    assert ids_of(loaded_backend.recall(zor)) == [target.segment_id]
    report = loaded_backend.feed([new])
    assert report.n_docs == 1 and loaded_backend.count() == len(corpus)
    assert loaded_backend.recall(zor) == []
    qux = make_request("bm25f", plan=make_plan(lexical_query="quuxtor"))
    assert ids_of(loaded_backend.recall(qux)) == [target.segment_id]
    (fetched,) = loaded_backend.fetch([target.segment_id])
    assert fetched.params.task_type == "quuxtask" and fetched.params.object_mass_kg == 4.999
    assert fetched.event_sequence_tokens == f"{Y} {Y} {Y}"
    assert (
        loaded_backend.recall(
            make_request("param_only", hard_filters=[f_eq("params.task_type", "quuxtask")])
        )[0].segment_id
        == target.segment_id
    )
    for leg in ("bm25f", "param_only", "ann_text:text_to_text_emb"):
        ids = ids_of(loaded_backend.recall(make_request(leg)))
        assert len(ids) == len(set(ids))
    hit = loaded_backend.recall(make_request("ann_text:text_to_text_emb", k=1, vector=unit))[0]
    assert hit.segment_id == target.segment_id and hit.score == pytest.approx(1.0, abs=1e-3)
    assert (
        loaded_backend.recall(
            make_request(
                "event_phrase", plan=make_plan(event_query=event_query(Y, Y, Y, max_gap=0))
            )
        )[0].segment_id
        == target.segment_id
    )


def test_feed_batch_with_duplicate_ids_indexes_one_document(empty_backend: IndexBackend) -> None:
    """AMBIGUITY A11: only the resulting state is asserted (one document, one hit)."""
    one = make_doc(1, overrides={"auto_caption_en": "zorblax beta gamma"})
    two = clone_with(one, {"auto_caption_en": "quuxtor beta gamma"})
    empty_backend.feed([one, two])
    assert empty_backend.count() == 1
    (got,) = empty_backend.fetch([one.segment_id])
    assert got.auto_caption_en in {one.auto_caption_en, two.auto_caption_en}
    hits = empty_backend.recall(
        make_request("bm25f", plan=make_plan(lexical_query="zorblax quuxtor"))
    )
    assert ids_of(hits) == [one.segment_id]


def test_fetch_round_trips_every_document(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """AMBIGUITY A8: non-vector fields identical; vectors within float16 tolerance; absent
    vectors stay None; ``start_sec`` / ``end_sec`` / ``episode_id`` are exposed for NMS."""
    got = shared_backend.fetch([d.segment_id for d in corpus])
    assert [g.segment_id for g in got] == [d.segment_id for d in corpus]
    for fed, back in zip(corpus, got, strict=True):
        assert back.model_dump(exclude={"vectors"}) == fed.model_dump(exclude={"vectors"})
        for name in type(fed.vectors).model_fields:
            a: list[float] | None = getattr(fed.vectors, name)
            b: list[float] | None = getattr(back.vectors, name)
            if a is None:
                assert b is None, name
            else:
                assert b is not None and len(a) == len(b), name
                assert np.allclose(a, b, atol=VEC_ATOL), (fed.segment_id, name)


def test_fetch_of_unnormalised_vectors_keeps_direction(open_backend: OpenBackend) -> None:
    """Whether stored vectors are returned normalised is not specified (AMBIGUITY A8); the
    direction must survive either way."""
    d = dims_of()
    raw = [float(x) for x in np.random.default_rng(1).normal(size=d["text_emb"]) * 3.0]
    backend = build(open_backend, [make_doc(1, overrides={"vectors.text_emb": raw})])
    (back,) = backend.fetch([make_doc(1).segment_id])
    a, b = np.asarray(raw), np.asarray(back.vectors.text_emb)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos == pytest.approx(1.0, abs=2e-3)


def test_fetch_preserves_order_dedups_and_omits_unknown(loaded_backend: IndexBackend) -> None:
    ids = [d.segment_id for d in standard_corpus()]
    asked = [ids[9], "unknown-1", ids[2], ids[9], ids[5], "unknown-2", ids[2]]
    got = loaded_backend.fetch(asked)
    assert [g.segment_id for g in got] == [ids[9], ids[2], ids[5]]
    assert loaded_backend.fetch([]) == []
    assert loaded_backend.fetch(["unknown-1"]) == []


def test_delete_counts_removed_documents_and_is_idempotent(loaded_backend: IndexBackend) -> None:
    ids = [d.segment_id for d in standard_corpus()]
    n = len(ids)
    assert loaded_backend.delete([ids[0], ids[1], "unknown", ids[0]]) == 2
    assert loaded_backend.count() == n - 2
    assert loaded_backend.fetch([ids[0], ids[1]]) == []
    assert loaded_backend.delete([ids[0], ids[1], "unknown"]) == 0
    assert loaded_backend.delete([]) == 0
    assert loaded_backend.count() == n - 2
    assert len(loaded_backend.fetch(ids)) == n - 2


def test_deleted_documents_disappear_from_every_channel(loaded_backend: IndexBackend) -> None:
    corpus = standard_corpus()
    doomed: set[str] = set()
    for leg in ALL_LEGS:
        doomed |= set(ids_of(loaded_backend.recall(make_request(leg, k=5))))
    assert len(doomed) >= 20
    assert loaded_backend.delete(sorted(doomed)) == len(doomed)
    for leg in ALL_LEGS:
        hits = loaded_backend.recall(make_request(leg))
        assert not (set(ids_of(hits)) & doomed), leg
    survivors = [d for d in corpus if d.segment_id not in doomed]
    for leg in ("bm25f", "event_phrase", "sax_ngram", "ann_text:text_to_text_emb", "param_only"):
        assert_membership(loaded_backend, make_request(leg), survivors)


def test_delete_episode_removes_all_its_segments(loaded_backend: IndexBackend) -> None:
    corpus = standard_corpus()
    episode = corpus[40].episode_id
    mine = [d.segment_id for d in corpus if d.episode_id == episode]
    assert len(mine) == 8
    assert loaded_backend.delete_episode(episode) == 8
    assert loaded_backend.count() == len(corpus) - 8
    assert loaded_backend.fetch(mine) == []
    for leg in ALL_LEGS:
        assert not (set(ids_of(loaded_backend.recall(make_request(leg)))) & set(mine)), leg
    assert (
        loaded_backend.recall(
            make_request("param_only", hard_filters=[f_eq("episode_id", episode)])
        )
        == []
    )
    assert loaded_backend.delete_episode(episode) == 0
    assert loaded_backend.delete_episode("01JDK3M9Q2R7T5V8X1ZB4C9999") == 0
    assert loaded_backend.count() == len(corpus) - 8


def test_delete_episode_leaves_other_episodes_intact(loaded_backend: IndexBackend) -> None:
    corpus = standard_corpus()
    loaded_backend.delete_episode(corpus[0].episode_id)
    rest = [d for d in corpus if d.episode_id != corpus[0].episode_id]
    got = loaded_backend.fetch([d.segment_id for d in rest])
    assert len(got) == len(rest)
    assert_membership(loaded_backend, make_request("param_only"), rest)


def test_documents_survive_close_and_reopen(
    open_backend: OpenBackend, backend_spec: BackendSpec
) -> None:
    """Durability: a closed and reopened index (``create=False``) serves identical data,
    including the effect of an earlier ``delete_episode``."""
    corpus = standard_corpus()
    first = open_backend(name="persist")
    feed_ok(first, corpus)
    first.delete_episode(corpus[8].episode_id)
    survivors = [d for d in corpus if d.episode_id != corpus[8].episode_id]
    before = {leg: first.recall(make_request(leg, k=30)) for leg in ALL_LEGS}
    first.close()
    second = open_backend(name="persist", create=False)
    assert second.count() == len(survivors)
    assert second.fetch([corpus[8].segment_id]) == []
    assert len(second.fetch([d.segment_id for d in survivors])) == len(survivors)
    for leg in ALL_LEGS:
        again = second.recall(make_request(leg, k=30))
        if leg.startswith("ann_") and not backend_spec.exact_ann:
            continue
        assert ids_of(again) == ids_of(before[leg]), leg
        assert [h.score for h in again] == pytest.approx([h.score for h in before[leg]], rel=1e-6)


def test_close_is_idempotent(open_backend: OpenBackend) -> None:
    backend = open_backend()
    backend.close()
    backend.close()


# ===== 9. dims / manifest =============================================================
_VECTOR_FIELDS = (
    "text_emb",
    "video_emb_wrist",
    "video_emb_third_person",
    "motion_sensor_emb_canonical",
    "motion_sensor_emb_robot",
)


def _doc_with_dims(n: int, field: str, dim: int) -> SegmentDocument:
    over: dict[str, object] = {f"vectors.{field}": [0.5] * dim}
    return make_doc(n, overrides=over)


@pytest.mark.parametrize("delta", [-1, 1])
@pytest.mark.parametrize("field", _VECTOR_FIELDS)
def test_feed_rejects_documents_whose_vector_dims_disagree_with_the_manifest(
    open_backend: OpenBackend, field: str, delta: int
) -> None:
    """A wrong-dimension vector (too short or too long, any of the five fields) means the
    document is NOT indexed, ``n_failed`` counts it, and ``errors`` has one message per bad
    document; good documents of the same batch are indexed (never truncated or padded)."""
    backend = open_backend()
    dim = dims_of()[field]
    bad = [_doc_with_dims(10, field, dim + delta), _doc_with_dims(11, field, dim + delta)]
    good = [make_doc(i) for i in range(3)]
    report = backend.feed([good[0], bad[0], good[1], bad[1], good[2]])
    assert (report.n_docs, report.n_failed) == (3, 2)
    assert len(report.errors) == 2 and all(isinstance(e, str) and e for e in report.errors)
    assert backend.count() == 3
    assert backend.fetch([b.segment_id for b in bad]) == []
    for leg in ALL_LEGS:
        assert not (set(ids_of(backend.recall(make_request(leg)))) & {b.segment_id for b in bad}), (
            leg
        )


def test_rejected_document_does_not_replace_an_existing_one(open_backend: OpenBackend) -> None:
    """AMBIGUITY A9: a failed upsert leaves the previously indexed version in place."""
    backend = open_backend()
    original = make_doc(1, overrides={"auto_caption_en": "zorblax beta gamma"})
    feed_ok(backend, [original])
    broken = clone_with(original, {"auto_caption_en": "quuxtor beta gamma"})
    broken = broken.model_copy(
        update={
            "vectors": broken.vectors.model_copy(
                update={"text_emb": [0.5] * (dims_of()["text_emb"] + 1)}
            )
        }
    )
    report = backend.feed([broken])
    assert (report.n_docs, report.n_failed) == (0, 1)
    assert backend.count() == 1
    (kept,) = backend.fetch([original.segment_id])
    assert kept.auto_caption_en == "zorblax beta gamma"
    hits = backend.recall(make_request("bm25f", plan=make_plan(lexical_query="zorblax")))
    assert ids_of(hits) == [original.segment_id]


def test_feed_rejects_vector_fields_missing_from_the_manifest(open_backend: OpenBackend) -> None:
    """A vector field the manifest does not declare (here the robot embedding) is a manifest
    disagreement: that document is rejected, documents without it are indexed."""
    backend = open_backend(drop_vector_field(base_manifest(), "motion_sensor_emb_robot"))
    with_robot = make_doc(
        1,
        overrides={"vectors.motion_sensor_emb_robot": [0.5] * dims_of()["motion_sensor_emb_robot"]},
    )
    without = make_doc(2)
    report = backend.feed([with_robot, without])
    assert (report.n_docs, report.n_failed) == (1, 1) and len(report.errors) == 1
    assert backend.count() == 1 and backend.fetch([with_robot.segment_id]) == []


def _mismatches() -> dict[str, tuple[IndexManifest, IndexManifest]]:
    m = base_manifest()
    return {
        "revision": (m, replace_vector_field(m, "text_emb", revision="other-rev")),
        "model": (m, replace_vector_field(m, "video_emb_wrist", model="other-model")),
        "provider": (
            m,
            replace_vector_field(m, "motion_sensor_emb_canonical", provider="hf_local"),
        ),
        "dims": (m, replace_vector_field(m, "video_emb_third_person", dims=9)),
        "dtype": (m, replace_vector_field(m, "text_emb", dtype=VectorDType.float32)),
        "feature_spec_hash": (m, m.model_copy(update={"feature_spec_hash": "0" * 64})),
        "schema_version": (m, m.model_copy(update={"schema_version": m.schema_version + 1})),
        "field_removed": (m, drop_vector_field(m, "motion_sensor_emb_robot")),
        "field_added": (drop_vector_field(m, "motion_sensor_emb_robot"), m),
    }


@pytest.mark.parametrize("create", [False, True])
@pytest.mark.parametrize("kind", list(_mismatches()))
def test_factory_refuses_a_mismatching_manifest(
    open_backend: OpenBackend, kind: str, create: bool
) -> None:
    """Invariant 12 / G2 gate item 'manifest mismatch is refused': provider, model, revision,
    dims, dtype, FEATURE_SPEC hash, schema version and the set of vector fields are all
    compared on open (AMBIGUITY A12 for ``create=True`` on an existing index)."""
    stored, requested = _mismatches()[kind]
    backend = open_backend(stored, name="mm")
    feed_ok(backend, [make_doc(i) for i in range(3)])
    backend.close()
    with pytest.raises(ManifestMismatchError):
        open_backend(requested, name="mm", create=create)


def test_factory_ignores_informational_manifest_fields(open_backend: OpenBackend) -> None:
    m = base_manifest()
    backend = open_backend(m, name="info")
    feed_ok(backend, [make_doc(i) for i in range(3)])
    backend.close()
    other = m.model_copy(update={"corpus_name": "another-corpus", "segment_count": 12345})
    reopened = open_backend(other, name="info", create=False)
    assert reopened.count() == 3
    reopened.manifest().assert_compatible(m)


def test_factory_create_false_on_missing_index_raises_file_not_found(
    open_backend: OpenBackend,
) -> None:
    with pytest.raises(FileNotFoundError):
        open_backend(name="does-not-exist", create=False)


def test_factory_create_true_opens_an_existing_compatible_index(open_backend: OpenBackend) -> None:
    """AMBIGUITY A12: ``create=True`` never wipes an existing compatible index."""
    backend = open_backend(name="again")
    feed_ok(backend, [make_doc(i) for i in range(4)])
    backend.close()
    assert open_backend(name="again", create=True).count() == 4


def test_manifest_accessor_and_check_manifest_compatible(open_backend: OpenBackend) -> None:
    m = base_manifest()
    backend = open_backend(m)
    feed_ok(backend, [make_doc(i) for i in range(3)])
    backend.manifest().assert_compatible(m)
    check_manifest_compatible(backend, m)
    assert backend.count() == 3  # exact; manifest().segment_count is advisory
    for kind, (_, requested) in _mismatches().items():
        if kind == "field_added":
            continue
        with pytest.raises(ManifestMismatchError):
            check_manifest_compatible(backend, requested)


def test_backend_never_embeds_text_and_refuses_unresolved_ann_vectors(
    shared_backend: IndexBackend,
) -> None:
    """ADR-0010: the request carries the resolved vector. A plan holding ``embed_text`` for the
    key must not be turned into a vector by the backend: an ANN request whose ``vector`` is
    missing (built with ``model_construct``, bypassing the validator) raises (AMBIGUITY A13)."""
    plan = make_plan(
        lexical_query="omega",
        vector_queries=(
            VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text="grasp the cylinder"),
        ),
    )
    unresolved = RecallRequest.model_construct(
        channel=RecallChannel.ann_text,
        k=5,
        plan=plan,
        vector_key=QueryVectorKey.text_to_text_emb,
        vector=None,
        sax_tokens={},
    )
    with pytest.raises((ValueError, TypeError)):
        shared_backend.recall(unresolved)
    with pytest.raises(ValueError):
        RecallRequest(
            channel=RecallChannel.ann_text,
            k=5,
            plan=plan,
            vector_key=QueryVectorKey.text_to_text_emb,
            vector=None,
        )


# ===== 10. thread safety ==============================================================
def test_concurrent_recalls_return_identical_results(shared_backend: IndexBackend) -> None:
    requests = {leg: make_request(leg, k=25) for leg in ALL_LEGS}
    baseline = {leg: shared_backend.recall(r) for leg, r in requests.items()}

    def work(_: int) -> dict[str, list[ScoredId]]:
        return {leg: shared_backend.recall(r) for leg, r in requests.items()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(work, range(24)))
    assert all(r == baseline for r in results)
    ids = [d.segment_id for d in standard_corpus()][:30]
    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = [f.result() for f in [pool.submit(shared_backend.fetch, ids) for _ in range(16)]]
    assert all([d.segment_id for d in f] == ids for f in fetched)


def test_recall_and_fetch_during_feed_see_whole_documents(open_backend: OpenBackend) -> None:
    """``feed`` concurrent with ``recall`` / ``fetch`` is atomic per document: a reader sees
    version 0 or version 1 of a document, never a mixture of fields or vectors, never a crash,
    never a duplicate id."""
    d = dims_of()
    n = 12

    def version(v: int) -> list[SegmentDocument]:
        word = ("zorblax", "quuxtor")[v]
        sign = (1.0, -1.0)[v]
        vec = [sign] + [0.0] * (d["text_emb"] - 1)
        return [
            make_doc(
                i,
                overrides={
                    "auto_caption_en": f"{word} beta gamma",
                    "params.task_type": f"task{word}",
                    "params.object_mass_kg": 1.0 + v,
                    "event_sequence_tokens": (f"{A} {B}", f"{B} {A}")[v],
                    "vectors.text_emb": vec,
                },
            )
            for i in range(n)
        ]

    versions = [version(0), version(1)]  # built up front: keep the writer's loop I/O only
    backend = open_backend()
    feed_ok(backend, versions[0])
    ids = [x.segment_id for x in versions[0]]
    stop = threading.Event()
    failures: list[BaseException] = []
    iterations = [0]
    probe = make_request("bm25f", plan=make_plan(lexical_query="zorblax quuxtor"), k=100)
    ann = make_request(
        "ann_text:text_to_text_emb", k=100, vector=[1.0] + [0.0] * (d["text_emb"] - 1)
    )

    def check_doc(doc: SegmentDocument) -> None:
        tag = 0 if doc.auto_caption_en.startswith("zorblax") else 1
        assert doc.params.task_type == ("taskzorblax", "taskquuxtor")[tag]
        assert doc.params.object_mass_kg == 1.0 + tag
        assert doc.event_sequence_tokens == (f"{A} {B}", f"{B} {A}")[tag]
        assert doc.vectors.text_emb[0] == pytest.approx((1.0, -1.0)[tag], abs=1e-3)

    def reader() -> None:
        try:
            while not stop.is_set():
                for doc in backend.fetch(ids):
                    check_doc(doc)
                for request in (probe, ann):
                    got = ids_of(backend.recall(request))
                    assert len(got) == len(set(got)) and set(got) <= set(ids)
                iterations[0] += 1
                time.sleep(0.001)  # yield the GIL so that the writer is not starved
        except BaseException as exc:  # reported through ``failures``
            failures.append(exc)

    readers = [threading.Thread(target=reader) for _ in range(3)]
    for t in readers:
        t.start()
    try:
        for i in range(150):
            feed_ok(backend, versions[i % 2])
    finally:
        stop.set()
        for t in readers:
            t.join(timeout=60)
    assert not failures, failures[0]
    assert iterations[0] >= 10, "readers must overlap with the writer"
    assert backend.count() == n
    final = backend.fetch(ids)  # the writer's last batch was version 1 (i = 149)
    assert all(doc.auto_caption_en.startswith("quuxtor") for doc in final)


# ===== 11. NMS compatibility ==========================================================
def _nms(docs: Sequence[SegmentDocument], threshold: float = 0.3) -> list[SegmentDocument]:
    kept: list[SegmentDocument] = []
    for doc in docs:
        span = (doc.start_sec, doc.end_sec)
        if all(
            k.episode_id != doc.episode_id
            or temporal_iou(span, (k.start_sec, k.end_sec)) <= threshold
            for k in kept
        ):
            kept.append(doc)
    return kept


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_returned_ids_hydrate_with_time_spans_for_nms(
    shared_backend: IndexBackend, leg: str
) -> None:
    """L4 applies temporal-IoU NMS to the fetched documents: every recalled id must fetch, in
    order, with ``episode_id`` and ``start_sec < end_sec``; the NMS result has no same-episode
    pair above IoU 0.3."""
    hits = shared_backend.recall(make_request(leg, k=60))
    docs = shared_backend.fetch(ids_of(hits))
    assert [d.segment_id for d in docs] == ids_of(hits)
    assert all(d.end_sec > d.start_sec >= 0.0 for d in docs)
    kept = _nms(docs)
    for i, a in enumerate(kept):
        for b in kept[i + 1 :]:
            if a.episode_id == b.episode_id:
                assert temporal_iou((a.start_sec, a.end_sec), (b.start_sec, b.end_sec)) <= 0.3


def test_backend_does_not_suppress_overlapping_segments_itself(
    shared_backend: IndexBackend, corpus: tuple[SegmentDocument, ...]
) -> None:
    """NMS is L4's job: all eight overlapping sliding windows (stride 0.5 s, IoU 0.6 between
    neighbours) of one episode are returned."""
    episode = corpus[24].episode_id
    hits = shared_backend.recall(
        make_request("param_only", hard_filters=[f_eq("episode_id", episode)])
    )
    docs = shared_backend.fetch(ids_of(hits))
    assert len(docs) == 8
    spans = sorted((d.start_sec, d.end_sec) for d in docs)
    assert temporal_iou(spans[0], spans[1]) > 0.3
    assert len(_nms(docs)) < 8


def test_standard_corpus_dims_match_the_manifest() -> None:
    """Guard of the suite itself: the corpus fits the manifest (no rejection by accident)."""
    d = dims_of()
    for doc in standard_corpus():
        for name in _VECTOR_FIELDS:
            vec: list[float] | None = getattr(doc.vectors, name)
            if vec is not None:
                assert len(vec) == d[name]


# ===== 12. list field mjcf_entities (ADR-0021 D-8) =====================================
E = "mjcf_entities"
ENTITY_LEXICAL_QUERY = "episode box"
"""Every fixture caption holds ``episode``: bm25f membership is decided by the filters."""
GRASPED = "GRASP_ACQUIRED"


def entity_corpus() -> tuple[SegmentDocument, ...]:
    """The Phase 6 fixture corpus plus the two documents with confusable names."""
    return (*p6_corpus(), *confusable_segments())


def entity_request(
    leg: str, *, k: int = 1000, hard_filters: Sequence[RangeFilter] = (), **plan: Any
) -> RecallRequest:
    """A request whose lexical, event and SAX inputs match many fixture documents."""
    return make_request(
        leg,
        k=k,
        hard_filters=hard_filters,
        lexical_query=ENTITY_LEXICAL_QUERY,
        event_query=event_query(C, GRASPED, max_gap=2),
        **plan,
    )


@pytest.fixture(scope="module")
def entity_backend(
    backend_spec: BackendSpec, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[IndexBackend]:
    """READ-ONLY backend holding :func:`entity_corpus` (never mutate)."""
    path = tmp_path_factory.mktemp("entity_index")
    backend = backend_spec.factory(uri_from_local_path(path / "idx"), base_manifest(), create=True)
    feed_ok(backend, entity_corpus())
    yield backend
    backend.close()


def _entity_cases() -> list[tuple[str, tuple[RangeFilter, ...]]]:
    return [
        ("eq_target", (f_eq(E, "object_box"),)),
        ("eq_surface", (f_eq(E, "table_top"),)),
        ("eq_part", (f_eq(E, "bin"),)),
        ("eq_rare_part", (f_eq(E, "distractor_5"),)),
        ("in_targets", (f_in(E, "object_sphere", "object_capsule"),)),
        ("in_parts", (f_in(E, "bin", "shelf_board", "stack_base_2"),)),
        ("in_with_absent_name", (f_in(E, "object_ellipsoid", "object_torus"),)),
        ("two_anded", (f_eq(E, "table_top"), f_in(E, "obstacle_2", "stack_base_1"))),
        ("two_anded_disjoint", (f_eq(E, "bin"), f_eq(E, "shelf_board"))),
        ("with_scalar_str", (f_eq(E, "object_cylinder"), f_eq("params.robot_model", "ur5e_2f85"))),
        ("with_scalar_bool", (f_in(E, "obstacle_1", "bin"), f_eq("params.task_success", False))),
        (
            "with_scalar_range",
            (f_eq(E, "table_top"), f_range("params.surface_friction", gte=0.5, lte=1.0)),
        ),
        ("confusable_case", (f_eq(E, "Object_box"),)),
        ("confusable_suffix", (f_eq(E, "object_box_2"),)),
    ]


_EMPTY_ENTITY_CASES = frozenset({"two_anded_disjoint"})


def test_entity_fixture_corpus_fits_the_suite() -> None:
    """Guard of the suite itself: the fixture corpus fits the manifest, every case except the
    contradictory one selects something, and ``mjcf_entities`` is the one list field."""
    assert set(LIST_FILTERABLE_FIELDS) == {E}
    assert dims_of() == dict(FIXTURE_DIMS)
    docs = entity_corpus()
    assert len({d.segment_id for d in docs}) == len(docs)
    for name, filters in _entity_cases():
        n = sum(oracle_passes(d, filters) for d in docs)
        assert (n == 0) == (name in _EMPTY_ENTITY_CASES), name
    # the documents holding only confusable names are outside every object_box selection
    box = f_eq(E, "object_box")
    for doc in confusable_segments():
        assert not oracle_filter(doc, box)
        assert set(doc.mjcf_entities) & set(CONFUSABLE_ENTITIES)


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_entity_filters_are_exact_on_every_channel(entity_backend: IndexBackend, leg: str) -> None:
    """``eq`` = contains, ``in`` = contains any, two list filters ANDed, combined with scalar
    filters, a contradiction gives []: equal to the brute-force oracle on every leg."""
    docs = entity_corpus()
    for name, filters in _entity_cases():
        hits = assert_membership(entity_backend, entity_request(leg, hard_filters=filters), docs)
        if name in _EMPTY_ENTITY_CASES:
            assert hits == [], name
        elif leg in ("param_only", "ann_text:text_to_text_emb", "bm25f", "sax_ngram"):
            assert hits, f"{name}: the case must not be vacuous on {leg}"


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_entity_eq_never_matches_confusable_names(entity_backend: IndexBackend, leg: str) -> None:
    """Whole names, case-sensitive: ``object_box`` matches neither ``object_box_2`` nor
    ``Object_box``; each confusable name matches exactly its own document."""
    confusable = {d.segment_id: d for d in confusable_segments()}
    hits = set(
        ids_of(entity_backend.recall(entity_request(leg, hard_filters=[f_eq(E, "object_box")])))
    )
    assert not hits & set(confusable)
    if leg == "param_only":
        assert hits, "object_box documents exist"
        for sid, doc in confusable.items():
            own = doc.mjcf_entities[0]
            got = entity_backend.recall(entity_request(leg, hard_filters=[f_eq(E, own)]))
            assert ids_of(got) == [sid], own
        lower = entity_backend.recall(entity_request(leg, hard_filters=[f_eq(E, "object_BOX")]))
        assert lower == []


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_entity_absent_from_the_corpus_gives_empty_result(
    entity_backend: IndexBackend, leg: str
) -> None:
    for rf in (
        f_eq(E, "object_torus"),
        f_in(E, "no_such_part", "Table_top", "TABLE_TOP"),
        f_eq(E, "object"),  # a token of the analysed entity text, never a whole name
        f_eq(E, "box"),
    ):
        assert entity_backend.recall(entity_request(leg, hard_filters=[rf])) == [], rf


def _bad_entity_filters() -> list[RangeFilter]:
    return [
        RangeFilter.model_construct(field=E, gte=1.0),
        RangeFilter.model_construct(field=E, lte=1.0),
        RangeFilter.model_construct(field=E, gte=0.0, lte=1.0),
        RangeFilter.model_construct(field=E, gte=1.0, eq="bin"),  # a range next to a value
        RangeFilter.model_construct(field=E, lte=1.0, in_=("bin",)),
        RangeFilter.model_construct(field=E, eq=3),
        RangeFilter.model_construct(field=E),  # no condition at all
    ]


def test_entity_range_filters_are_refused_by_the_schema() -> None:
    for kw in ({"gte": 1.0}, {"lte": 1.0}, {"eq": 3}, {"eq": "has space"}, {"eq": ""}):
        with pytest.raises(ValueError):
            RangeFilter.model_validate({"field": E, **kw})
    with pytest.raises(ValueError):
        SoftBoost(filter=f_eq(E, "bin"))


def _plan_with(bad: RangeFilter) -> ParsedSearchPlan:
    return ParsedSearchPlan.model_construct(
        hard_filters=(f_eq(E, "table_top"), bad),
        soft_boosts=(),
        lexical_query=ENTITY_LEXICAL_QUERY,
        event_query=event_query(C, GRASPED),
        vector_queries=(),
        ts_query_waveform=None,
    )


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_unknown_list_operation_raises_value_error_on_every_channel(
    entity_backend: IndexBackend, leg: str
) -> None:
    """``gte`` / ``lte`` (and a non-``str`` value or no condition) on the list field raise
    ``ValueError`` on every channel (the ``RangeFilter`` validator was bypassed)."""
    for bad in _bad_entity_filters():
        with pytest.raises(ValueError):
            entity_backend.recall(make_request(leg, plan=_plan_with(bad)))


def test_unknown_list_operation_raises_value_error_on_an_empty_index(
    empty_backend: IndexBackend,
) -> None:
    for leg in ALL_LEGS:
        for bad in _bad_entity_filters():
            with pytest.raises(ValueError):
                empty_backend.recall(make_request(leg, plan=_plan_with(bad)))


def test_soft_boost_on_the_list_field_raises_value_error(entity_backend: IndexBackend) -> None:
    """Soft boosts are scalar (ADR-0021 D-8); a bypassed one on ``mjcf_entities`` raises."""
    boost = SoftBoost.model_construct(filter=f_eq(E, "bin"), weight=1.0)
    plan = ParsedSearchPlan.model_construct(
        hard_filters=(),
        soft_boosts=(boost,),
        lexical_query=None,
        event_query=None,
        vector_queries=(),
        ts_query_waveform=None,
    )
    with pytest.raises(ValueError):
        entity_backend.recall(make_request("param_only", plan=plan))


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_entity_filter_is_applied_before_top_k(entity_backend: IndexBackend, leg: str) -> None:
    """A rare entity still fills ``k`` when enough documents hold it. On the legs whose scores do
    not depend on the corpus statistics (ANN, ``param_only``) the filtered top-k is exactly the
    unfiltered ranking restricted to the holders, with unchanged scores."""
    docs = entity_corpus()
    n_checked = 0
    for rf in (
        f_eq(E, "distractor_5"),
        f_eq(E, "object_ellipsoid"),
        f_in(E, "bin", "shelf_board"),
        f_eq(E, "stack_base_2"),
    ):
        members = oracle_members(entity_request(leg, hard_filters=[rf]), docs)
        if len(members) < 2:
            continue
        k = len(members) - 1
        hits = entity_backend.recall(entity_request(leg, k=k, hard_filters=[rf]))
        assert_wellformed(hits, k)
        assert len(hits) == k and set(ids_of(hits)) <= members, rf
        n_checked += 1
        if leg == "param_only" or leg.startswith("ann_"):
            full = entity_backend.recall(entity_request(leg))
            restricted = [h for h in full if h.segment_id in members][:k]
            assert ids_of(hits) == ids_of(restricted), rf
            for got, want in zip(hits, restricted, strict=True):
                assert got.score == pytest.approx(want.score, abs=1e-9)
    if leg in ("param_only", "bm25f", "ann_text:text_to_text_emb"):
        assert n_checked >= 3


def _random_entity_filters(
    rng: np.random.Generator, names: Sequence[str]
) -> tuple[RangeFilter, ...]:
    out: list[RangeFilter] = []
    for _ in range(int(rng.integers(1, 3))):
        if rng.random() < 0.5:
            out.append(f_eq(E, str(rng.choice(names))))
        else:
            picks = {str(rng.choice(names)) for _ in range(int(rng.integers(2, 4)))}
            out.append(f_in(E, *sorted(picks)))
    kind = int(rng.integers(0, 5))
    if kind == 0:
        out.append(f_eq("params.robot_model", str(rng.choice(["franka_panda", "ur5e_2f85"]))))
    elif kind == 1:
        out.append(f_eq("params.task_success", bool(rng.random() < 0.5)))
    elif kind == 2:
        out.append(f_range("params.surface_friction", gte=float(rng.choice([0.3, 0.6, 0.7]))))
    elif kind == 3:
        out.append(f_in("params.task_type", "stack", "cluttered_pick", "pick_and_place"))
    return tuple(out)


@pytest.mark.parametrize("leg", ALL_LEGS)
def test_random_entity_filters_agree_with_brute_force(
    entity_backend: IndexBackend, leg: str
) -> None:
    """60 seeded random combinations of list and scalar filters: membership equals the oracle
    on every leg (never an out-of-filter document, never a missing in-filter one)."""
    docs = entity_corpus()
    names = sorted({e for d in docs for e in d.mjcf_entities} | {"object_torus"})
    rng = np.random.default_rng(2021)
    n_selective = 0
    for _ in range(60):
        filters = _random_entity_filters(rng, names)
        assert_membership(entity_backend, entity_request(leg, hard_filters=filters), docs)
        n_selective += 0 < sum(oracle_passes(d, filters) for d in docs) < len(docs)
    assert n_selective >= 20, "random filters were too degenerate to be meaningful"


def _check_entity_membership(backend: IndexBackend, docs: Sequence[SegmentDocument]) -> None:
    filters = (
        f_eq(E, "object_box"),
        f_eq(E, "object_sphere"),
        f_eq(E, "bin"),
        f_eq(E, "object_box_2"),
        f_eq(E, "table_top"),
        f_in(E, "stack_base_1", "distractor_5"),
    )
    for leg in ("param_only", "ann_text:text_to_text_emb", "bm25f", "event_phrase"):
        for rf in filters:
            assert_membership(backend, entity_request(leg, hard_filters=[rf]), docs)


def test_entity_membership_follows_upsert_delete_and_reopen(open_backend: OpenBackend) -> None:
    """Upserts that change the entity list, deletes and ``delete_episode`` keep the membership
    exact; after close and reopen (membership re-derived from the stored documents) too."""
    current = {d.segment_id: d for d in entity_corpus()}
    backend = build(open_backend, list(current.values()), name="ent")
    _check_entity_membership(backend, list(current.values()))

    boxes = [d for d in current.values() if "object_box" in d.mjcf_entities]
    bins = [d for d in current.values() if "bin" in d.mjcf_entities]
    changed = [
        clone_with(boxes[0], {"mjcf_entities": ["object_sphere", "table_top", "bin"]}),
        clone_with(bins[0], {"mjcf_entities": ["object_box_2", "table_top"]}),
        clone_with(boxes[1], {"mjcf_entities": []}),
    ]
    feed_ok(backend, changed)
    current.update({d.segment_id: d for d in changed})
    _check_entity_membership(backend, list(current.values()))

    rare = next(d for d in current.values() if "distractor_5" in d.mjcf_entities)
    assert backend.delete([rare.segment_id]) == 1
    del current[rare.segment_id]
    stacked = next(d for d in current.values() if "stack_base_1" in d.mjcf_entities)
    removed = backend.delete_episode(stacked.episode_id)
    assert removed == sum(d.episode_id == stacked.episode_id for d in current.values())
    current = {k: d for k, d in current.items() if d.episode_id != stacked.episode_id}
    _check_entity_membership(backend, list(current.values()))

    backend.close()
    reopened = open_backend(name="ent", create=False)
    assert reopened.count() == len(current)
    _check_entity_membership(reopened, list(current.values()))
