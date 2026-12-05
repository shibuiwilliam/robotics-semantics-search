"""What the contract suite does not cover, on a real Vespa server (ADR-0014).

Exact BM25 statistics against a float64 oracle, per-index isolation, a differential run against
the local backend, server limits, hostile strings and numbers, the location life cycle and the
reader / writer lock.

Run: ``pytest tests/integration/test_vespa_backend_live.py -m vespa`` (under the heavy lock).
"""

from __future__ import annotations

import json
import math
import shutil
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.index._local.text import analyze_sax, analyze_text, japanese_field_text
from robosearch.index._vespa import app, deploy
from robosearch.index._vespa.client import PyvespaTransport
from robosearch.index._vespa.config import VespaBackendConfig
from robosearch.index._vespa.encoding import MAX_SEGMENT_ID_BYTES
from robosearch.index._vespa.layout import META_NAMESPACE, META_SCHEMA
from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import IndexLockedError, LocalIndexBackendFactory
from robosearch.index.vespa_backend import (
    IndexNotOwnedError,
    VespaIndexBackend,
    VespaIndexBackendFactory,
)
from robosearch.schemas import (
    FILTERABLE_FIELDS,
    SAX_COMPONENT_KEY,
    FilterKind,
    IndexUnavailableError,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    SaxField,
    SegmentDocument,
    SoftBoost,
    uri_from_local_path,
)
from robosearch.settings import Settings, get_settings
from tests.integration.conftest import require_vespa
from tests.integration.contract_support import (
    ALL_LEGS,
    base_manifest,
    event_query,
    make_doc,
    make_plan,
    make_request,
    replace_vector_field,
    standard_corpus,
)

pytestmark = [pytest.mark.integration, pytest.mark.vespa]

BOOSTS = {"task": 3.0, "events": 2.0, "caption": 1.0, "entities": 1.0}
TEST_SCHEMA = "segment_t16_w8_p8_c8_r8"
K1, B = 1.2, 0.75

Opener = Callable[..., VespaIndexBackend]


@pytest.fixture(scope="module", autouse=True)
def server() -> None:
    require_vespa()


@pytest.fixture
def opener(tmp_path: Path) -> Iterator[Opener]:
    """``opener(name="idx", config=None)``; every index is closed and reset afterwards."""
    opened: list[VespaIndexBackend] = []
    names: set[str] = set()

    def _open(name: str = "idx", config: VespaBackendConfig | None = None) -> VespaIndexBackend:
        names.add(name)
        factory = VespaIndexBackendFactory(config)
        backend = factory(uri_from_local_path(tmp_path / name), base_manifest(), create=True)
        opened.append(backend)
        return backend

    yield _open
    for backend in opened:
        backend.close()
    for name in sorted(names):
        VespaIndexBackendFactory().reset(uri_from_local_path(tmp_path / name))


def feed_ok(backend: IndexBackend, docs: Sequence[SegmentDocument]) -> None:
    report = backend.feed(docs)
    assert report.n_failed == 0 and report.n_docs == len(docs), report.errors


# ------------------------------------------------------------------------------ BM25 oracle
def _terms(doc: SegmentDocument) -> dict[str, list[str]]:
    return {
        "task": analyze_text(doc.params.task_type),
        "events": analyze_text(doc.event_sequence_tokens),
        "caption_en": analyze_text(doc.auto_caption_en),
        "caption_ja": analyze_text(japanese_field_text(doc.auto_caption_ja)),
        "entities": analyze_text(" ".join(doc.mjcf_entities)),
        "sax_force": analyze_sax(doc.sax_tokens_force),
        "sax_slip": analyze_sax(doc.sax_tokens_slip),
        "sax_torque": analyze_sax(doc.sax_tokens_torque),
        "sax_ee_vel": analyze_sax(doc.sax_tokens_ee_vel),
    }


class Oracle:
    """BM25 in float64 over exactly the given documents."""

    def __init__(self, docs: Sequence[SegmentDocument]) -> None:
        self.docs = {d.segment_id: _terms(d) for d in docs}

    def field(self, field: str, words: Sequence[str]) -> dict[str, float]:
        n = len(self.docs)
        total = sum(len(t[field]) for t in self.docs.values())
        average = total / n if total else 1.0
        df = {w: sum(w in t[field] for t in self.docs.values()) for w in words}
        out: dict[str, float] = {}
        for sid, terms in self.docs.items():
            counts = Counter(terms[field])
            score = 0.0
            for word in dict.fromkeys(words):
                tf = counts[word]
                if tf:
                    weight = math.log(1.0 + (n - df[word] + 0.5) / (df[word] + 0.5))
                    norm = K1 * (1.0 - B + B * len(terms[field]) / average)
                    score += weight * tf * (K1 + 1.0) / (tf + norm)
            out[sid] = score
        return out

    def bm25f(self, text: str) -> dict[str, dict[str, float]]:
        words = analyze_text(text)
        ja = analyze_text(japanese_field_text(text))
        task = self.field("task", words)
        events = self.field("events", words)
        en = self.field("caption_en", words)
        jp = self.field("caption_ja", ja)
        entities = self.field("entities", words)
        return {
            sid: {
                "task": task[sid],
                "events": events[sid],
                "caption": en[sid] + jp[sid],
                "entities": entities[sid],
            }
            for sid in self.docs
        }


def _lexical_corpus() -> list[SegmentDocument]:
    docs = list(standard_corpus()[:150])
    japanese = ("力覚スパイクの直後に滑った", "把持して持ち上げた", "円柱が落下した", "ベータ")
    for i in range(60):
        docs.append(
            make_doc(
                400 + i,
                overrides={
                    "auto_caption_en": " ".join(["omega"] * (i % 5) + ["theta", f"w{i % 7}"]),
                    "auto_caption_ja": japanese[i % len(japanese)],
                    "event_sequence_tokens": "FORCE_SPIKE_Z TANGENTIAL_SLIP" if i % 2 else "",
                },
            )
        )
    return docs


QUERIES = (
    "omega theta",
    "alpha cylinder polishing",
    "force spike slip",
    "力覚 滑り 円柱",
    "w3 ur5e",
)


def assert_bm25f(backend: IndexBackend, oracle: Oracle, query: str) -> None:
    request = RecallRequest(
        channel=RecallChannel.bm25f, k=1000, plan=make_plan(lexical_query=query)
    )
    hits = backend.recall(request)
    want = oracle.bm25f(query)
    totals = {s: sum(BOOSTS[c] * v for c, v in comp.items()) for s, comp in want.items()}
    assert {h.segment_id for h in hits} == {s for s, v in totals.items() if v > 0.0}, query
    for h in hits:
        assert h.score == pytest.approx(totals[h.segment_id], abs=1e-9)
        for name, value in want[h.segment_id].items():
            assert h.components[name] == pytest.approx(value, abs=1e-9)
    assert [h.segment_id for h in hits] == sorted(
        (h.segment_id for h in hits),
        key=lambda s: (-next(x.score for x in hits if x.segment_id == s), s),
    )


def test_bm25f_equals_float64_with_statistics_of_this_index_only(opener: Opener) -> None:
    docs = _lexical_corpus()
    backend = opener("idx")
    feed_ok(backend, docs)
    oracle = Oracle(docs)
    for query in QUERIES:
        assert_bm25f(backend, oracle, query)
    # another index in the same schema changes nothing (native bm25() would)
    noise = [make_doc(900 + i, overrides={"auto_caption_en": "omega " * 30}) for i in range(80)]
    feed_ok(opener("noise"), noise)
    for query in QUERIES:
        assert_bm25f(backend, oracle, query)
    # a hard filter changes membership, never a score (A10)
    keep = [d.segment_id for d in docs[::3]]
    flt = RangeFilter.model_validate({"field": "segment_id", "in": keep})
    plan = make_plan(lexical_query="omega theta", hard_filters=[flt])
    some = backend.recall(RecallRequest(channel=RecallChannel.bm25f, k=1000, plan=plan))
    totals = oracle.bm25f("omega theta")
    assert some and {h.segment_id for h in some} <= set(keep)
    for h in some:
        assert h.components["caption"] == pytest.approx(totals[h.segment_id]["caption"], abs=1e-9)


def test_statistics_follow_deletes_and_replacements(opener: Opener) -> None:
    docs = _lexical_corpus()
    backend = opener()
    feed_ok(backend, docs)
    assert_bm25f(backend, Oracle(docs), "omega theta")  # fills the cache
    gone = {d.segment_id for d in docs[::4]}
    assert backend.delete(sorted(gone)) == len(gone)
    live = [d for d in docs if d.segment_id not in gone]
    assert_bm25f(backend, Oracle(live), "omega theta")
    changed = make_doc(401, overrides={"auto_caption_en": "omega " * 12})
    assert changed.segment_id in {d.segment_id for d in live}
    feed_ok(backend, [changed])
    live = [changed if d.segment_id == changed.segment_id else d for d in live]
    assert_bm25f(backend, Oracle(live), "omega theta")


def test_sax_equals_float64(opener: Opener) -> None:
    docs = list(standard_corpus())
    backend = opener()
    feed_ok(backend, docs)
    oracle = Oracle(docs)
    tokens = {SaxField.force: "aaa abc bca", SaxField.torque: "FLAT_0", SaxField.ee_vel: "ccc"}
    hits = backend.recall(
        RecallRequest(
            channel=RecallChannel.sax_ngram,
            k=1000,
            plan=make_plan(lexical_query="x"),
            sax_tokens=tokens,
        )
    )
    want = {f: oracle.field(f"sax_{f.value}", analyze_sax(t)) for f, t in tokens.items()}
    members = {s for s in oracle.docs if any(want[f][s] > 0.0 for f in tokens)}
    assert {h.segment_id for h in hits} == members and members
    for h in hits:
        assert set(h.components) == {SAX_COMPONENT_KEY[f] for f in tokens}
        for f in tokens:
            assert h.components[SAX_COMPONENT_KEY[f]] == pytest.approx(
                want[f][h.segment_id], abs=1e-9
            )
        assert h.score == pytest.approx(sum(h.components.values()), abs=1e-9)


# ------------------------------------------------------------------------------ differential
def test_non_lexical_channels_agree_with_the_local_backend(opener: Opener, tmp_path: Path) -> None:
    docs = list(standard_corpus())
    remote = opener()
    feed_ok(remote, docs)
    with LocalIndexBackendFactory()(
        uri_from_local_path(tmp_path / "local"), base_manifest(), create=True
    ) as local:  # pyright: ignore[reportGeneralTypeIssues]
        feed_ok(local, docs)
        rng = np.random.default_rng(5)
        boosts = (
            SoftBoost(filter=RangeFilter(field="params.ctrl_mode", eq="torque"), weight=0.1),
            SoftBoost(filter=RangeFilter(field="params.object_mass_kg", gte=2.5), weight=0.2),
            SoftBoost(
                filter=RangeFilter.model_validate(
                    {
                        "field": "sensor_stats.sensor_snr_db",
                        "in": [docs[3].sensor_stats.sensor_snr_db],
                    }
                ),
                weight=0.7,
            ),
            SoftBoost(filter=RangeFilter(field="params.task_success", eq=False), weight=0.3),
        )
        for k in (1, 17, 1000):
            request = make_request("param_only", k=k, soft_boosts=boosts)
            assert remote.recall(request) == local.recall(request)
        vocabulary = ("CONTACT_START", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "GRASP_LOSS")
        for _ in range(60):
            tokens = tuple(str(rng.choice(vocabulary)) for _ in range(int(rng.integers(1, 5))))
            query = event_query(
                *tokens, max_gap=int(rng.integers(0, 4)), ordered=bool(rng.random() < 0.5)
            )
            request = make_request(
                "event_phrase", k=int(rng.integers(1, 200)), plan=make_plan(event_query=query)
            )
            assert remote.recall(request) == local.recall(request), query
        for leg in (x for x in ALL_LEGS if x.startswith("ann_")):
            for seed in range(3):
                request = make_request(leg, k=25, seed=seed)
                assert remote.recall(request) == local.recall(request), leg  # bit for bit
        assert remote.fetch([d.segment_id for d in docs]) == local.fetch(
            [d.segment_id for d in docs]
        )


def test_param_only_orders_scores_one_ulp_apart(opener: Opener) -> None:
    """The sort on the rank score keeps double precision: a higher score beats a smaller id."""
    backend = opener()
    low = make_doc(1, overrides={"params.ctrl_mode": "position"})
    high = make_doc(2, overrides={"params.ctrl_mode": "torque"})
    feed_ok(backend, [low, high])
    assert low.segment_id < high.segment_id
    boosts = (
        SoftBoost(filter=RangeFilter(field="params.ctrl_mode", eq="position"), weight=1.0),
        SoftBoost(
            filter=RangeFilter(field="params.ctrl_mode", eq="torque"),
            weight=math.nextafter(1.0, 2.0),
        ),
    )
    for k in (1, 2):
        hits = backend.recall(make_request("param_only", k=k, soft_boosts=boosts))
        assert hits[0].segment_id == high.segment_id
        assert hits[0].score == math.nextafter(1.0, 2.0)


def test_sixteen_boosts_are_summed_exactly_in_plan_order(opener: Opener) -> None:
    backend = opener()
    docs = list(standard_corpus()[:40])
    feed_ok(backend, docs)
    weights = [0.1 * (i + 1) + 1e-13 * i for i in range(16)]
    boosts = tuple(
        SoftBoost(filter=RangeFilter(field="params.object_mass_kg", gte=0.3 * i), weight=w)
        for i, w in enumerate(weights)
    )
    hits = backend.recall(make_request("param_only", soft_boosts=boosts))
    for h in hits:
        mass = next(d for d in docs if d.segment_id == h.segment_id).params.object_mass_kg
        total = 0.0
        for i, w in enumerate(weights):
            if mass >= 0.3 * i:
                total += w
        assert h.score == total


# ------------------------------------------------------------------------------ hostile values
HOSTILE = (
    "Pickplace",
    "pickplace",
    " lead",
    "trail ",
    " ",
    "<5",
    "[1;2]",
    "a*",
    "%",
    "^a$",
    'quo"te',
    "back\\slash",
    '\\"',
    "new\nline",
    "tab\there",
    "cr\rlf",
    "'",
    "a=b",
    "ベータ",
    "\u00e9",
    "e\u0301",
    "\U0001f916",
    "\u2028",
    "\x7f",
    "\ufdef",
    "x" * 20_000,
)


def test_hostile_strings_filter_and_boost_exactly(opener: Opener) -> None:
    backend = opener()
    docs = [make_doc(i, overrides={"params.robot_model": s}) for i, s in enumerate(HOSTILE)]
    feed_ok(backend, docs)
    for doc, text in zip(docs, HOSTILE, strict=True):
        for flt in (
            RangeFilter(field="params.robot_model", eq=text),
            RangeFilter.model_validate({"field": "params.robot_model", "in": [text, "nobody"]}),
        ):
            hits = backend.recall(make_request("param_only", hard_filters=[flt]))
            assert [h.segment_id for h in hits] == [doc.segment_id], repr(text[:30])
        boosted = backend.recall(
            make_request("param_only", k=1, soft_boosts=[SoftBoost(filter=flt, weight=2.0)])
        )
        assert (boosted[0].segment_id, boosted[0].score) == (doc.segment_id, 2.0), repr(text[:30])
    back = backend.fetch([d.segment_id for d in docs])
    assert [d.params.robot_model for d in back] == list(HOSTILE)


def test_unholdable_documents_are_counted_and_never_altered(opener: Opener) -> None:
    backend = opener()
    good = make_doc(1, overrides={"auto_caption_en": "zorblax \x01 control in a caption"})
    bad = [
        make_doc(2, overrides={"params.robot_model": "nul\x00"}),
        make_doc(3, overrides={"params.task_type": "non\ufffechar"}),
        make_doc(4, overrides={"segment_id": "s" * (MAX_SEGMENT_ID_BYTES + 1)}),
    ]
    report = backend.feed([good, *bad])
    assert (report.n_docs, report.n_failed, backend.count()) == (1, 3, 1)
    assert backend.fetch([d.segment_id for d in bad]) == []
    assert backend.fetch([good.segment_id])[0].auto_caption_en == good.auto_caption_en
    for text in ("nul\x00", "non\ufffechar", ""):
        flt = RangeFilter(field="params.robot_model", eq=text)
        assert backend.recall(make_request("param_only", hard_filters=[flt])) == []
    assert backend.delete([bad[0].segment_id, bad[2].segment_id]) == 0


def test_the_longest_accepted_segment_id_works_end_to_end(opener: Opener) -> None:
    backend = opener()
    long_a = make_doc(1, overrides={"segment_id": "a" * (MAX_SEGMENT_ID_BYTES - 1) + "b"})
    long_b = make_doc(2, overrides={"segment_id": "a" * (MAX_SEGMENT_ID_BYTES - 1) + "a"})
    special = make_doc(3, overrides={"segment_id": 'id::x/y?z#%.."q\\ ベータ'})
    feed_ok(backend, [long_a, long_b, special])
    ids = [d.segment_id for d in (long_a, long_b, special)]
    assert [d.segment_id for d in backend.fetch(ids)] == ids
    listed = backend.recall(make_request("param_only"))
    assert [h.segment_id for h in listed] == sorted(ids)
    assert backend.delete(ids) == 3 and backend.count() == 0


def test_numeric_edges(opener: Opener) -> None:
    backend = opener()
    values = [0.0, -0.0, 5e-324, 1e300, 1.7976931348623157e308, 0.1 + 0.2]
    docs = [make_doc(i, overrides={"sensor_stats.sensor_snr_db": v}) for i, v in enumerate(values)]
    docs.append(make_doc(20, overrides={"sensor_stats.sensor_snr_db": -1e300}))
    feed_ok(backend, docs)
    stored = [*values, -1e300]
    for bound in [*stored, math.nextafter(0.3, 1.0), -5e-324]:
        conditions: tuple[tuple[dict[str, Any], list[bool]], ...] = (
            ({"gte": bound}, [v >= bound for v in stored]),
            ({"lte": bound}, [v <= bound for v in stored]),
            ({"eq": bound}, [v == bound for v in stored]),
            ({"in": (bound, 123.5)}, [v in (bound, 123.5) for v in stored]),
        )
        for kw, keep in conditions:
            flt = RangeFilter.model_validate({"field": "sensor_stats.sensor_snr_db", **kw})
            want = sorted(d.segment_id for d, ok in zip(docs, keep, strict=True) if ok)
            hits = backend.recall(make_request("param_only", hard_filters=[flt]))
            assert [h.segment_id for h in hits] == want, (kw, bound)
            boosted = backend.recall(
                make_request("param_only", soft_boosts=[SoftBoost(filter=flt, weight=1.0)])
            )
            assert sorted(h.segment_id for h in boosted if h.score == 1.0) == want, (kw, bound)


def test_every_filterable_field_accepts_a_filter(opener: Opener) -> None:
    backend = opener()
    doc = make_doc(1, overrides={"segment_type": "event_phase", "phase_label": "CONTACT"})
    feed_ok(backend, [doc])
    for path, kind in FILTERABLE_FIELDS.items():
        value: Any = doc
        for part in path.split("."):
            value = getattr(value, part)
        if kind is FilterKind.enum:
            value = str(value)
        flt = RangeFilter(field=path, eq=value)
        hits = backend.recall(make_request("param_only", hard_filters=[flt]))
        assert [h.segment_id for h in hits] == [doc.segment_id], path


def test_very_long_in_lists(opener: Opener) -> None:
    backend = opener()
    docs = list(standard_corpus()[:50])
    feed_ok(backend, docs)
    masses = [d.params.object_mass_kg for d in docs[:5]]
    numbers = [*masses, *(1000.0 + i for i in range(30_000))]
    strings = [d.segment_id for d in docs[:7]] + [f"nobody{i}" for i in range(30_000)]
    for flt, expected in (
        (
            RangeFilter.model_validate({"field": "params.object_mass_kg", "in": numbers}),
            {d.segment_id for d in docs if d.params.object_mass_kg in masses},
        ),
        (
            RangeFilter.model_validate({"field": "segment_id", "in": strings}),
            {d.segment_id for d in docs[:7]},
        ),
    ):
        hits = backend.recall(make_request("param_only", hard_filters=[flt]))
        assert {h.segment_id for h in hits} == expected
    assert backend.delete(strings) == 7


def test_entity_list_filter_on_the_server(opener: Opener) -> None:
    """ADR-0021 D-8 on the live ``entities_set`` attribute: whole names, case-sensitive (also for
    names a word-matching index would split), ``in`` lists of many names, ANDed with scalars."""
    backend = opener()
    names: tuple[list[str], ...] = (
        ["object_box", "table_top"],
        ["object_box_2", "table_top"],
        ["Object_box", "table_top"],
        ["object", "box"],
        ["OBJECT_BOX"],
        [],
    )
    docs = [make_doc(40 + i, overrides={"mjcf_entities": n}) for i, n in enumerate(names)]
    feed_ok(backend, docs)
    by_name = {sid: set(n) for sid, n in zip((d.segment_id for d in docs), names, strict=True)}

    def ids(flt: RangeFilter, *more: RangeFilter) -> list[str]:
        hits = backend.recall(make_request("param_only", hard_filters=[flt, *more]))
        return [h.segment_id for h in hits]

    for value in ("object_box", "object_box_2", "Object_box", "OBJECT_BOX", "object", "box"):
        flt = RangeFilter(field="mjcf_entities", eq=value)
        assert ids(flt) == sorted(s for s, n in by_name.items() if value in n), value
    assert ids(RangeFilter(field="mjcf_entities", eq="object_bo")) == []
    many = [f"part_{i}" for i in range(2_000)] + ["Object_box", "box"]
    flt = RangeFilter.model_validate({"field": "mjcf_entities", "in": many})
    assert ids(flt) == sorted(s for s, n in by_name.items() if n & set(many))
    both = RangeFilter(field="mjcf_entities", eq="table_top")
    assert ids(both, RangeFilter(field="segment_id", eq=docs[1].segment_id)) == [docs[1].segment_id]


def test_event_candidate_limit_is_an_error_on_the_server_too(opener: Opener) -> None:
    backend = opener(config=VespaBackendConfig(max_event_candidates=3))
    feed_ok(
        backend,
        [make_doc(i, overrides={"event_sequence_tokens": "CONTACT_START"}) for i in range(4)],
    )
    request = make_request(
        "event_phrase", k=1, plan=make_plan(event_query=event_query("CONTACT_START"))
    )
    with pytest.raises(IndexUnavailableError, match="4 candidates"):
        backend.recall(request)
    assert backend.delete([make_doc(0).segment_id]) == 1
    assert len(backend.recall(request)) == 1


# ------------------------------------------------------------------------------ life cycle
def raw_count(schema: str, index_id: str) -> int:
    transport = PyvespaTransport(get_settings().vespa_url)
    try:
        root = transport.query(
            {"yql": f'select * from {schema} where index_id contains "{index_id}"', "hits": 0}
        )
    finally:
        transport.close()
    return int(root["fields"]["totalCount"])


def pointer(path: Path) -> dict[str, Any]:
    return json.loads((path / "vespa_index.json").read_text(encoding="utf-8"))


def test_reset_leaves_nothing_on_the_server_and_spares_other_indexes(
    opener: Opener, tmp_path: Path
) -> None:
    first, second = opener("a"), opener("b")
    feed_ok(first, standard_corpus()[:70])
    feed_ok(second, standard_corpus()[:9])
    gone, kept = pointer(tmp_path / "a"), pointer(tmp_path / "b")
    factory = VespaIndexBackendFactory()
    with pytest.raises(IndexLockedError):
        factory.reset(uri_from_local_path(tmp_path / "a"))
    assert first.count() == 70
    first.close()
    factory.reset(uri_from_local_path(tmp_path / "a"))
    assert raw_count(gone["schema"], gone["index_id"]) == 0
    assert raw_count(META_SCHEMA, gone["index_id"]) == 0
    assert raw_count(kept["schema"], kept["index_id"]) == 9 and second.count() == 9
    assert raw_count(META_SCHEMA, kept["index_id"]) == 1


def test_a_lost_meta_document_is_reported_never_an_empty_index(
    opener: Opener, tmp_path: Path
) -> None:
    backend = opener()
    feed_ok(backend, standard_corpus()[:3])
    transport = PyvespaTransport(get_settings().vespa_url)
    index_id = pointer(tmp_path / "idx")["index_id"]
    saved = transport.get(META_NAMESPACE, META_SCHEMA, index_id)
    assert saved is not None
    nothing = RangeFilter(field="params.task_type", eq="no-such-task")
    try:
        assert backend.recall(make_request("param_only", hard_filters=[nothing])) == []
        transport.delete(META_NAMESPACE, META_SCHEMA, index_id)
        # while open: a non-empty answer is served, an empty one is not trusted
        assert backend.count() == 3
        for call in (
            lambda: backend.recall(make_request("param_only", hard_filters=[nothing])),
            lambda: backend.fetch(["no-such-segment"]),
        ):
            with pytest.raises(IndexUnavailableError, match="no longer holds"):
                call()
        backend.close()
        for create in (True, False):
            with pytest.raises(IndexUnavailableError, match="rebuild"):
                VespaIndexBackendFactory()(
                    uri_from_local_path(tmp_path / "idx"), base_manifest(), create=create
                )
    finally:  # without its meta document the teardown could not prove it owns the documents
        assert transport.put(META_NAMESPACE, META_SCHEMA, index_id, saved) is None
        transport.close()


def test_a_copied_directory_cannot_touch_the_original(opener: Opener, tmp_path: Path) -> None:
    original = opener("orig")
    docs = list(standard_corpus()[:20])
    feed_ok(original, docs)
    shutil.copytree(tmp_path / "orig", tmp_path / "copy")
    factory = VespaIndexBackendFactory()
    copy = uri_from_local_path(tmp_path / "copy")
    for create in (True, False):
        with pytest.raises(IndexNotOwnedError):
            factory(copy, base_manifest(), create=create)
    index_id = pointer(tmp_path / "orig")["index_id"]
    schema = pointer(tmp_path / "orig")["schema"]
    factory.reset(copy)  # what `index --rebuild` on the copy does first
    assert raw_count(schema, index_id) == 20 and raw_count(META_SCHEMA, index_id) == 1
    rebuilt = opener("copy")
    assert pointer(tmp_path / "copy")["index_id"] != index_id and rebuilt.count() == 0
    assert original.count() == 20
    assert len(original.fetch([d.segment_id for d in docs])) == 20


def test_a_moved_directory_works_again_when_moved_back(opener: Opener, tmp_path: Path) -> None:
    backend = opener()
    feed_ok(backend, standard_corpus()[:3])
    backend.close()
    (tmp_path / "idx").rename(tmp_path / "moved")
    factory = VespaIndexBackendFactory()
    with pytest.raises(IndexNotOwnedError):
        factory(uri_from_local_path(tmp_path / "moved"), base_manifest(), create=False)
    (tmp_path / "moved").rename(tmp_path / "idx")
    assert opener("idx").count() == 3


def test_a_stale_deployment_is_refused_until_redeployed(opener: Opener, tmp_path: Path) -> None:
    """A changed rank expression under an unchanged schema name must not be used silently."""
    opener().close()
    settings = get_settings()
    layouts = deploy.deployed_layouts(config_url=settings.vespa_config_url)
    assert deploy.deployed_model_keys(config_url=settings.vespa_config_url) == ()
    files = app.render_application(layouts, today=datetime.now(UTC).date())
    path = app.schema_path(TEST_SCHEMA)
    changed = files[path].replace(b"sqrt(squared_norm)", b"sqrt(squared_norm + 1)")
    assert changed != files[path]
    factory = VespaIndexBackendFactory()
    location = uri_from_local_path(tmp_path / "idx")
    try:
        deploy.activate(
            {**files, path: changed}, config_url=settings.vespa_config_url, timeout_sec=90.0
        )
        for create, where in ((False, location), (True, uri_from_local_path(tmp_path / "new"))):
            with pytest.raises(IndexUnavailableError, match="redeploy it with") as info:
                factory(where, base_manifest(), create=create)
            assert path in str(info.value)
    finally:
        deploy.deploy_application(
            layouts,
            config_url=settings.vespa_config_url,
            query_url=settings.vespa_url,
            timeout_sec=90.0,
        )
    assert opener("idx").count() == 0


# ------------------------------------------------------------------------------ exact numbers
DBL_MIN = 2.2250738585072014e-308


def test_filters_and_boosts_are_exact_at_the_smallest_normal_double(opener: Opener) -> None:
    values: list[float] = [0.0, 1.0, -1.0, 4.9e-324, -4.9e-324, 2 * DBL_MIN, -2 * DBL_MIN]
    for centre in (DBL_MIN, -DBL_MIN):
        values += [centre, math.nextafter(centre, 0.0), math.nextafter(centre, 2 * centre)]
    backend = opener()
    path = "sensor_stats.anomaly_score"
    docs = [make_doc(i, overrides={path: v}) for i, v in enumerate(values)]
    feed_ok(backend, docs)
    bounds = [0.0, 4.9e-324, 1.0, -1.0]
    for centre in (DBL_MIN, -DBL_MIN):
        bounds += [centre, math.nextafter(centre, 0.0), math.nextafter(centre, 2 * centre)]
    checked = 0
    for b in bounds:
        conditions: list[tuple[dict[str, Any], list[bool]]] = [
            ({"gte": b}, [v >= b for v in values]),
            ({"lte": b}, [v <= b for v in values]),
            ({"eq": b}, [v == b for v in values]),
            ({"in": (b, 1.0)}, [v in (b, 1.0) for v in values]),
            ({"gte": b, "lte": b}, [v == b for v in values]),
            ({"gte": b, "lte": 1.0}, [b <= v <= 1.0 for v in values]),
            ({"gte": -1.0, "lte": b}, [-1.0 <= v <= b for v in values]),
        ]
        for kw, keep in conditions:
            if kw.get("gte", -math.inf) > kw.get("lte", math.inf):
                continue
            flt = RangeFilter.model_validate({"field": path, **kw})
            want = sorted(d.segment_id for d, ok in zip(docs, keep, strict=True) if ok)
            hits = backend.recall(make_request("param_only", hard_filters=[flt]))
            assert [h.segment_id for h in hits] == want, (kw, b)
            boosted = backend.recall(
                make_request("param_only", soft_boosts=[SoftBoost(filter=flt, weight=DBL_MIN)])
            )
            assert sorted(h.segment_id for h in boosted if h.score == DBL_MIN) == want, (kw, b)
            checked += 1
    assert checked >= 60


# ------------------------------------------------------------------------------ exact ANN
def _near_parallel_documents() -> tuple[list[SegmentDocument], np.ndarray[Any, Any]]:
    rng = np.random.default_rng(0)
    base = rng.normal(size=16)
    docs = list(standard_corpus()[:150])
    for i in range(300):
        scale = float(rng.choice([1.0, 2.0, 4.0, 0.5, 3.0, 7.0, 0.1]))
        v = base * scale if i % 3 else base + rng.normal(size=16) * 1e-3
        stored = v.astype(np.float16).astype(np.float64).tolist()
        docs.append(make_doc(1000 + i, overrides={"vectors.text_emb": stored}))
    for i, vec in enumerate(([0.0] * 16, [65504.0] * 16, [6e-8] * 16, [-65504.0] + [6e-8] * 15)):
        docs.append(make_doc(2000 + i, overrides={"vectors.text_emb": vec}))
    return docs, base


@pytest.mark.parametrize("max_candidates", [200_000, 40])
def test_ann_equals_the_local_backend_among_near_parallel_vectors(
    opener: Opener, tmp_path: Path, max_candidates: int
) -> None:
    docs, base = _near_parallel_documents()
    remote = opener(config=VespaBackendConfig(max_ann_candidates=max_candidates))
    feed_ok(remote, docs)
    rng = np.random.default_rng(1)
    half = RangeFilter(field="params.task_success", eq=True)
    compared = refused = 0
    with LocalIndexBackendFactory()(
        uri_from_local_path(tmp_path / "local"), base_manifest(), create=True
    ) as local:  # pyright: ignore[reportGeneralTypeIssues]
        feed_ok(local, docs)
        for t in range(12):
            if t % 3 == 0:
                query = docs[150 + t].vectors.text_emb
            elif t % 3 == 1:
                query = (base + rng.normal(size=16) * 1e-3).tolist()
            else:
                query = (rng.normal(size=16) * 10.0 ** float(rng.integers(-3, 4))).tolist()
            for k in (1, 10, 150, 1000):
                request = make_request(
                    "ann_text:text_to_text_emb",
                    k=k,
                    vector=query,
                    hard_filters=[half] if t % 2 else [],
                )
                want = local.recall(request)
                try:
                    got = remote.recall(request)
                except IndexUnavailableError as exc:
                    assert max_candidates == 40 and "max_ann_candidates" in str(exc)
                    refused += 1
                    continue
                assert got == want, (t, k)  # ids, order and scores bit for bit
                assert all(-1.0 <= h.score <= 1.0 for h in got)
                compared += 1
    # a small limit refuses the large tie plateaus and still answers the others exactly
    assert compared >= 20 and (refused > 0) == (max_candidates == 40)


def test_an_undeployed_layout_names_the_command(tmp_path: Path) -> None:
    manifest = replace_vector_field(base_manifest(), "text_emb", dims=23)
    with pytest.raises(IndexUnavailableError, match="deploy --layout 23,8,8,8,8"):
        VespaIndexBackendFactory()(uri_from_local_path(tmp_path / "idx"), manifest, create=True)


def test_an_unreachable_server_is_an_error_not_an_empty_index(
    opener: Opener, tmp_path: Path
) -> None:
    backend = opener()
    feed_ok(backend, standard_corpus()[:3])
    backend.close()
    location = uri_from_local_path(tmp_path / "idx")
    for settings in (
        Settings(_env_file=None, vespa_config_url="http://127.0.0.1:1"),
        Settings(_env_file=None, vespa_url="http://127.0.0.1:1"),
    ):
        factory = VespaIndexBackendFactory(
            VespaBackendConfig(connection_retries=1), settings=settings
        )
        with pytest.raises(IndexUnavailableError) as info:
            factory(location, base_manifest(), create=False)
        assert "127.0.0.1" not in str(info.value)
        with pytest.raises(IndexUnavailableError):
            factory.reset(location)
        if settings.vespa_config_url.endswith(":1"):
            assert (tmp_path / "idx" / "index_manifest.json").exists(), "nothing was removed"


# ------------------------------------------------------------------------------ concurrency
def test_replacing_feeds_never_hide_or_mix_documents(opener: Opener) -> None:
    """Readers during replacing feeds see every document, whole.

    End to end only: the half-applied state the lock prevents (ADR-0014 probe 3) is rare and did
    not show without the lock in a P5-A2 run, so this test does not prove the lock is needed.
    That writes exclude readers is pinned by the unit test
    ``test_writes_hold_the_exclusive_lock_in_chunks``.
    """
    n = 96

    def version(v: int) -> list[SegmentDocument]:
        word = ("zorblax", "quuxtor")[v]
        return [
            make_doc(
                i,
                overrides={
                    "auto_caption_en": f"omega {word}",
                    "params.task_type": f"task{word}",
                    "params.object_mass_kg": 1.0 + v,
                    "event_sequence_tokens": "CONTACT_START FORCE_SPIKE_Z",
                    "sax_tokens_force": "aaa",
                },
            )
            for i in range(n)
        ]

    versions = [version(0), version(1)]
    backend = opener()
    feed_ok(backend, versions[0])
    ids = {d.segment_id for d in versions[0]}
    either = RangeFilter.model_validate({"field": "params.object_mass_kg", "in": [1.0, 2.0]})
    stop = threading.Event()
    failures: list[BaseException] = []
    rounds = [0]

    def reader() -> None:
        requests = [
            make_request("param_only", hard_filters=[either]),
            make_request("bm25f", plan=make_plan(lexical_query="omega")),
            make_request("event_phrase", plan=make_plan(event_query=event_query("CONTACT_START"))),
            make_request("ann_text:text_to_text_emb"),
        ]
        try:
            while not stop.is_set():
                for request in requests:
                    got = [h.segment_id for h in backend.recall(request)]
                    assert len(got) == n and set(got) == ids, (request.channel, len(got))
                assert backend.count() == n
                docs = backend.fetch(sorted(ids)[:20])
                assert len(docs) == 20
                for doc in docs:
                    tag = 0 if doc.auto_caption_en.endswith("zorblax") else 1
                    assert doc.params.object_mass_kg == 1.0 + tag
                    assert doc.params.task_type == ("taskzorblax", "taskquuxtor")[tag]
                rounds[0] += 1
        except BaseException as exc:
            failures.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    try:
        for i in range(40):
            feed_ok(backend, versions[(i + 1) % 2])
            if failures:
                break
    finally:
        stop.set()
        for t in threads:
            t.join(60)
    assert not failures, failures[0]
    assert rounds[0] >= 5
