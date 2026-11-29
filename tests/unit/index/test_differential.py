"""Model-based test: random feed / upsert / delete / reopen sequences give the same answers as
the brute-force reference backend (membership and order where the contract fixes them)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robosearch.schemas import RangeFilter, SegmentDocument, uri_from_local_path
from tests.integration.contract_support import (
    ALL_LEGS,
    base_manifest,
    clone_with,
    make_request,
    standard_corpus,
)
from tests.integration.reference_backend import ReferenceBackendFactory
from tests.unit.index.support import ids_of, open_index


def mutate(doc: SegmentDocument, rng: np.random.Generator) -> SegmentDocument:
    words = ("alpha", "beta", "gamma", "omega", "theta", "kappa")
    return clone_with(
        doc,
        {
            "auto_caption_en": " ".join(str(rng.choice(words)) for _ in range(3)),
            "params.ctrl_mode": str(rng.choice(["position", "velocity", "torque"])),
            "params.object_mass_kg": round(float(rng.uniform(0.1, 5.0)), 3),
            "event_sequence_tokens": " ".join(
                str(rng.choice(["FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "GRASP_LOSS"]))
                for _ in range(int(rng.integers(0, 6)))
            ),
        },
    )


def compare(local: object, ref: object, filters: tuple[RangeFilter, ...]) -> None:
    from robosearch.index.base import IndexBackend

    assert isinstance(local, IndexBackend) and isinstance(ref, IndexBackend)
    assert local.count() == ref.count()
    for leg in ALL_LEGS:
        for seed in (0, 1):
            req = make_request(leg, k=1000, seed=seed, hard_filters=filters)
            got, want = local.recall(req), ref.recall(req)
            if leg in ("event_phrase", "bm25f", "sax_ngram"):
                assert set(ids_of(got)) == set(ids_of(want)), (leg, seed)
            else:  # param_only and the ANN legs: identical ranking, scores to float16 noise
                assert ids_of(got) == ids_of(want), (leg, seed)
                assert [h.score for h in got] == pytest.approx([h.score for h in want], abs=2e-6)


@pytest.mark.parametrize("seed", range(4))
def test_random_operation_sequences_match_the_reference(tmp_path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    corpus = list(standard_corpus())
    local = open_index(tmp_path / "local")
    ref = ReferenceBackendFactory()(
        uri_from_local_path(tmp_path / "ref"), base_manifest(), create=True
    )
    live: dict[str, SegmentDocument] = {}
    filters = (
        RangeFilter.model_validate({"field": "params.ctrl_mode", "in": ["position", "torque"]}),
    )
    try:
        for step in range(30):
            op = int(rng.integers(0, 10))
            if op <= 4:  # feed a random slice, some of it upserts of mutated live documents
                pick = rng.choice(len(corpus), size=int(rng.integers(1, 40)), replace=False)
                batch = [
                    mutate(corpus[int(i)], rng) if rng.random() < 0.5 else corpus[int(i)]
                    for i in pick
                ]
                a, b = local.feed(batch), ref.feed(batch)
                assert (a.n_docs, a.n_failed) == (b.n_docs, b.n_failed)
                live.update({d.segment_id: d for d in batch})
            elif op <= 6 and live:
                doomed = [
                    str(i) for i in rng.choice(sorted(live), size=min(5, len(live)), replace=False)
                ]
                assert local.delete(doomed) == ref.delete(doomed)
                for i in doomed:
                    live.pop(i)
            elif op == 7 and live:
                episode = live[str(rng.choice(sorted(live)))].episode_id
                assert local.delete_episode(episode) == ref.delete_episode(episode)
                live = {i: d for i, d in live.items() if d.episode_id != episode}
            elif op == 8:  # close and reopen the local index (recovery path included)
                local.close()
                local = open_index(tmp_path / "local", create=False)
            compare(local, ref, ())
            if step % 5 == 0:
                compare(local, ref, filters)
        assert local.count() == len(live)
        assert {d.segment_id for d in local.fetch(sorted(live))} == set(live)
    finally:
        local.close()
