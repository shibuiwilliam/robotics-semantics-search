"""Exact ANN on top of the server's float32 scan: the client rescores in float64 (P5-A review
finding 6). The server is scripted: its scores are the true cosines plus a float32-sized error.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.index._local.vectors import cosine_top_k, exact_cosines, unit_query
from robosearch.index._vespa.config import VespaBackendConfig
from robosearch.index._vespa.search import ann_score_error
from robosearch.index.vespa_backend import VespaIndexBackend, VespaIndexBackendFactory
from robosearch.schemas import IndexUnavailableError
from tests.integration.contract_support import make_request
from tests.unit.index.vespa_fake import FakeServer, hit, open_fake, root

pytestmark = pytest.mark.unit

LEG = "ann_text:text_to_text_emb"
DIMS = 16
F16 = NDArray[np.float16]


class ScriptedAnn:
    """A server holding float16 vectors; its scores carry an error of up to ``noise``."""

    def __init__(self, vectors: dict[str, F16], query: list[float], noise: float) -> None:
        q = np.asarray(query, dtype=np.float64)
        q /= np.linalg.norm(q)
        rng = np.random.default_rng(7)
        self.vectors = vectors
        ids = list(vectors)
        exact = exact_cosines(np.stack([vectors[s] for s in ids]), q)
        self.scores = {
            s: float(e + rng.uniform(-noise, noise)) for s, e in zip(ids, exact, strict=True)
        }
        self.asked: list[int] = []

    def __call__(self, body: Mapping[str, object]) -> dict[str, Any] | None:
        if not str(body["ranking.profile"]).startswith("rs_ann_"):
            return None
        assert body["presentation.summary"] == "rs_vec_text_emb"
        assert body["presentation.format.tensors"] == "hex-value"
        assert "vec_text_emb" in str(body["yql"])
        n = int(str(body["hits"]))
        self.asked.append(n)
        order = sorted(self.scores, key=lambda s: (-self.scores[s], s))[:n]
        return root(
            len(self.scores),
            [hit(s, self.scores[s], vec_text_emb=as_hex(self.vectors[s])) for s in order],
        )


def f16(values: Any) -> F16:
    return np.asarray(values, dtype=np.float16)


def as_hex(vector: F16) -> str:
    """A float tensor as the server writes it with ``hex-value``: big-endian float32 cells."""
    return vector.astype(">f4").tobytes().hex().upper()


def local_answer(vectors: dict[str, F16], query: list[float], k: int) -> list[tuple[str, float]]:
    """What the local backend's scan returns for the same vectors."""
    from robosearch.index._local.vectors import VectorColumn

    ids = sorted(vectors, key=lambda s: s[::-1])  # row order must not matter
    column = VectorColumn("text_emb", DIMS)
    column.append([vectors[s] for s in ids])
    rank = np.argsort(np.argsort(np.asarray(ids))).astype(np.int32)
    found = cosine_top_k(
        column.view(len(ids)),
        query,
        np.ones(len(ids), dtype=np.bool_),
        k,
        ids,
        chunk_rows=64,
        rank_of=lambda: rank,
        large_tie_group=10,
    )
    return [(ids[o], s) for o, s in found]


def near_parallel(n: int, seed: int = 1) -> tuple[dict[str, F16], list[float]]:
    """Exact ties (power-of-two multiples), near ties and ordinary vectors."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=DIMS)
    vectors: dict[str, F16] = {}
    for i in range(n):
        kind = i % 4
        if kind == 0:
            v = f16(base) * np.float16(rng.choice([0.5, 1.0, 2.0, 4.0]))
        elif kind == 1:
            v = f16(base * rng.choice([3.0, 7.0, 0.1]))
        elif kind == 2:
            v = f16(base + rng.normal(size=DIMS) * 1e-3)
        else:
            v = f16(rng.normal(size=DIMS))
        vectors[f"s{(i * 7919) % 100000:05d}"] = v
    vectors["zero"] = f16(np.zeros(DIMS))
    return vectors, [float(x) for x in base]


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


def open_with(
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    config: VespaBackendConfig | None = None,
) -> VespaIndexBackend:
    factory: VespaIndexBackendFactory = server.factory(monkeypatch, config)
    return open_fake(factory, tmp_path / "idx")


@pytest.mark.parametrize("k", [1, 7, 40, 150, 1000])
def test_the_answer_is_the_local_backends_bit_for_bit(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, k: int
) -> None:
    vectors, query = near_parallel(600)
    scripted = ScriptedAnn(vectors, query, noise=ann_score_error(DIMS) * 0.9)
    server.responder = scripted
    with open_with(server, monkeypatch, tmp_path) as backend:
        got = backend.recall(make_request(LEG, k=k, vector=query))
    assert [(h.segment_id, h.score) for h in got] == local_answer(vectors, query, k)
    assert all(-1.0 <= h.score <= 1.0 for h in got)


def test_a_tie_plateau_larger_than_the_over_fetch_is_fetched_whole(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """400 identical vectors: every one of them could be in the top 5, the smallest ids win."""
    rng = np.random.default_rng(3)
    same = f16(rng.normal(size=DIMS))
    vectors = {f"t{(i * 6007) % 10000:05d}": same for i in range(400)}
    vectors.update({f"u{i:05d}": f16(rng.normal(size=DIMS)) for i in range(300)})
    query = [float(x) for x in same.astype(float)]
    scripted = ScriptedAnn(vectors, query, noise=ann_score_error(DIMS) * 0.9)
    server.responder = scripted
    with open_with(server, monkeypatch, tmp_path) as backend:
        got = backend.recall(make_request(LEG, k=5, vector=query))
    assert [h.segment_id for h in got] == sorted(s for s in vectors if s.startswith("t"))[:5]
    assert len(scripted.asked) > 1 and 400 < scripted.asked[-1] <= len(vectors)


def test_the_first_request_over_fetches_and_one_is_enough_without_ties(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rng = np.random.default_rng(5)
    vectors = {f"v{i:05d}": f16(rng.normal(size=DIMS)) for i in range(2000)}
    query = [float(x) for x in rng.normal(size=DIMS)]
    scripted = ScriptedAnn(vectors, query, noise=1e-7)
    server.responder = scripted
    with open_with(server, monkeypatch, tmp_path) as backend:
        got = backend.recall(make_request(LEG, k=200, vector=query))
    assert scripted.asked == [250]
    assert [(h.segment_id, h.score) for h in got] == local_answer(vectors, query, 200)


def test_a_plateau_beyond_the_candidate_limit_raises(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    same = f16(np.arange(1, DIMS + 1))
    vectors = {f"t{i:05d}": same for i in range(300)}
    query = [float(x) for x in same.astype(float)]
    server.responder = ScriptedAnn(vectors, query, noise=0.0)
    config = VespaBackendConfig(max_ann_candidates=100)
    with open_with(server, monkeypatch, tmp_path, config) as backend:
        with pytest.raises(IndexUnavailableError, match="max_ann_candidates"):
            backend.recall(make_request(LEG, k=5, vector=query))
        # a k above the limit is still served when no plateau crosses it
        got = backend.recall(make_request(LEG, k=300, vector=query))
    assert len(got) == 300


def test_a_server_score_outside_the_error_bound_raises(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The guarantee rests on the bound, so a violation is an error, never a silent answer."""
    vectors, query = near_parallel(50)
    server.responder = ScriptedAnn(vectors, query, noise=50 * ann_score_error(DIMS))
    with (
        open_with(server, monkeypatch, tmp_path) as backend,
        pytest.raises(IndexUnavailableError, match="error bound"),
    ):
        backend.recall(make_request(LEG, k=50, vector=query))


def test_the_hex_cells_are_read_as_the_server_writes_them(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Measured sample: ``BCCD2000`` is the float32 -0.0250396728515625."""
    written = "BCCD2000" + "3F800000" * (DIMS - 1)
    stored = f16([-0.0250396728515625] + [1.0] * (DIMS - 1))
    assert as_hex(stored) == written
    query = [float(x) for x in stored.astype(float)]
    exact = float(exact_cosines(stored[None, :], unit_query(query, DIMS))[0])

    def answer(body: Mapping[str, object]) -> dict[str, Any] | None:
        if str(body["ranking.profile"]).startswith("rs_ann_"):
            return root(1, [hit("a", exact, vec_text_emb=written)])
        return None

    server.responder = answer
    with open_with(server, monkeypatch, tmp_path) as backend:
        got = backend.recall(make_request(LEG, k=3, vector=query))
    assert [(h.segment_id, h.score) for h in got] == [("a", exact)]


@pytest.mark.parametrize(
    "damage",
    [None, "3F800000" * (DIMS - 1), "3F800000" * (DIMS + 1), "zz" * (4 * DIMS), 3.0, [1.0] * DIMS],
    ids=["missing", "short", "long", "not-hex", "number", "other-format"],
)
def test_a_candidate_without_its_vector_raises(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, damage: object
) -> None:
    fields = {} if damage is None else {"vec_text_emb": damage}

    def answer(body: Mapping[str, object]) -> dict[str, Any] | None:
        if str(body["ranking.profile"]).startswith("rs_ann_"):
            return root(1, [hit("a", 0.5, **fields)])
        return None

    server.responder = answer
    with (
        open_with(server, monkeypatch, tmp_path) as backend,
        pytest.raises(IndexUnavailableError, match="vector"),
    ):
        backend.recall(make_request(LEG, k=3))


def test_the_error_bound_grows_with_the_dimensions() -> None:
    assert 0.0 < ann_score_error(16) < ann_score_error(80) < ann_score_error(768) < 1e-3
    assert ann_score_error(768) >= 768 * 1.5 * 2.0**-24, "float32 accumulation of d terms"


@pytest.mark.parametrize("query", [[1e308] * DIMS, [5e-324] * DIMS, [1e-300] + [0.0] * (DIMS - 1)])
def test_query_vectors_are_refused_exactly_like_the_local_backend(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, query: list[float]
) -> None:
    with pytest.raises(ValueError, match="norm"):
        unit_query(query, DIMS)
    with open_with(server, monkeypatch, tmp_path) as backend:
        server.queries.clear()
        with pytest.raises(ValueError, match="norm"):
            backend.recall(make_request(LEG, vector=query))
        assert server.queries == []
