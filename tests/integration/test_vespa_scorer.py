"""Native model scoring on a real Vespa server (``NativeModelScorer``, ADR-0014).

A hand-written two-tree LightGBM dump is deployed with ``scripts/vespa_deploy.py --model``. The
expected values are computed here with the semantics Vespa applies to an unmodified dump: a value
BELOW a threshold goes left, a value equal to it goes RIGHT (LightGBM sends it left, which is why
the exporter of ``ltr/`` raises every threshold by one ulp; parity is tested there).

The test model is removed from the application again when the module ends.

Run: ``pytest tests/integration/test_vespa_scorer.py -m vespa`` (under the heavy lock).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.index._local.errors import IndexClosedError
from robosearch.index._vespa import app, deploy
from robosearch.index.vespa_backend import VespaIndexBackend, VespaIndexBackendFactory
from robosearch.schemas import feature_names, native_model_key, uri_from_local_path
from robosearch.settings import get_settings
from tests.integration.conftest import require_vespa
from tests.integration.contract_support import base_manifest, make_doc, standard_corpus

pytestmark = [pytest.mark.integration, pytest.mark.vespa]

ROOT = Path(__file__).resolve().parents[2]
NAMES = feature_names()
KEY = native_model_key("robosearch test: hand-written two-tree model")
F_BM25 = NAMES.index("bm25_caption")
F_COS = NAMES.index("cos_text_caption")
F_HITS = NAMES.index("channel_hit_count")
T_BM25, T_COS, T_HITS = 0.5, 0.1 + 0.2, 3.0


def _leaf(index: int, value: float) -> dict[str, Any]:
    return {"leaf_index": index, "leaf_value": value, "leaf_weight": 1.0, "leaf_count": 1}


def _split(index: int, feature: int, threshold: float, left: Any, right: Any) -> dict[str, Any]:
    return {
        "split_index": index,
        "split_feature": feature,
        "split_gain": 1.0,
        "threshold": threshold,
        "decision_type": "<=",
        "default_left": True,
        "missing_type": "None",
        "internal_value": 0.0,
        "internal_weight": 2.0,
        "internal_count": 2,
        "left_child": left,
        "right_child": right,
    }


def model_dump() -> bytes:
    trees = [
        _split(
            0,
            F_BM25,
            T_BM25,
            _leaf(0, 1.0),
            _split(1, F_COS, T_COS, _leaf(1, 2.0), _leaf(2, 4.0)),
        ),
        _split(0, F_HITS, T_HITS, _leaf(0, 0.125), _leaf(1, -8.0)),
    ]
    names = [f"ltr_{n}" for n in NAMES]
    return json.dumps(
        {
            "name": "tree",
            "version": "v4",
            "num_class": 1,
            "num_tree_per_iteration": 1,
            "label_index": 0,
            "max_feature_idx": len(names) - 1,
            "objective": "lambdarank",
            "average_output": False,
            "feature_names": names,
            "monotone_constraints": [],
            "pandas_categorical": [],  # Vespa's importer requires the key
            "tree_info": [
                {
                    "tree_index": i,
                    "num_leaves": 3 if i == 0 else 2,
                    "num_cat": 0,
                    "shrinkage": 1,
                    "tree_structure": tree,
                }
                for i, tree in enumerate(trees)
            ],
        }
    ).encode()


def expected(x: NDArray[np.float64]) -> NDArray[np.float64]:
    out: list[float] = []
    for row in x:
        first = 1.0 if row[F_BM25] < T_BM25 else (2.0 if row[F_COS] < T_COS else 4.0)
        second = 0.125 if row[F_HITS] < T_HITS else -8.0
        out.append(first + second)
    return np.asarray(out, dtype=np.float64)


def rows(*values: Sequence[float]) -> NDArray[np.float64]:
    """Feature rows given as ``(bm25_caption, cos_text_caption, channel_hit_count)``."""
    x = np.zeros((len(values), len(NAMES)), dtype=np.float64)
    for i, (bm25, cos, hits) in enumerate(values):
        x[i, F_BM25], x[i, F_COS], x[i, F_HITS] = bm25, cos, hits
    return x


def run_script(*arguments: str) -> dict[str, Any]:
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "vespa_deploy.py"), *arguments],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=110,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def remove_test_model() -> None:
    """Re-activate the application without the test model, everything else as it is."""
    settings = get_settings()
    config_url = settings.vespa_config_url
    layouts = deploy.deployed_layouts(config_url=config_url)
    others: dict[str, bytes] = {}
    for key in deploy.deployed_model_keys(config_url=config_url):
        if key != KEY:
            code, raw = deploy.http_request(
                "GET",
                f"{config_url}/application/v2/tenant/default/application/default/environment/"
                f"prod/region/default/instance/default/content/{app.model_path(key)}",
            )
            assert code == 200
            others[key] = raw
    files = app.render_application(layouts, others, today=datetime.now(UTC).date())
    deploy.activate(files, config_url=config_url, timeout_sec=60.0)
    deploy.deploy_application(
        layouts, others, config_url=config_url, query_url=settings.vespa_url, timeout_sec=60.0
    )
    assert KEY not in deploy.deployed_model_keys(config_url=config_url)


@dataclass
class Scoring:
    backend: VespaIndexBackend
    ids: list[str]
    other_id: str
    """A segment of ANOTHER index in the same schema."""


@pytest.fixture(scope="module")
def scoring(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Scoring]:
    require_vespa()
    path = tmp_path_factory.mktemp("scorer")
    model_file = path / f"{KEY}.json"
    model_file.write_bytes(model_dump())
    report = run_script("deploy", "--layout", "16,8,8,8,8", "--model", str(model_file))
    assert KEY in report["models"] and report["pending_actions"] == []
    factory = VespaIndexBackendFactory()
    locations = [uri_from_local_path(path / name) for name in ("idx", "other")]
    try:
        backend = factory(locations[0], base_manifest(), create=True)
        other = factory(locations[1], base_manifest(), create=True)
        try:
            corpus = standard_corpus()
            assert backend.feed(corpus).n_failed == 0
            stranger = make_doc(5000)
            assert other.feed([stranger]).n_failed == 0
            yield Scoring(backend, [d.segment_id for d in corpus], stranger.segment_id)
        finally:
            backend.close()
            other.close()
    finally:
        for location in locations:
            factory.reset(location)
        remove_test_model()


def test_deploying_the_same_model_again_changes_nothing(scoring: Scoring, tmp_path: Path) -> None:
    model_file = tmp_path / f"{KEY}.json"
    model_file.write_bytes(model_dump())
    report = run_script("deploy", "--layout", "16,8,8,8,8", "--model", str(model_file))
    assert report["deployed"] is False and KEY in report["models"]


def test_values_on_both_sides_of_and_exactly_at_every_threshold(scoring: Scoring) -> None:
    below = [math.nextafter(t, -math.inf) for t in (T_BM25, T_COS, T_HITS)]
    above = [math.nextafter(t, math.inf) for t in (T_BM25, T_COS, T_HITS)]
    x = rows(
        (0.0, 0.0, 0.0),
        (below[0], 9.0, below[2]),
        (T_BM25, below[1], T_HITS),
        (above[0], T_COS, above[2]),
        (7.0, above[1], 100.0),
        (-3.5, -1.0, -0.0),
    )
    got = scoring.backend.score_features(KEY, scoring.ids[:6], x)
    assert got.dtype == np.float64
    # spelled out, so that the expectation does not rest on the helper alone
    assert got.tolist() == [1.125, 1.125, -6.0, -4.0, -4.0, 1.125]
    assert got.tolist() == expected(x).tolist()


def test_scores_are_aligned_with_the_ids_not_ranked(scoring: Scoring) -> None:
    ids = [scoring.ids[i] for i in (7, 2, 9, 0)]
    x = rows((9.0, 9.0, 0.0), (0.0, 0.0, 9.0), (9.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    got = scoring.backend.score_features(KEY, ids, x)
    assert got.tolist() == [4.125, -7.0, 2.125, 1.125]
    order = [2, 0, 3, 1]
    again = scoring.backend.score_features(KEY, [ids[i] for i in order], x[order])
    assert again.tolist() == [got[i] for i in order]


def test_every_candidate_of_a_large_request_matches(scoring: Scoring) -> None:
    rng = np.random.default_rng(20261130)
    x = rng.normal(size=(len(scoring.ids), len(NAMES)))
    x[:, F_BM25] = rng.uniform(0.0, 1.0, size=len(scoring.ids))
    x[:, F_COS] = rng.uniform(0.0, 0.6, size=len(scoring.ids))
    x[:, F_HITS] = rng.integers(0, 6, size=len(scoring.ids))
    got = scoring.backend.score_features(KEY, scoring.ids, x)
    assert got.tolist() == expected(x).tolist()
    assert len(set(got.tolist())) > 3


def test_extreme_values_arrive_bit_for_bit(scoring: Scoring) -> None:
    """``score_features`` compares the reported features with the sent ones bit for bit, so this
    passes only if the round trip through the server is exact."""
    big = 1.7976931348623157e308
    extremes = (5e-324, -5e-324, 2.2250738585072014e-308, big, -big, 0.1 + 0.2, 1.0 / 3.0, -0.0)
    x = np.zeros((2, len(NAMES)))
    for j in range(len(NAMES)):
        x[0, j] = extremes[j % len(extremes)]
        x[1, j] = extremes[(j + 3) % len(extremes)]
    got = scoring.backend.score_features(KEY, scoring.ids[:2], x)
    assert got.tolist() == expected(x).tolist()


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "duplicate",
        "unknown",
        "other_index",
        "rows",
        "columns",
        "ndim",
        "nan",
        "inf",
        "bad_key",
        "not_deployed",
    ],
)
def test_refusals(scoring: Scoring, case: str) -> None:
    ids = scoring.ids[:3]
    x = np.zeros((3, len(NAMES)))
    key = KEY
    if case == "empty":
        ids, x = [], np.zeros((0, len(NAMES)))
    elif case == "duplicate":
        ids = [ids[0], ids[1], ids[0]]
    elif case == "unknown":
        ids = [ids[0], "no-such-segment", ids[2]]
    elif case == "other_index":
        ids = [ids[0], scoring.other_id, ids[2]]
    elif case == "rows":
        x = x[:2]
    elif case == "columns":
        x = x[:, :-1]
    elif case == "ndim":
        x = x.ravel()
    elif case == "nan":
        x[1, 4] = np.nan
    elif case == "inf":
        x[2, 0] = -np.inf
    elif case == "bad_key":
        key = "m_nothexnothex"
    else:
        key = native_model_key("never deployed")
    with pytest.raises(ValueError):
        scoring.backend.score_features(key, ids, x)


def test_a_deleted_segment_is_refused_and_a_closed_backend_too(
    tmp_path: Path, scoring: Scoring
) -> None:
    factory = VespaIndexBackendFactory()
    location = uri_from_local_path(tmp_path / "idx")
    backend = factory(location, base_manifest(), create=True)
    try:
        docs = [make_doc(i) for i in range(3)]
        backend.feed(docs)
        ids = [d.segment_id for d in docs]
        x = np.zeros((3, len(NAMES)))
        assert backend.score_features(KEY, ids, x).tolist() == [1.125] * 3
        assert backend.delete([ids[1]]) == 1
        with pytest.raises(ValueError, match="not in this index"):
            backend.score_features(KEY, ids, x)
        backend.close()
        with pytest.raises(IndexClosedError):
            backend.score_features(KEY, ids, x)
    finally:
        backend.close()
        factory.reset(location)
