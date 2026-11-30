"""Native LightGBM evaluation on a real Vespa server equals the Python ranker (ADR-0014, A3).

The test trains its own models (fixed seeds, 150 and 120 trees; nothing under ``data/`` is read),
exports them with ``ltr.vespa_native``, deploys them with ``scripts/vespa_deploy.py`` and compares
``score_features`` with ``TrainedModel.predict`` on rows exactly at, one ulp below and one ulp
above every split threshold, on values in LightGBM's zero band, on random and extreme rows and on
logged feature vectors. Two deliberately wrong exports are deployed beside them as negative
controls. The application is left without the test models.

Run (under the heavy lock):
``pytest tests/integration/test_vespa_native_parity.py -m vespa``
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.index._vespa import app, deploy
from robosearch.index.base import backend_scorer_id
from robosearch.index.vespa_backend import VespaIndexBackend, VespaIndexBackendFactory
from robosearch.ltr.ranker import LTRReranker
from robosearch.ltr.trainer import TrainedModel
from robosearch.ltr.vespa_native import export_native_model
from robosearch.schemas import (
    LEXICAL_SCORER_VESPA,
    FeatureLog,
    feature_names,
    native_model_key,
    uri_from_local_path,
)
from robosearch.search.ranker import IdentityReranker
from robosearch.settings import get_settings
from tests.integration.conftest import require_vespa
from tests.integration.contract_support import base_manifest, standard_corpus
from tests.unit.ltr.test_ranker_support import PROFILE, make_query
from tests.unit.ltr.test_vespa_native import (
    MASKED,
    K,
    adr_literal,
    forest,
    internal_nodes,
    plain_dump,
    realistic_matrix,
    rewritten,
    threshold_rows,
    vespa_scores,
    zero_band_rows,
)

pytestmark = [pytest.mark.integration, pytest.mark.vespa, pytest.mark.timeout(600)]

ROOT: Final[Path] = Path(__file__).resolve().parents[2]
NAMES: Final[tuple[str, ...]] = feature_names()
ATOL: Final[float] = 1e-6
"""The parity gate of CLAUDE.md 1.3 / ADR-0014."""
CHUNK: Final[int] = 256
"""Candidates per query (the corpus holds 320 segments)."""
LAYOUT: Final[str] = "16,8,8,8,8"
F64 = NDArray[np.float64]


@dataclass(frozen=True)
class Case:
    """One exported model and the rows that probe it."""

    model: TrainedModel
    key: str
    dump: dict[str, Any]
    """The export with UNCHANGED thresholds."""
    rows: F64
    nodes: int
    reached: int


@dataclass(frozen=True)
class Server:
    backend: VespaIndexBackend
    ids: list[str]
    cases: Mapping[str, Case]
    unchanged: tuple[str, bytes]
    """Negative control: thresholds as LightGBM dumps them."""
    one_ulp: tuple[str, bytes]
    """Negative control: every threshold one ulp up, without the near-zero rule."""

    def score(self, key: str, rows: F64) -> F64:
        out = np.empty(len(rows), dtype=np.float64)
        for start in range(0, len(rows), CHUNK):
            block = rows[start : start + CHUNK]
            out[start : start + len(block)] = self.backend.score_features(
                key, self.ids[: len(block)], block
            )
        return out


def _probe_rows(dump: Mapping[str, Any], seed: int) -> tuple[F64, int, int]:
    aimed, nodes, reached = threshold_rows(dump, seed)
    rng = np.random.default_rng(seed + 1)
    huge = sys.float_info.max
    extreme = rng.choice([huge, -huge, 1e300, -1e300, 1e39, -1e39, 5e-324], size=(64, len(NAMES)))
    rows = np.vstack([aimed, zero_band_rows(seed + 2), realistic_matrix(rng, 600), extreme])
    return rows, nodes, reached


def _remove_models(keys: set[str]) -> None:
    """Re-activate the application without ``keys``, everything else as it is."""
    settings = get_settings()
    config_url = settings.vespa_config_url
    if not keys & set(deploy.deployed_model_keys(config_url=config_url)):
        return
    layouts = deploy.deployed_layouts(config_url=config_url)
    others: dict[str, bytes] = {}
    for key in deploy.deployed_model_keys(config_url=config_url):
        if key not in keys:
            code, raw = deploy.http_request(
                "GET",
                f"{config_url}/application/v2/tenant/default/application/default/environment/"
                f"prod/region/default/instance/default/content/{app.model_path(key)}",
            )
            assert code == 200
            others[key] = raw
    files = app.render_application(layouts, others, today=datetime.now(UTC).date())
    deploy.activate(files, config_url=config_url, timeout_sec=120.0)
    deploy.deploy_application(
        layouts, others, config_url=config_url, query_url=settings.vespa_url, timeout_sec=120.0
    )
    assert not keys & set(deploy.deployed_model_keys(config_url=config_url))


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    require_vespa()
    path = tmp_path_factory.mktemp("native")
    trained = {
        "full": forest(101, 150),
        "masked": forest(202, 120, MASKED, "rank_xendcg"),
    }
    files: dict[str, bytes] = {}
    cases: dict[str, Case] = {}
    for seed, (name, model) in enumerate(trained.items(), start=31):
        key, data = export_native_model(model)
        files[key] = data
        (path / name).mkdir()
        dump = plain_dump(model, path / name)
        cases[name] = Case(model, key, dump, *_probe_rows(dump, seed))
    full = cases["full"]
    controls: list[tuple[str, bytes]] = []
    for label, rule in (("unchanged", float), ("one-ulp", adr_literal)):
        key = native_model_key(f"{full.model.model_text()}\n# negative control: {label}")
        files[key] = rewritten(full.dump, rule)
        controls.append((key, files[key]))

    arguments = ["deploy", "--layout", LAYOUT]
    for key, data in files.items():
        (path / f"{key}.json").write_bytes(data)
        arguments += ["--model", str(path / f"{key}.json")]
    factory = VespaIndexBackendFactory()
    location = uri_from_local_path(path / "index")
    try:
        done = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "vespa_deploy.py"), *arguments],
            capture_output=True,
            text=True,
            cwd=ROOT,
            timeout=330,
        )
        assert done.returncode == 0, done.stderr
        deployed = deploy.deployed_model_keys(config_url=get_settings().vespa_config_url)
        assert set(files) <= set(deployed)
        backend = factory(location, base_manifest(), create=True)
        try:
            corpus = standard_corpus()
            assert backend.feed(corpus).n_failed == 0
            yield Server(backend, [d.segment_id for d in corpus], cases, controls[0], controls[1])
        finally:
            backend.close()
    finally:
        try:
            factory.reset(location)
        finally:
            _remove_models(set(files))


def _report(capsys: pytest.CaptureFixture[str], text: str) -> None:
    with capsys.disabled():
        print(f"\n[native parity] {text}", flush=True)


def _thresholds(dump: Mapping[str, Any]) -> list[tuple[int, float]]:
    """``(full-spec column, original threshold)`` of every split."""
    names = [str(n).removeprefix("ltr_") for n in dump["feature_names"]]
    return [
        (NAMES.index(names[int(node["split_feature"])]), float(node["threshold"]))
        for tree in dump["tree_info"]
        for node, _ in internal_nodes(tree["tree_structure"])
    ]


# ------------------------------------------------------------------------------------ the gate
def test_the_probe_models_cover_what_the_gate_needs(server: Server) -> None:
    for name, case in server.cases.items():
        assert len(case.dump["tree_info"]) == case.model.booster.num_trees() >= 100, name
        assert case.nodes >= 1000 and case.reached == 3 * case.nodes, name
        thresholds = {t for _, t in _thresholds(case.dump)}
        assert {-K, K} <= thresholds, name
    assert len(server.cases["masked"].model.used_features) == len(NAMES) - len(MASKED)


@pytest.mark.parametrize("name", ["full", "masked"])
def test_server_scores_equal_the_python_model(
    server: Server, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    case = server.cases[name]
    reference = case.model.predict(case.rows)
    got = server.score(case.key, case.rows)
    difference = np.abs(got - reference)
    _report(
        capsys,
        f"{name}: trees={case.model.booster.num_trees()} splits={case.nodes} "
        f"rows={len(case.rows)} distinct_scores={len(np.unique(reference))} "
        f"max_abs_diff={difference.max()!r} rows_over_1e-6={int((difference > ATOL).sum())} "
        f"rows_not_bit_equal={int((got != reference).sum())}",
    )
    assert len(np.unique(reference)) > 1000
    assert difference.max() <= ATOL


def test_logged_feature_vectors_score_the_same(
    server: Server,
    fixture_feature_logs: list[FeatureLog],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The committed ``FeatureLog`` fixtures, and the features the real ranker computes, logs and
    scores (``ltr/features.py`` is the only source of every value sent)."""
    logged = np.array([[log.features[n] for n in NAMES] for log in fixture_feature_logs])
    worst, count = 0.0, 0
    for case in server.cases.values():
        got = server.score(case.key, logged)
        worst = max(worst, float(np.abs(got - case.model.predict(logged)).max()))
        count += len(logged)
        reranker = LTRReranker({PROFILE: case.model})
        for seed in range(3):
            ctx, payloads, _ = make_query(100, query_id=f"Q-{seed}", seed=seed)
            ranked = reranker.rerank(ctx, payloads)
            rows = np.array(
                [[r.features[n] for n in NAMES] for r in ranked if r.features is not None]
            )
            assert len(rows) == len(ranked) == 100
            served = np.array([r.score for r in ranked])
            got = server.score(case.key, rows)
            worst = max(worst, float(np.abs(got - served).max()))
            count += len(rows)
        reranker.close()
    _report(capsys, f"logged vectors: rows={count} max_abs_diff={worst!r}")
    assert worst <= ATOL


# ------------------------------------------------------------------------------------ controls
def test_unchanged_thresholds_fail_the_gate(
    server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    """Negative control: the same rows and comparison reject an export with LightGBM's
    thresholds, and only rows holding a value exactly at a threshold differ."""
    case = server.cases["full"]
    key, data = server.unchanged
    got = server.score(key, case.rows)
    difference = np.abs(got - case.model.predict(case.rows))
    wrong = difference > ATOL
    _report(
        capsys,
        f"control unchanged thresholds: rows={len(case.rows)} "
        f"rows_over_1e-6={int(wrong.sum())} max_abs_diff={difference.max()!r}",
    )
    assert wrong.sum() > 100 and difference.max() > 1e-3
    at_threshold = np.zeros(len(case.rows), dtype=bool)
    for column, threshold in set(_thresholds(case.dump)):
        at_threshold |= case.rows[:, column] == threshold
    assert at_threshold[wrong].all()
    # the server decides as the offline evaluator of the unit tests assumes (x < t goes left)
    np.testing.assert_allclose(got, vespa_scores(data, case.rows), rtol=0, atol=1e-9)


def test_one_ulp_alone_fails_at_the_negative_zero_threshold(
    server: Server, capsys: pytest.CaptureFixture[str]
) -> None:
    """Why the export treats the zero band apart: LightGBM reads -1e-35 as 0.0, the server does
    not."""
    case = server.cases["full"]
    key, _ = server.one_ulp
    got = server.score(key, case.rows)
    difference = np.abs(got - case.model.predict(case.rows))
    wrong = difference > ATOL
    _report(
        capsys,
        f"control one ulp only: rows={len(case.rows)} rows_over_1e-6={int(wrong.sum())} "
        f"max_abs_diff={difference.max()!r}",
    )
    assert wrong.any()
    assert (case.rows[wrong] == -K).any(axis=1).all()


# ------------------------------------------------------------------------------------ binding
def test_the_vespa_backend_gets_no_tantivy_trained_model(server: Server) -> None:
    declared = backend_scorer_id(server.backend)
    assert declared == LEXICAL_SCORER_VESPA
    model = server.cases["full"].model
    ctx, payloads, _ = make_query(20)
    with LTRReranker({PROFILE: model}, backend_scorer_id=declared) as reranker:
        got = reranker.rerank(ctx, payloads)
        assert reranker.stats.models_refused == 1
    assert [(r.candidate_id, r.score) for r in got] == [
        (r.candidate_id, r.score) for r in IdentityReranker().rerank(ctx, payloads)
    ]
    assert {r.model_version for r in got} == {None}
