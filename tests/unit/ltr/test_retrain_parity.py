"""``retrain verify-features`` (ADR-0013 D-10 item 1): the rows a candidate trained on from
feedback are named by its lineage and replayed against the training index.

The chain is real: simulated sessions through the API app (it writes the feature log and the query
vectors), ``retrain`` over those logs, then the check against the local index.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr._export.lineage import LINEAGE_FILE, Lineage, read_lineage
from robosearch.ltr._labels import tier3_parity
from robosearch.ltr._labels.tier3_dataset import build_tier3_set
from robosearch.ltr._labels.tier3_rows import training_rows_sha256
from robosearch.ltr.feature_logger import FeatureLogger, read_feature_logs, read_query_log
from robosearch.ltr.retrain import RetrainRequest, main, retrain, verify_training_features
from robosearch.ltr.simulation import main as simulate
from robosearch.schemas import (
    FeatureLog,
    FeedbackAction,
    SegmentDocument,
    feature_names,
    uri_from_local_path,
)
from robosearch.settings import Settings
from tests.unit.api.phase3_support import mock_manifest

from .test_promotion_support import ANOMALY, GateWorld, trainer_config
from .test_retrain import (
    _tier1,  # pyright: ignore[reportPrivateUsage]
    _tier3,  # pyright: ignore[reportPrivateUsage]
    _write_evidence,  # pyright: ignore[reportPrivateUsage]
    _write_tier1,  # pyright: ignore[reportPrivateUsage]
)
from .test_simulation_support import CORPUS, build_index, open_app, plan_of, sim_config, table
from .test_tier3_support import (
    CUTOFF,
    concat,
    episode_in,
    event,
    logged_query,
    segment,
    tier3_config,
)

pytestmark = pytest.mark.unit

NAMES = feature_names()
INDEX = "default"


# ------------------------------------------------------------------------------- the chain
@dataclass(frozen=True)
class Trained:
    settings: Settings
    version: str
    control_version: str
    directory: Path
    lineage: Lineage


def _simulate(settings: Settings, root: Path) -> Path:
    from robosearch.ltr.simulation import SimulationSetup, SimulatorConfig, build_setup

    def build(
        s: Settings, config: SimulatorConfig, eta_true: float | None, run_id: str | None
    ) -> SimulationSetup:
        return build_setup(s, config, eta_true, run_id, table=table(), plan_of=plan_of)

    config = root / "simulator.yaml"
    values = sim_config(feedback={"sessions_per_profile": 20}).model_dump(mode="json")
    config.write_text(yaml.safe_dump(values), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    command = ["--config", str(config), "run", "--run-id", "parity", "--streams", "feedback"]
    assert simulate(command, open_transport=open_app, settings=settings, setup_builder=build) == 0
    return settings.data_dir / "reports/p4/sim/parity"


def _trained(root: Path) -> Trained:
    settings = build_index(root)
    world = GateWorld(root)  # same data directory; its ship and promotion configs
    assert world.settings.data_dir == settings.data_dir
    run_dir = _simulate(settings, root)
    frames, queries = _tier1(world)
    _write_tier1(world, frames, queries)
    _write_evidence(world, frames)
    result = retrain(
        settings,
        RetrainRequest(
            profile=ANOMALY,
            cutoff=datetime.now(UTC),
            training_corpus=CORPUS,
            session_dirs=(run_dir,),
            negative_control=True,
        ),
        trainer_config=trainer_config(),
        tier3_config=_tier3(1),
        ship=world.ship,
        promotion_config=world.config,
        log_mlflow=False,
        no_null_ensemble=True,
    )
    assert result.candidate is not None and result.negative_control is not None, result.report
    directory = world.paths.candidates / ANOMALY.value / result.candidate.version
    lineage = read_lineage(directory)
    assert lineage is not None
    return Trained(
        settings,
        result.candidate.version,
        result.negative_control.version,
        directory,
        lineage,
    )


def _check(
    trained: Trained,
    capsys: pytest.CaptureFixture[str],
    *,
    index: str | None = INDEX,
    version: str | None = None,
) -> tuple[int, dict[str, Any]]:
    capsys.readouterr()
    argv = [
        "verify-features",
        "--profile",
        ANOMALY.value,
        "--candidate",
        version or trained.version,
        "--json",
        *([] if index is None else ["--index-name", index]),
    ]
    code = main(argv, settings=trained.settings)
    out = capsys.readouterr().out
    assert str(trained.settings.data_dir) not in out
    return code, json.loads(out)


def _report_path(trained: Trained, version: str | None = None) -> Path:
    name = version or trained.version
    return trained.settings.reports_dir / "p4-retrain" / name / "feature_parity.json"


def _change_index(
    settings: Settings, delete: Sequence[str] = (), feed: Sequence[SegmentDocument] = ()
) -> None:
    location = uri_from_local_path(settings.data_dir / "index" / INDEX)
    manifest = mock_manifest().model_copy(update={"corpus_name": CORPUS})
    backend = LocalIndexBackendFactory()(location, manifest)
    try:
        if delete:
            backend.delete(list(delete))
        if feed:
            assert backend.feed(list(feed)).n_failed == 0
    finally:
        backend.close()


def _document(settings: Settings, segment_id: str) -> SegmentDocument:
    with tier3_parity.open_training_index(settings, INDEX) as index:
        [found] = index.fetch([segment_id])
    return found


def _row_of_a_text_query(
    settings: Settings, segment_ids: Mapping[str, Sequence[str]]
) -> FeatureLog:
    """The training row with the smallest (query text hash, segment id) among the queries that
    carry text (``has_query_text`` == 1): the same choice in every run."""
    queries = set(segment_ids)
    texts = {
        r.query_id: r.query_hash or ""
        for r in read_query_log(settings.search_logs_dir, query_ids=queries)
    }
    logged = read_feature_logs(
        settings.search_logs_dir,
        query_ids=queries,
        keys={(q, s) for q, segments in segment_ids.items() for s in segments},
    )
    usable = [r for r in logged if r.features["has_query_text"] == 1.0]
    assert usable, "the simulated sessions hold no text query"
    return min(usable, key=lambda r: (texts[r.query_id], r.candidate_id, r.query_id))


def _reseal(directory: Path, lineage: Lineage, **tier3: Any) -> None:
    body = lineage.model_dump(mode="json", by_alias=True)
    del body["lineage_sha256"], body["schema"]
    body["tier3"].update(tier3)
    if body["tier3"]["training_rows"] is None:
        del body["tier3"]["training_rows"]
    (directory / LINEAGE_FILE).write_text(Lineage.sealed(body).to_json(), encoding="utf-8")


def test_the_training_rows_of_a_retrained_candidate_replay_within_1e6(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trained = _trained(tmp_path)
    rows = trained.lineage.tier3.training_rows
    assert rows is not None
    n_rows = trained.lineage.tier3.n_rows
    assert sum(len(s) for s in rows.segment_ids.values()) == n_rows > 0
    assert len(rows.segment_ids) == trained.lineage.tier3.n_queries
    # the named rows are a part of what the server logged (displayed, train-fold items only)
    logged = read_feature_logs(trained.settings.search_logs_dir, query_ids=set(rows.segment_ids))
    named = {(q, s) for q, segments in rows.segment_ids.items() for s in segments}
    shown = {(r.query_id, r.candidate_id) for r in logged if r.rank_displayed is not None}
    assert named <= shown and len(named) < len(logged)

    code, report = _check(trained, capsys)
    assert code == 0, report
    assert report["ok"] is True and report["problems"] == []
    assert report["rows_checked"] == report["rows_expected"] == n_rows
    assert report["queries_checked"] == report["queries_expected"] == len(rows.segment_ids)
    assert report["queries_with_vectors"] > 0
    assert report["max_deviation"] <= 1e-6 == report["tolerance"] and report["device"] == "cpu"
    assert set(report["deviations"]) == set(NAMES)
    assert report["lineage_sha256"] == trained.lineage.lineage_sha256
    assert json.loads(_report_path(trained).read_text()) == report
    # the negative control trained on the same rows; the text output names the numbers
    code, control = _check(trained, capsys, version=trained.control_version)
    assert code == 0 and control["rows_checked"] == n_rows
    argv = ["verify-features", "--profile", ANOMALY.value, "--candidate", trained.version]
    assert main([*argv, "--index-name", INDEX], settings=trained.settings) == 0
    text = capsys.readouterr().out
    assert f"rows checked {n_rows} of {n_rows}" in text and "PASS" in text
    assert "max deviation" in text and "worst feature" in text


def test_the_check_fails_on_every_difference_and_when_nothing_can_be_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trained = _trained(tmp_path)
    settings, lineage = trained.settings, trained.lineage
    rows = lineage.tier3.training_rows
    assert rows is not None
    n_rows = lineage.tier3.n_rows
    target = min(s for segments in rows.segment_ids.values() for s in segments)

    # a document of the training index changed: the deviating feature is named
    original = _document(settings, target)
    stability = original.params.physics_stability_score
    params = original.params.model_copy(
        update={"physics_stability_score": 0.25 if stability > 0.5 else 0.75}
    )
    _change_index(settings, feed=[original.model_copy(update={"params": params})])
    code, report = _check(trained, capsys)
    assert code == 1 and report["ok"] is False
    assert report["worst_feature"] == "physics_stability_score"
    assert report["max_deviation"] > 1e-6 and report["rows_checked"] == n_rows
    assert any("deviate by more than 1e-06" in p for p in report["problems"])
    assert json.loads(_report_path(trained).read_text())["ok"] is False
    _change_index(settings, feed=[original])
    assert _check(trained, capsys)[0] == 0

    # a document is gone: the rows that remain are replayed, the check still fails
    _change_index(settings, delete=[target])
    code, report = _check(trained, capsys)
    assert code == 1 and 0 < report["rows_checked"] < n_rows
    assert any("not in the training index" in p for p in report["problems"])
    _change_index(settings, feed=[original])

    # an index name that does not exist (the training corpus has no index here)
    code, report = _check(trained, capsys, index=CORPUS)
    assert code == 1 and report["index_name"] == CORPUS and report["rows_checked"] == 0
    assert any("FileNotFoundError" in p for p in report["problems"])

    # an index of another corpus
    other = mock_manifest().model_copy(update={"corpus_name": "another"})
    LocalIndexBackendFactory()(
        uri_from_local_path(settings.data_dir / "index" / "other"), other, create=True
    ).close()
    code, report = _check(trained, capsys, index="other")
    assert code == 1 and report["rows_checked"] == 0
    assert any("not the training corpus" in p for p in report["problems"])

    # the logged rows are not the ones the lineage was written for
    _reseal(
        trained.directory,
        lineage,
        training_rows={**rows.model_dump(mode="json"), "features_sha256": "0" * 64},
    )
    code, report = _check(trained, capsys)
    assert code == 1 and report["problems"] == [
        "the logged features differ from the ones that were trained on"
    ]

    # a lineage that names no rows: nothing is checked, so the check fails
    _reseal(trained.directory, lineage, training_rows=None)
    code, report = _check(trained, capsys)
    assert code == 1 and report["rows_checked"] == 0 and report["max_deviation"] is None
    assert "does not identify the training rows" in report["problems"][0]
    # an altered lineage
    path = trained.directory / LINEAGE_FILE
    path.write_text(path.read_text().replace('"alpha": ', '"alpha": 1'), encoding="utf-8")
    code, report = _check(trained, capsys)
    assert code == 1 and "altered" in report["problems"][0]
    path.write_text(lineage.to_json(), encoding="utf-8")
    assert _check(trained, capsys)[0] == 0

    # unknown candidate, unsafe name: no report directory appears
    for name in ("nothing", "../x"):
        code, report = _check(trained, capsys, version=name)
        assert code == 1 and report["rows_checked"] == 0
    assert not _report_path(trained, "nothing").parent.exists()

    # a later row of the same candidate in the search log with another value. The row is taken
    # from a query WITH text: without it the log schema forbids a non-zero bm25_caption (query ids
    # are random, so the smallest id is not enough)
    row = _row_of_a_text_query(settings, rows.segment_ids)
    changed = {**row.features, "bm25_caption": row.features["bm25_caption"] + 1.0}
    with FeatureLogger(settings.search_logs_dir) as logger:
        assert logger.log_candidates(
            [row.model_copy(update={"features": changed, "timestamp": datetime.now(UTC)})]
        )
    code, report = _check(trained, capsys)
    assert code == 1 and report["worst_feature"] == "bm25_caption", report["problems"]
    assert report["max_deviation"] == pytest.approx(1.0)
    assert "the logged features differ from the ones that were trained on" in report["problems"]

    # the search log is gone
    shutil.move(settings.search_logs_dir, tmp_path / "moved-logs")
    code, report = _check(trained, capsys)
    assert code == 1 and report["rows_checked"] == 0
    assert f"{n_rows} of {n_rows} training rows are not in the search log" in report["problems"]
    assert "no row was checked" in report["problems"]


@pytest.mark.parametrize(
    ("gap", "ok"),
    [(0.0, True), (1e-6, True), (1.01e-6, False), (math.nan, False), (math.inf, False)],
)
def test_the_tolerance_is_inclusive_and_a_nan_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], gap: float,
    ok: bool,
) -> None:  # fmt: skip
    trained = _trained(tmp_path)

    def planted(*args: object, **kwargs: object) -> dict[str, float]:
        return {n: gap if n == "bm25_caption" else 0.0 for n in NAMES}

    monkeypatch.setattr(tier3_parity, "replay_features", planted)
    report = verify_training_features(trained.settings, ANOMALY, trained.version, index_name=INDEX)
    assert report.ok is ok, report.problems
    assert report.worst_feature == (None if gap == 0.0 else "bm25_caption")
    assert report.max_deviation == (gap if math.isfinite(gap) else None)
    json.dumps(report.to_json(), allow_nan=False)
    assert report.lines()


def test_usage_errors_exit_2() -> None:
    for argv in (
        [],
        ["verify-features", "--candidate", "x"],
        ["verify-features", "--profile", "p"],
        # the index name is required: no default from the lineage (ADR-0019 D-1)
        ["verify-features", "--profile", ANOMALY.value, "--candidate", "x"],
    ):
        with pytest.raises(SystemExit) as info:
            main(argv)
        assert info.value.code == 2


def test_the_index_name_has_no_default() -> None:
    import inspect

    parameter = inspect.signature(verify_training_features).parameters["index_name"]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_the_original_index_is_refused_while_g3_is_open(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ADR-0019 D-1: ``bench-medium`` is frozen until G3 closes and opening it takes its writer
    lock, so ``verify-features`` refuses the name before anything is read, opened or written."""
    assert frozenset({"bench-medium"}) == tier3_parity.FROZEN_INDEX_NAMES
    settings = Settings(data_dir=tmp_path / "data")
    opened: list[str] = []

    def opener(s: Settings, name: str) -> Any:
        opened.append(name)
        raise AssertionError("the frozen index must never be opened")

    report = verify_training_features(
        settings, ANOMALY, "20261129T000000000000Z-333333333333", index_name="bench-medium",
        open_index=opener,
    )  # fmt: skip
    assert not report.ok and report.rows_checked == 0 and report.lineage_sha256 is None
    assert any("ADR-0019 D-1" in p for p in report.problems), report.problems
    argv = ["verify-features", "--profile", ANOMALY.value, "--candidate", "x", "--index-name"]
    capsys.readouterr()
    assert main([*argv, "bench-medium"], settings=settings, open_index=opener) == 2
    err = capsys.readouterr().err
    assert "ADR-0019 D-1" in err and "bench-medium" in err
    assert opened == []
    assert not settings.data_dir.exists() or not any(settings.data_dir.rglob("*"))


# ------------------------------------------------------------------------- rows and lineage
def test_the_build_names_exactly_the_rows_it_trains_on() -> None:
    seed, kept = episode_in("train", 0), [episode_in("train", i) for i in range(1, 4)]
    held_out, hidden = episode_in("test", 0), episode_in("train", 9)
    shown = [segment(e) for e in (*kept, seed, held_out)]
    query = logged_query("q-1", shown, not_shown=[segment(hidden)])
    bookmark = event("q-1", shown[0], FeedbackAction.bookmark)
    build = build_tier3_set(
        concat([query], [bookmark], seeds={"q-1": seed}),
        query.impression.ranking_profile,
        tier3_config(),
        training_corpus=query.impression.corpus_name,
        cutoff=CUTOFF,
        label_gain=(0, 1, 3, 15, 63),
        gate_corpora=(),
        gate_episode_ids=(),
    )
    assert build.training_set is not None
    wanted = tuple(sorted(segment(e) for e in kept))
    assert dict(build.row_segment_ids) == {"q-1": wanted}
    assert build.n_rows == len(wanted)
    frame = query.frame
    rows = [("q-1", s, frame.features[frame.candidate_ids.index(s)]) for s in wanted]
    assert build.rows_sha256 == training_rows_sha256(NAMES, rows)
    assert "row_segment_ids" not in build.to_json()


def test_the_rows_digest_ignores_order_and_sees_every_difference() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, len(NAMES)))
    rows = [("q", f"s{i}", x[i]) for i in range(3)]
    base = training_rows_sha256(NAMES, rows)
    assert training_rows_sha256(NAMES, rows[::-1]) == base
    nudged = x[1].copy()
    nudged[0] = np.nextafter(nudged[0], np.inf)
    assert training_rows_sha256(NAMES, [rows[0], ("q", "s1", nudged), rows[2]]) != base
    assert training_rows_sha256(NAMES, [rows[0], ("q", "other", x[1]), rows[2]]) != base
    assert training_rows_sha256(NAMES[::-1], rows) != base
    assert training_rows_sha256(NAMES, rows[:2]) != base
    with pytest.raises(ValueError, match="twice"):
        training_rows_sha256(NAMES, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="features"):
        training_rows_sha256(NAMES, [("q", "s", x[0][:-1])])


def test_a_lineage_without_training_rows_keeps_its_bytes_and_seal(tmp_path: Path) -> None:
    world = GateWorld(tmp_path)
    version = world.candidate("strong", tier3={"training_rows": None})
    directory = world.paths.candidates / ANOMALY.value / version
    text = (directory / LINEAGE_FILE).read_text(encoding="utf-8")
    body = json.loads(text)
    assert "training_rows" not in body["tier3"]
    # the seal is the one of the format without the field: the hash of every other key
    seal = body.pop("lineage_sha256")
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    assert seal == hashlib.sha256(canonical.encode()).hexdigest()
    lineage = read_lineage(directory)
    assert lineage is not None and lineage.tier3.training_rows is None
    assert lineage.to_json() == text
    # with the field: sealed with it, and its counts must agree with the Tier 3 block
    n_queries, n_rows = lineage.tier3.n_queries, lineage.tier3.n_rows
    per = n_rows // n_queries
    segments = {f"q{i:04d}": [f"s{j:02d}" for j in range(per)] for i in range(n_queries)}

    def named(by_query: dict[str, list[str]]) -> dict[str, Any]:
        return {"segment_ids": by_query, "features_sha256": "a" * 64}

    _reseal(directory, lineage, training_rows=named(segments))
    again = read_lineage(directory)
    assert again is not None and again.lineage_sha256 != seal
    assert again.tier3.training_rows is not None
    assert len(again.tier3.training_rows.segment_ids) == n_queries
    for broken in (
        {"q": ["s"]},  # other counts
        {**segments, "q0000": ["s01", "s00"]},  # unsorted
        {**segments, "q0000": []},
    ):
        with pytest.raises(ValidationError):
            _reseal(directory, lineage, training_rows=named(broken))
