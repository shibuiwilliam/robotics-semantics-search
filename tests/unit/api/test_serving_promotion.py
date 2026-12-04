"""Serving the promoted pointers (ADR-0013 D-7, D-11, D-13, D-14).

Real pointers (the production writer), real exported models, the real resolver, rerankers, feature
log, feedback sink and ledger over a tiny mock-tier index in a tmp data directory; only the DTW
object is a fake. Nothing here promotes or demotes: the states those commands leave behind are
written directly.
"""

from __future__ import annotations

import functools
import itertools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robosearch.api.ab import AbReranker
from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, LtrServingConfig
from robosearch.ltr._promotion.ledger import (
    Ledger,
    LookEndBody,
    LookStartBody,
    RunRejectedBody,
    VerdictEntry,
)
from robosearch.ltr._promotion.pointer import Override, RestoredModel, build_pointer
from robosearch.ltr.feature_logger import load_logger_config, read_feature_logs, read_query_log
from robosearch.ltr.feedback_log import join_feedback
from robosearch.ltr.promotion import PromotionPaths
from robosearch.ltr.ranker import LTRReranker, RankerConfigError, model_version_of
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import AssignmentArm, RankingProfile, assignment_bucket
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.settings import Settings
from tests.unit.api.feedback_support import LOCAL_URL, submission
from tests.unit.api.phase3_support import (
    EVAL_SET,
    RUN_ID,
    SCENE,
    SENSOR,
    T0,
    TRAINING,
    FakeDtw,
    demotion,
    export,
    gate_evidence,
    install_dtw,
    make_settings,
    model_block,
    point,
    previous_of,
    promote,
    second_model,
    start_experiment,
    trained_model,
    write,
)

pytestmark = pytest.mark.unit

FILTERS = {"filters": [{"field": "params.task_success", "eq": True}], "top_k": 10}
SEARCH = {**FILTERS, "profile": SENSOR.value}
OLD = model_version_of(trained_model(SENSOR))
NEW = model_version_of(second_model(SENSOR))
SIM = RankingProfile.sim_config_match


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    install_dtw(monkeypatch, FakeDtw())
    return make_settings(tmp_path)


@pytest.fixture
def numbered(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Server-generated query ids made predictable (``ab-query-<n>``)."""
    counter = itertools.count()
    issued: list[str] = []

    def next_id() -> str:
        issued.append(f"ab-query-{next(counter):04d}")
        return issued[-1]

    monkeypatch.setattr(
        "robosearch.api.state.SearchOrchestrator",
        functools.partial(SearchOrchestrator, query_id_factory=next_id),
    )
    return issued


def serve(settings: Settings, config: ApiConfig | None = None) -> tuple[Any, TestClient]:
    app = create_app(settings, media_roots=[], config=config)
    return app, TestClient(app, base_url=LOCAL_URL)


def health(client: TestClient) -> dict[str, Any]:
    r = client.get("/v1/health")
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def status_of(client: TestClient, profile: RankingProfile) -> dict[str, Any]:
    entries = health(client)["serving"]["promotion"]
    assert [e["profile"] for e in entries] == [p.value for p in RankingProfile]
    return next(e for e in entries if e["profile"] == profile.value)


def skip_codes(client: TestClient) -> dict[str, str]:
    reranker = health(client)["serving"]["reranker"]
    return {m["profile"]: m["code"] for m in reranker["skipped_models"] if m["arm"] == "served"}


def search(client: TestClient, body: dict[str, Any] = SEARCH) -> dict[str, Any]:
    r = client.post("/v1/search", json=body)
    assert r.status_code == 200, r.text
    out: dict[str, Any] = r.json()
    return out


def reranker_of(app: Any) -> Any:
    return app.state.robosearch.services.orchestrator.reranker


def warnings_of(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


# ------------------------------------------------------------------------------ skip codes (D-7)
def _bad_seal(settings: Settings) -> None:
    promote(settings, SENSOR)
    path = PromotionPaths.from_settings(settings).pointer(SENSOR)
    body = json.loads(path.read_text(encoding="utf-8"))
    body["action"] = "promotion"  # the seal no longer matches
    path.write_text(json.dumps(body), encoding="utf-8")


def _garbage(settings: Settings) -> None:
    promote(settings, SENSOR)
    PromotionPaths.from_settings(settings).pointer(SENSOR).write_text("{", encoding="utf-8")


def _missing_version(settings: Settings) -> None:
    directory = promote(settings, SENSOR)
    directory.rename(directory.with_name("20200101T000000000000Z-000000000000"))


def _tampered_model(settings: Settings) -> None:
    directory = promote(settings, SENSOR)
    with (directory / "model.txt").open("a", encoding="utf-8") as handle:
        handle.write("\n# tampered\n")


@pytest.mark.parametrize(
    "corrupt",
    [_bad_seal, _garbage, _missing_version, _tampered_model],
    ids=["bad-seal", "not-json", "missing-version", "tampered-model"],
)
def test_a_corrupt_pointer_serves_rrf_with_no_fallback_to_previous_or_latest(
    settings: Settings, corrupt: Callable[[Settings], None], caplog: pytest.LogCaptureFixture
) -> None:
    export(settings, SENSOR, when=T0.replace(second=50), model=second_model(SENSOR))  # a "latest"
    corrupt(settings)
    _app, client = serve(settings)
    with caplog.at_level("WARNING"), client:
        assert search(client)["model_version"] is None
        assert skip_codes(client)[SENSOR.value] == "pointer_invalid"
        status = status_of(client, SENSOR)
        assert status["served"]["model_version"] is None
        assert status["served"]["skip_code"] == "pointer_invalid"
        assert str(settings.data_dir) not in client.get("/v1/health").text
    assert any(SENSOR.value in m and "pointer_invalid" in m for m in warnings_of(caplog))


class _Shipping:
    """A ``ShipLike`` that ships the given profiles; every other one is a fallback."""

    def __init__(self, *profiles: RankingProfile) -> None:
        self.shipped = frozenset(p.value for p in profiles)
        self.fallback = frozenset(p.value for p in RankingProfile) - self.shipped

    def is_fallback(self, profile: str) -> bool:
        return profile in self.fallback

    def fallback_reason(self, profile: str) -> str | None:
        return "a test fallback" if profile in self.fallback else None


def test_every_skip_code_of_the_resolver_reaches_health(settings: Settings) -> None:
    for profile in (SENSOR, TRAINING):  # both demoted on disk
        demoted = model_block(export(settings, profile))
        point(
            settings,
            profile,
            None,
            demotions=(demotion(demoted),),
            previous=previous_of(demoted),
        )
    promote(settings, SCENE)  # bootstrap evidence never qualifies a fallback profile
    point(settings, SIM, None)  # a pointer naming no version (SIM is shipped below)
    ship = _Shipping(SENSOR, TRAINING, SIM)
    _app, client = serve(settings, ApiConfig(ltr=LtrServingConfig(ship_config=ship)))
    with client:
        assert skip_codes(client) == {
            SCENE.value: "rrf_fallback",
            SENSOR.value: "demoted",
            TRAINING.value: "rrf_only",  # ADR-0019 D-2 comes first; the demotion is still shown
            SIM.value: "not_promoted",
        }
        reranker = health(client)["serving"]["reranker"]
        assert reranker["ship"]["demoted"] == [SENSOR.value, TRAINING.value]
        assert reranker["ship"]["shipped"] == [SENSOR.value, TRAINING.value, SIM.value]
        assert {m["mode"] for m in reranker["profiles"]} == {"rrf"}
        assert status_of(client, TRAINING)["demoted"] is True
    _app1, client1 = serve(settings)  # the repository ship config: TRAINING stays shipped
    with client1:
        assert health(client1)["serving"]["reranker"]["ship"]["shipped"] == [
            SENSOR.value,
            TRAINING.value,
        ]
    _app2, client2 = serve(settings, ApiConfig(ltr=LtrServingConfig(ship_config_path=Path("no"))))
    with client2:
        assert skip_codes(client2) == {
            p.value: "rrf_only" if p is TRAINING else "ship_config" for p in RankingProfile
        }
        assert health(client2)["serving"]["reranker"]["ship"]["demoted"] == [
            SENSOR.value,
            TRAINING.value,
        ]


def test_candidate_roots_are_never_served(settings: Settings) -> None:
    paths = PromotionPaths.from_settings(settings)
    candidate = Settings(data_dir=paths.candidates.parent / "elsewhere")
    export(candidate, SENSOR).parent.parent.rename(paths.candidates)
    _app, client = serve(settings)
    with client:
        assert search(client)["model_version"] is None
        assert skip_codes(client)[SENSOR.value] == "not_promoted"


# ------------------------------------------------------------------------- demotion and restart
def test_a_demotion_on_disk_is_visible_at_once_and_applied_at_the_next_start(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    directory = promote(settings, SENSOR)
    block = model_block(directory)
    app, client = serve(settings)
    with client:
        before = status_of(client, SENSOR)
        assert (before["pointer"], before["restart_required"], before["demoted"]) == (
            "ok",
            False,
            False,
        )
        point(settings, SENSOR, None, demotions=(demotion(block),), previous=previous_of(block))
        after = status_of(client, SENSOR)
        assert after["restart_required"] is True and after["demoted"] is True
        assert after["demotion"] == {
            "role": "served",
            "version": block.version,
            "verdict": "FAIL",
            "eval_set_id": EVAL_SET,
            "run_id": RUN_ID,
        }
        assert after["demotions"] == [after["demotion"]]
        # nothing read at request time changes what is served
        assert after["served"]["model_version"] == OLD
        assert search(client)["model_version"] == OLD
        assert type(reranker_of(app)) is LTRReranker
        assert any("restart" in w for w in after["warnings"])
    caplog.clear()
    _app2, client2 = serve(settings)
    with caplog.at_level("WARNING"), client2:
        assert search(client2)["model_version"] is None
        status = status_of(client2, SENSOR)
        assert status["restart_required"] is False and status["demoted"] is True
        assert status["served"]["skip_code"] == "demoted"
        ship = health(client2)["serving"]["reranker"]["ship"]
        assert ship["demoted"] == [SENSOR.value]
    warned = warnings_of(caplog)
    assert any(f"{SENSOR.value}: demoted to RRF" in m and RUN_ID in m for m in warned)


def test_a_restored_failed_model_is_served_and_shown_as_such(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    block = model_block(export(settings, SENSOR))
    restored = RestoredModel(
        model_sha256=block.model_sha256, rrf_verdict="FAIL", eval_set_id=EVAL_SET, run_id=RUN_ID
    )
    point(
        settings,
        SENSOR,
        block,
        override=Override(kind="restored_failed_model", restored=(restored,)),
    )
    _app, client = serve(settings)
    with caplog.at_level("WARNING"), client:
        status = status_of(client, SENSOR)
        assert search(client)["model_version"] == OLD
        assert status["served"]["fresh_status"] == "restored_failed"
        assert status["override"] == [
            {
                "model_sha256": block.model_sha256,
                "verdict": "FAIL",
                "eval_set_id": EVAL_SET,
                "run_id": RUN_ID,
            }
        ]
    warned = warnings_of(caplog)
    assert any("FAILED on fresh data was restored" in m for m in warned)
    assert any("failed on fresh data" in m and SENSOR.value in m for m in warned)


# ------------------------------------------------------------------------------ ledger (D-14)
def _look(settings: Settings, directory: Path, verdict: str | None) -> None:
    """A counted look that evaluated the model of ``directory`` (``None``: left incomplete)."""
    block = model_block(directory)
    ledger = Ledger(PromotionPaths.from_settings(settings).ledger)
    fields: dict[str, Any] = {
        "profile": SENSOR,
        "eval_set_id": EVAL_SET,
        "run_id": RUN_ID,
        "look_no": 1,
        "look_key": "e" * 64,
    }
    served = {"role": "served", "version": block.version, "model_sha256": block.model_sha256}
    candidate = {"role": "candidate", "version": "other", "model_sha256": "f" * 64}
    no_twin = {"masked_model_sha256": None}
    ledger.append(
        LookStartBody.model_validate(
            {
                **fields,
                "rules_sha256": "a" * 64,
                "candidate": {**candidate, **no_twin},
                "served": [{**served, **no_twin}],
                "pointer_sha256_before": None,
                "ab_share_bp": 10_000,
            }
        )
    )
    if verdict is None:
        return
    entry = VerdictEntry.model_validate(
        {
            **served,
            "computed": verdict,
            "effective": verdict,
            "from_record": False,
            "reasons": (),
        }
    )
    ledger.append(
        LookEndBody.model_validate(
            {
                **fields,
                "report_sha256": "b" * 64,
                "quality_digest": "c" * 64,
                "qrels_sha256": "d" * 64,
                "candidate_decision": "refuse",
                "action": "none",
                "verdicts": [entry.model_dump()],
                "verdicts_of_record": [],
                "demotions": [],
                "closes_set": False,
                "pointer_sha256_before": None,
                "pointer_sha256_after": None,
                "reasons": ("P: /Users/someone/secret",),
            }
        )
    )


@pytest.mark.parametrize(
    ("verdict", "fresh", "why", "state"),
    [
        ("PASS", "pass", None, "complete"),
        ("not_evaluable", "unverified", "not_evaluable", "complete"),
        (None, "unverified", "incomplete", "incomplete"),
    ],
)
def test_the_fresh_status_and_last_gate_come_from_the_ledger(
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    verdict: str | None,
    fresh: str,
    why: str | None,
    state: str,
) -> None:
    directory = promote(settings, SENSOR)
    _look(settings, directory, verdict)
    _app, client = serve(settings)
    with caplog.at_level("WARNING"), client:
        status = status_of(client, SENSOR)
        text = client.get("/v1/health").text
    assert status["served"]["model_version"] == OLD  # the ledger never decides what is served
    assert (status["served"]["fresh_status"], status["served"]["unverified_reason"]) == (fresh, why)
    gate = status["last_gate"]
    assert (gate["run_id"], gate["eval_set_id"], gate["state"]) == (RUN_ID, EVAL_SET, state)
    if state == "complete":
        assert gate["candidate_decision"] == "refuse"
        assert gate["served_verdicts"] == [
            {"role": "served", "version": directory.name, "verdict": verdict}
        ]
        assert "someone" not in text
    assert status["ledger"] == "ok"
    unverified = [m for m in warnings_of(caplog) if "is unverified" in m]
    assert bool(unverified) is (fresh == "unverified")


def test_an_unevaluated_model_and_a_rejected_run_are_reported(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    promote(settings, SENSOR)
    _app, client = serve(settings)
    with caplog.at_level("WARNING"), client:
        status = status_of(client, SENSOR)
        assert status["served"]["unverified_reason"] == "never_evaluated"
        assert status["last_gate"] is None
        assert any("unverified (never_evaluated)" in w for w in status["warnings"])
        Ledger(PromotionPaths.from_settings(settings).ledger).append(
            RunRejectedBody(
                profile=SENSOR,
                eval_set_id=EVAL_SET,
                run_id=RUN_ID,
                candidate_version="v",
                candidate_sha256=None,
                negative_control=False,
                reasons=("the set is closed",),
            )
        )
        gate = status_of(client, SENSOR)["last_gate"]  # read at request time
        assert (gate["state"], gate["reasons"]) == ("rejected", ["the set is closed"])
    assert any("unverified (never_evaluated)" in m for m in warnings_of(caplog))


def test_an_unreadable_ledger_is_reported_and_changes_nothing_served(settings: Settings) -> None:
    promote(settings, SENSOR)
    ledger = PromotionPaths.from_settings(settings).ledger
    ledger.parent.mkdir(parents=True)
    ledger.write_text("not a ledger\n", encoding="utf-8")
    _app, client = serve(settings)
    with client:
        status = status_of(client, SENSOR)
        assert status["ledger"] == "unreadable"
        assert status["served"]["unverified_reason"] == "ledger_unreadable"
        assert search(client)["model_version"] == OLD


# ------------------------------------------------------------------------------------ A/B (D-11)
def test_health_reports_both_arms_of_an_experiment(settings: Settings) -> None:
    new, old, experiment = start_experiment(settings, SENSOR, share_bp=3000)
    assert old is not None
    app, client = serve(settings)
    with client:
        assert type(reranker_of(app)) is AbReranker
        body = health(client)
        assert body["reranker"] == "AbReranker" and body["serving"]["reranker"]["kind"] == "ltr"
        modes = {m["profile"]: m["model_version"] for m in body["serving"]["reranker"]["profiles"]}
        assert modes[SENSOR.value] == NEW  # the treatment arm
        status = status_of(client, SENSOR)
        assert status["served"]["model_version"] == NEW and status["served"]["role"] == "served"
        assert status["control"]["model_version"] == OLD
        assert status["control"]["role"] == "control"
        assert status["experiment"] == {
            "experiment_id": experiment.experiment_id,
            "treatment_share_bp": 3000,
            "control_version": old.version,
            "treatment_version": new.version,
        }
        assert status_of(client, TRAINING)["experiment"] is None


def test_the_arm_of_a_search_follows_the_query_id_and_nothing_a_client_sends(
    settings: Settings, numbered: list[str]
) -> None:
    _new, _old, experiment = start_experiment(settings, SENSOR, share_bp=5000)
    app, client = serve(settings)
    arms: list[str] = []
    with client:
        for n in range(24):
            header = {"X-RoboSearch-Variant": "treatment" if n % 2 else "control"}
            r = client.post("/v1/search", json={**SEARCH, "debug": True}, headers=header)
            assert r.status_code == 200, r.text
            body = r.json()
            query_id = body["query_id"]
            assert query_id == numbered[-1]
            treated = assignment_bucket(experiment.experiment_id, query_id) < 5000
            arm = "treatment" if treated else "control"
            assert body["experiment"] == {"experiment_id": experiment.experiment_id, "arm": arm}
            assert body["model_version"] == (NEW if treated else OLD)
            assert body["debug"] == {"variant": header["X-RoboSearch-Variant"]}
            arms.append(arm)
        assert set(arms) == {"treatment", "control"}
        ab = reranker_of(app)
        assert isinstance(ab, AbReranker)
        for arm, reranker in (("treatment", ab.treatment), ("control", ab.control)):
            assert isinstance(reranker, LTRReranker)
            stats = reranker.stats
            # finalize reached the arm that reranked: every query of it was finalized there
            assert stats.queries == stats.finalized == arms.count(arm)
            assert stats.finalize_unknown == 0
        assert health(client)["serving"]["reranker"]["stats"]["finalized"] == 24
        other = search(client, {**FILTERS, "profile": TRAINING.value})
        assert other["experiment"] is None and other["model_version"] is None


def test_every_search_entry_point_follows_the_experiment(settings: Settings) -> None:
    _new, _old, experiment = start_experiment(settings, SENSOR, share_bp=5000)
    _app, client = serve(settings)
    with client:
        segment = search(client)["hits"][0]["segment_id"]
        for response in (
            client.post("/v1/search/example", json={"segment_id": segment}),
            client.get(f"/v1/similar/{segment}", params={"profile": SENSOR.value}),
        ):
            body = response.json()
            treated = assignment_bucket(experiment.experiment_id, body["query_id"]) < 5000
            assert body["experiment"]["arm"] == ("treatment" if treated else "control")
            assert body["model_version"] == (NEW if treated else OLD)


def test_assignments_are_logged_and_join_impressions_through_the_real_sink(
    settings: Settings, numbered: list[str]
) -> None:
    _new, _old, experiment = start_experiment(settings, SENSOR, share_bp=5000)
    _app, client = serve(settings)
    bodies: list[dict[str, Any]] = []
    with client:
        bodies.extend(search(client) for _ in range(16))
        plain = search(client, {**FILTERS, "profile": TRAINING.value})
        first = bodies[0]
        r = client.post(
            "/v1/feedback",
            json={"events": [submission(1, first["query_id"], first["hits"][0]["segment_id"])]},
        )
        assert [o["status"] for o in r.json()["outcomes"]] == ["accepted"]

    search_root = settings.data_dir / load_logger_config().log_root
    joined = join_feedback(settings.feedback_logs_dir, search_root)
    assert not joined.excluded and not joined.orphan_assignments and not joined.orphan_events
    assert joined.stats.assignments == 16 and joined.stats.assignments_profile_mismatch == 0
    by_id = {q.query_id: q for q in joined.queries}
    for body in bodies:
        query = by_id[body["query_id"]]
        record = query.assignment
        assert record is not None
        assert record.experiment_id == experiment.experiment_id
        assert record.treatment_share_bp == 5000
        assert (record.control_model_version, record.treatment_model_version) == (OLD, NEW)
        assert record.arm.value == body["experiment"]["arm"]
        # one version per query, the same in the response and every log
        assert (
            record.model_version
            == body["model_version"]
            == query.impression.model_version
            == query.query.model_version
        )
        assert record.timestamp == query.impression.timestamp
    assert {by_id[b["query_id"]].assignment.arm for b in bodies} == {  # type: ignore[union-attr]
        AssignmentArm.control,
        AssignmentArm.treatment,
    }
    assert by_id[plain["query_id"]].assignment is None
    assert len(by_id[first["query_id"]].events) == 1
    rows = read_feature_logs(search_root, query_ids=[b["query_id"] for b in bodies])
    versions = {b["query_id"]: b["model_version"] for b in bodies}
    assert {row.model_version == versions[row.query_id] for row in rows} == {True}
    logged = read_query_log(search_root, query_ids=list(versions))
    assert {r.query_id: r.model_version for r in logged} == versions


def test_an_rrf_control_arm_serves_the_rrf_order(settings: Settings, numbered: list[str]) -> None:
    _new, old, _experiment = start_experiment(settings, SENSOR, share_bp=5000, control=False)
    assert old is None
    _app, client = serve(settings)
    with client:
        status = status_of(client, SENSOR)
        assert status["control"]["model_version"] is None
        assert status["control"]["skip_code"] == "not_promoted"
        bodies = [search(client) for _ in range(16)]
    for body in bodies:
        treated = body["experiment"]["arm"] == "treatment"
        assert body["model_version"] == (NEW if treated else None)
    assert {b["experiment"]["arm"] for b in bodies} == {"treatment", "control"}
    search_root = settings.data_dir / load_logger_config().log_root
    for query in join_feedback(settings.feedback_logs_dir, search_root).queries:
        assert query.assignment is not None
        assert query.assignment.control_model_version is None
        assert query.assignment.model_version == query.impression.model_version


def test_a_rejected_control_model_is_reported_and_recorded_as_rrf(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    start_experiment(settings, SENSOR, share_bp=5000)

    class Picky(LTRReranker):
        def __init__(self, models: dict[RankingProfile, TrainedModel], **kwargs: Any) -> None:
            if any(model_version_of(m) == OLD for m in models.values()):
                raise RankerConfigError("refused")
            super().__init__(models=models, **kwargs)

    monkeypatch.setattr("robosearch.api.serving.LTRReranker", Picky)
    app, client = serve(settings)
    with client:
        ab = reranker_of(app)
        assert isinstance(ab, AbReranker)
        loaded = ab.experiments[SENSOR]
        assert (loaded.control_model_version, loaded.treatment_model_version) == (None, NEW)
        status = status_of(client, SENSOR)
        assert status["control"]["model_version"] is None
        assert status["control"]["skip_code"] == "rejected"
        skipped = health(client)["serving"]["reranker"]["skipped_models"]
        assert ("control", "rejected") in {(m["arm"], m["code"]) for m in skipped}
        assert SENSOR.value not in skip_codes(client)  # the served arm is fine


def test_a_pointer_with_a_broken_control_serves_neither_arm(settings: Settings) -> None:
    _new, old, _experiment = start_experiment(settings, SENSOR, share_bp=5000)
    assert old is not None
    model = settings.models_dir / SENSOR.value / old.version / "model.txt"
    model.write_text("tampered", encoding="utf-8")
    app, client = serve(settings)
    with client:
        assert type(reranker_of(app)) is LTRReranker
        assert skip_codes(client)[SENSOR.value] == "pointer_invalid"
        body = search(client)
        assert body["model_version"] is None and body["experiment"] is None
        status = status_of(client, SENSOR)
        assert status["experiment"] is None and status["control"] is None


def test_a_share_written_while_running_needs_a_restart(settings: Settings) -> None:
    promote(settings, SENSOR)
    _app, client = serve(settings)
    with client:
        current = model_block(
            export(settings, SENSOR, when=T0.replace(second=30), model=second_model(SENSOR)),
            gate_evidence(),
        )
        write(
            settings,
            build_pointer(SENSOR, "promotion", served=current, written_at=T0),
        )
        assert status_of(client, SENSOR)["restart_required"] is True
        body = search(client)
        assert body["model_version"] == OLD and body["experiment"] is None


def test_shutdown_closes_both_arms_before_the_feature_log(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.ltr.feature_logger import FeatureLogger
    from robosearch.ltr.feedback_log import FeedbackLogSink

    start_experiment(settings, SENSOR, share_bp=5000)
    events: list[str] = []

    def spy(cls: type[Any], name: str) -> None:
        real = cls.close

        def close(self: Any, *args: Any, **kwargs: Any) -> None:
            events.append(name)
            real(self, *args, **kwargs)

        monkeypatch.setattr(cls, "close", close)

    spy(LTRReranker, "reranker")
    spy(FeatureLogger, "logger")
    spy(FeedbackLogSink, "feedback")
    _app, client = serve(settings)
    with client:
        search(client)
        assert events == []
    assert events == ["reranker", "reranker", "logger", "feedback"]
