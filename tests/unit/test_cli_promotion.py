"""CLI of the promotion gate (ADR-0013; P4-06): ``retrain``, ``promote ...`` and ``eval gate-set
register``.

The heavy functions of ``robosearch.ltr`` (training, the gate run, the replay, registration) are
replaced by recording fakes; the light ones (``status``, ``share``, ``rollback``, ``init`` and the
early refusals) run for real over a tmp data directory.
"""

from __future__ import annotations

import ast
import os
import sys
import types
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, ClassVar

import pytest
from typer.testing import CliRunner, Result

from robosearch.cli import app
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr.promotion import (
    CommandOutcome,
    LedgerUnreadableError,
    PromoteOutcome,
    PromoteRequest,
    PromotionBusyError,
    PromotionPaths,
    PromotionRefusedError,
    PromotionUsageError,
    ServedOutcome,
    read_pointer,
)
from robosearch.ltr.ranker import model_version_of
from robosearch.ltr.retrain import CandidateRef, RetrainRequest, RetrainResult
from robosearch.schemas import RankingProfile, uri_from_local_path
from robosearch.settings import Settings, clear_settings_cache, get_settings
from tests.integration.contract_support import make_doc
from tests.unit.api.phase3_support import (
    PROVIDERS_YAML,
    SENSOR,
    T0,
    export,
    mock_manifest,
    model_block,
    point,
    previous_of,
    second_model,
    trained_model,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

runner = CliRunner()
VERSION = "20261129T000000000000Z-0123456789ab"
EVAL_SET = "0123456789abcdef"
OLD = model_version_of(trained_model(SENSOR))
NEW = model_version_of(second_model(SENSOR))


@pytest.fixture
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    before = dict(os.environ)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k != "PYTEST_CURRENT_TEST"]:
            del os.environ[key]
        os.environ.update(before)


@pytest.fixture
def settings() -> Settings:
    return get_settings()


def run(*args: str) -> Result:
    return runner.invoke(app, list(args), env={"COLUMNS": "200"})


def lines_of(text: str) -> list[str]:
    return text.splitlines()


# --------------------------------------------------------------------------------- retrain
class RetrainFake:
    def __init__(self, *, candidate: bool = True, error: Exception | None = None) -> None:
        self.candidate = candidate
        self.error = error
        self.calls: list[tuple[Settings, RetrainRequest]] = []
        self.options: list[dict[str, object]] = []

    def __call__(
        self,
        settings: Settings,
        request: RetrainRequest,
        *,
        no_null_ensemble: bool = False,
        trainer_config_path: Path | None = None,
    ) -> RetrainResult:
        self.calls.append((settings, request))
        self.options.append(
            {"no_null_ensemble": no_null_ensemble, "trainer_config_path": trainer_config_path}
        )
        if self.error is not None:
            raise self.error
        ref = CandidateRef(VERSION, "a" * 64, "masked-v", "b" * 64, "c" * 64, ())
        report = {
            "tier3": {"n_queries": 250, "min_queries": 200, "eta": 1.0, "eta_source": "fitted"},
            "alpha": 0.3,
        }
        return RetrainResult(
            "ok" if self.candidate else "insufficient_feedback",
            request.profile,
            ref if self.candidate else None,
            None,
            report,
            settings.reports_dir / "p4-retrain" / VERSION / "report.json",
        )


@pytest.fixture
def retrain_fake(monkeypatch: pytest.MonkeyPatch) -> RetrainFake:
    fake = RetrainFake()
    monkeypatch.setattr("robosearch.ltr.retrain.retrain", fake)
    return fake


def test_retrain_passes_every_option_and_prints_the_candidate(
    retrain_fake: RetrainFake, settings: Settings, tmp_path: Path
) -> None:
    sessions = [tmp_path / "sim" / "a", tmp_path / "sim" / "b"]
    eta = tmp_path / "eta.json"
    result = run(
        "retrain",
        "--profile",
        "sensor_anomaly_debug",
        "--session-dir",
        str(sessions[0]),
        "--session-dir",
        str(sessions[1]),
        "--cutoff",
        "2026-11-29T12:00:00+09:00",
        "--training-corpus",
        "bench-medium",
        "--eta-report",
        str(eta),
        "--negative-control",
    )
    assert result.exit_code == 0, result.output
    [(used, request)] = retrain_fake.calls
    assert used.data_dir == settings.data_dir
    assert request == RetrainRequest(
        profile=SENSOR,
        cutoff=datetime(2026, 11, 29, 12, tzinfo=timezone(timedelta(hours=9))),
        training_corpus="bench-medium",
        session_dirs=tuple(p.resolve() for p in sessions),
        real_traffic=False,
        eta_report=eta.resolve(),
        negative_control=True,
    )
    assert retrain_fake.options == [{"no_null_ensemble": False, "trainer_config_path": None}]
    out = lines_of(result.stdout)
    assert "retrain sensor_anomaly_debug: ok" in out
    assert f"candidate: {VERSION} (masked: masked-v)" in out
    assert f"report: data/reports/p4-retrain/{VERSION}/report.json" in out
    assert str(settings.data_dir) not in result.output
    assert "scripts/heavy_lock.py -- robosearch retrain" in result.stderr


def test_retrain_defaults_and_real_traffic(retrain_fake: RetrainFake) -> None:
    result = run("retrain", "--profile", "sensor_anomaly_debug", "--real-traffic")
    assert result.exit_code == 0, result.output
    [(_, request)] = retrain_fake.calls
    assert request == RetrainRequest(profile=SENSOR, real_traffic=True)
    assert retrain_fake.options == [{"no_null_ensemble": False, "trainer_config_path": None}]


def test_retrain_without_a_candidate_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("robosearch.ltr.retrain.retrain", RetrainFake(candidate=False))
    result = run("retrain", "--profile", "sensor_anomaly_debug", "--real-traffic")
    assert result.exit_code == 1
    assert "insufficient_feedback" in result.stdout
    assert "error: no candidate was produced: insufficient_feedback" in result.stderr


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--profile", "nope", "--real-traffic"],
        ["--profile", "sensor_anomaly_debug"],  # neither sessions nor real traffic
        ["--profile", "sensor_anomaly_debug", "--real-traffic", "--cutoff", "yesterday"],
        ["--profile", "sensor_anomaly_debug", "--real-traffic", "--cutoff", "2026-11-29T00:00"],
        ["--profile", "sensor_anomaly_debug", "--real-traffic", "--training-corpus", "../x"],
    ],
    ids=["no-profile", "bad-profile", "no-source", "bad-cutoff", "naive-cutoff", "bad-corpus"],
)
def test_retrain_usage_errors_exit_2_without_training(
    retrain_fake: RetrainFake, args: list[str]
) -> None:
    result = run("retrain", *args)
    assert result.exit_code == 2, result.output
    assert retrain_fake.calls == []


def test_a_real_retrain_over_an_empty_data_dir_is_refused() -> None:
    result = run("retrain", "--profile", "sensor_anomaly_debug", "--real-traffic")
    assert result.exit_code == 1, result.output
    assert "error: refused:" in result.stderr


# ------------------------------------------------------------------------------ errors
@pytest.mark.parametrize(
    ("error", "code", "text"),
    [
        (PromotionUsageError("--share-bp must be in 1..10000"), 2, "Error: --share-bp"),
        (PromotionRefusedError(["first ground", "second ground"]), 1, "error: refused: second"),
        (PromotionBusyError("another command holds the lock"), 1, "error: PromotionBusyError:"),
        (LedgerUnreadableError("the ledger cannot be read"), 1, "error: LedgerUnreadableError:"),
    ],
)
def test_promotion_errors_map_to_exit_codes(
    monkeypatch: pytest.MonkeyPatch, error: Exception, code: int, text: str
) -> None:
    def fail(*args: object, **kwargs: object) -> CommandOutcome:
        del args, kwargs
        raise error

    monkeypatch.setattr("robosearch.ltr.promotion.set_share", fail)
    result = run("promote", "share", "--profile", "sensor_anomaly_debug", "--share-bp", "5000")
    assert result.exit_code == code, result.output
    assert text in result.stderr and "Traceback" not in result.output


@pytest.mark.parametrize(
    "error",
    [
        PromotionRefusedError("cannot read '/Users/John Doe/My Repo/data/models/x'"),
        PromotionBusyError("lock at /Users/John Doe/My Repo/data/models/.promotion.lock"),
        OSError("cannot read '/Users/John Doe/My Repo/data'"),
    ],
)
def test_error_messages_carry_no_path(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def fail(*args: object, **kwargs: object) -> CommandOutcome:
        del args, kwargs
        raise error

    monkeypatch.setattr("robosearch.ltr.promotion.init_pointers", fail)
    result = run("promote", "init")
    assert result.exit_code == 1, result.output
    for leak in ("/Users", "John", "Doe", "My Repo"):
        assert leak not in result.output


# ------------------------------------------------------------------- init / rollback / share
def test_init_prints_the_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Settings] = []

    def fake(settings: Settings) -> CommandOutcome:
        seen.append(settings)
        return CommandOutcome("init", (SENSOR,), ("sensor_anomaly_debug: bootstrap pointer",))

    monkeypatch.setattr("robosearch.ltr.promotion.init_pointers", fake)
    result = run("promote", "init")
    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    assert "promote init: pointers written: sensor_anomaly_debug" in result.stdout
    assert "restart the server to apply the change" in result.stdout


def test_a_real_init_without_the_evidence_report_is_refused(settings: Settings) -> None:
    result = run("promote", "init")
    assert result.exit_code == 1, result.output
    assert "error: refused: the report of the evidence run" in result.stderr
    assert str(settings.data_dir) not in result.output
    paths = PromotionPaths.from_settings(settings)
    assert read_pointer(paths.models, SENSOR).status == "absent"


@pytest.mark.parametrize(
    ("args", "to_rrf", "restore"),
    [([], False, False), (["--to-rrf"], True, False), (["--restore-demoted"], False, True)],
)
def test_rollback_passes_its_flags(
    monkeypatch: pytest.MonkeyPatch, args: list[str], to_rrf: bool, restore: bool
) -> None:
    calls: list[tuple[RankingProfile, bool, bool]] = []

    def fake(
        settings: Settings, profile: RankingProfile, *, to_rrf: bool, restore_demoted: bool
    ) -> CommandOutcome:
        del settings
        calls.append((profile, to_rrf, restore_demoted))
        return CommandOutcome("rollback", (profile,))

    monkeypatch.setattr("robosearch.ltr.promotion.rollback", fake)
    result = run("promote", "rollback", "--profile", SENSOR.value, *args)
    assert result.exit_code == 0, result.output
    assert calls == [(SENSOR, to_rrf, restore)]


def test_exclusive_rollback_flags_are_a_usage_error() -> None:
    result = run("promote", "rollback", "--profile", SENSOR.value, "--to-rrf", "--restore-demoted")
    assert result.exit_code == 2, result.output


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    """A mock-tier index in the CLI's data dir and a sensor pointer with a previous model."""
    providers = tmp_path / "providers.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(providers))
    clear_settings_cache()
    current = get_settings()
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(current.index_dir / "default"), mock_manifest(), create=True
    )
    assert backend.feed([make_doc(i, episode=i) for i in range(4)]).n_failed == 0
    backend.close()
    old = model_block(export(current, SENSOR))
    new = model_block(
        export(current, SENSOR, when=T0.replace(second=30), model=second_model(SENSOR))
    )
    point(current, SENSOR, new, previous=previous_of(old))
    return current


def serve_check() -> str:
    result = run("serve", "--check")
    assert result.exit_code == 0, result.output
    return result.stdout


def test_share_rollback_and_status_change_what_serve_loads(served: Settings) -> None:
    """The real commands over real pointers: share -> status -> serve -> end -> rollback."""
    assert f"{SENSOR.value}={NEW}" in serve_check()
    shared = run("promote", "share", "--profile", SENSOR.value, "--share-bp", "2000")
    assert shared.exit_code == 0, shared.output
    assert "treatment share 2000 bp" in shared.stdout
    status = run("promote", "status", "--profile", SENSOR.value)
    assert status.exit_code == 0, status.output
    assert f"{SENSOR.value}: serves {NEW}; pointer ok" in status.stdout
    assert "at 2000 bp, control" in status.stdout
    assert "looks: none" in status.stdout
    assert "scene_discovery" not in status.stdout  # filtered
    checked = serve_check()
    assert f"treatment {NEW} at 2000 bp, control {OLD}" in checked

    ended = run("promote", "share", "--profile", SENSOR.value, "--share-bp", "10000")
    assert ended.exit_code == 0 and "experiment ended" in ended.stdout, ended.output
    assert " bp, control" not in serve_check()
    rolled = run("promote", "rollback", "--profile", SENSOR.value)
    assert rolled.exit_code == 0, rolled.output
    assert f"{SENSOR.value}={OLD}" in serve_check()
    nothing = run("promote", "rollback", "--profile", SENSOR.value)
    assert nothing.exit_code == 1 and "no previous state" in nothing.stderr
    rrf = run("promote", "rollback", "--profile", SENSOR.value, "--to-rrf")
    assert rrf.exit_code == 0, rrf.output
    assert f"{SENSOR.value}=rrf" in serve_check()
    every = run("promote", "status")
    assert every.exit_code == 0, every.output
    assert f"{SENSOR.value}: serves RRF (not_promoted" in every.stdout
    for profile in RankingProfile:
        assert f"{profile.value}: serves" in every.stdout
    for result in (shared, status, ended, rolled, rrf, every):
        assert str(served.data_dir) not in result.output


def test_a_share_outside_the_range_is_a_usage_error(served: Settings) -> None:
    del served
    result = run("promote", "share", "--profile", SENSOR.value, "--share-bp", "0")
    assert result.exit_code == 2, result.output


def test_status_with_an_unreadable_ledger_still_prints_the_pointers_and_exits_1(
    served: Settings,
) -> None:
    ledger = PromotionPaths.from_settings(served).ledger
    ledger.parent.mkdir(parents=True)
    ledger.write_text("garbage\n", encoding="utf-8")
    result = run("promote", "status", "--profile", SENSOR.value)
    assert result.exit_code == 1, result.output
    assert f"{SENSOR.value}: serves {NEW}" in result.stdout
    assert "the ledger is UNREADABLE" in result.stdout
    assert "LedgerUnreadableError" in result.stderr


# ----------------------------------------------------------------------------- run / replay
class RunFake:
    def __init__(self, outcome: PromoteOutcome) -> None:
        self.outcome = outcome
        self.requests: list[PromoteRequest] = []
        self.run_ids: list[str] = []

    def run(self, settings: Settings, request: PromoteRequest) -> PromoteOutcome:
        del settings
        self.requests.append(request)
        return self.outcome

    def replay(self, settings: Settings, run_id: str) -> PromoteOutcome:
        del settings
        self.run_ids.append(run_id)
        return self.outcome


def outcome(exit_code: int, **over: Any) -> PromoteOutcome:
    return PromoteOutcome("completed", SENSOR, EVAL_SET, exit_code, run_id="p4-run", **over)


RUN_ARGS = (
    "promote",
    "run",
    "--profile",
    SENSOR.value,
    "--candidate",
    VERSION,
    "--eval-set",
    EVAL_SET,
)


@pytest.mark.parametrize(
    ("result_of", "expected"),
    [
        (outcome(0, candidate_decision="promote", pointer_written=True, action="promotion"), 0),
        (outcome(0, candidate_decision="refuse"), 0),
        (
            outcome(
                3,
                candidate_decision="refuse",
                served=(ServedOutcome("served", "v-old", "a" * 64, "FAIL", "FAIL", False),),
                demoted=(("served", "v-old"),),
                pointer_written=True,
                action="demotion",
            ),
            3,
        ),
        (outcome(4, reasons=("the set is closed",)), 4),
    ],
    ids=["promote", "refuse", "demoted", "rejected"],
)
def test_promote_run_exits_with_the_outcome_code_and_prints_its_lines(
    monkeypatch: pytest.MonkeyPatch, result_of: PromoteOutcome, expected: int
) -> None:
    fake = RunFake(result_of)
    monkeypatch.setattr("robosearch.ltr.promotion.run_promotion", fake.run)
    result = run(*RUN_ARGS)
    assert result.exit_code == expected, result.output
    [request] = fake.requests
    assert request == PromoteRequest(SENSOR, VERSION, EVAL_SET, 10_000, False)
    for line in result_of.lines():
        assert line in result.stdout
    assert "scripts/heavy_lock.py -- robosearch promote run" in result.stderr


def test_promote_run_passes_the_share_and_the_negative_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = RunFake(outcome(0, satisfies_promote_rule=False))
    monkeypatch.setattr("robosearch.ltr.promotion.run_promotion", fake.run)
    assert run(*RUN_ARGS, "--ab-share-bp", "2000").exit_code == 0
    assert run(*RUN_ARGS, "--negative-control").exit_code == 0
    assert [(r.ab_share_bp, r.negative_control) for r in fake.requests] == [
        (2000, False),
        (10_000, True),
    ]


@pytest.mark.parametrize(
    "args",
    [
        ["--candidate", "latest", "--eval-set", EVAL_SET],
        ["--candidate", VERSION, "--eval-set", "xyz"],
        ["--candidate", VERSION, "--eval-set", EVAL_SET, "--ab-share-bp", "0"],
        ["--candidate", VERSION, "--eval-set", EVAL_SET, "--negative-control", "--ab-share-bp=5"],
        ["--candidate", VERSION],
    ],
    ids=["latest", "bad-set", "bad-share", "control-with-share", "no-set"],
)
def test_bad_promote_run_arguments_exit_2_before_anything_is_loaded(
    args: list[str], settings: Settings
) -> None:
    """The real ``run_promotion`` checks its arguments before building any dependency."""
    result = run("promote", "run", "--profile", SENSOR.value, *args)
    assert result.exit_code == 2, result.output
    assert not PromotionPaths.from_settings(settings).ledger.exists()


@pytest.mark.parametrize("code", [0, 1, 4])
def test_promote_replay_exits_with_the_outcome_code(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    fake = RunFake(PromoteOutcome("replay", SENSOR, EVAL_SET, code, digest_match=code == 0))
    monkeypatch.setattr("robosearch.ltr.promotion.replay_run", fake.replay)
    result = run("promote", "replay", "--run-id", "p4-gate-x")
    assert result.exit_code == code, result.output
    assert fake.run_ids == ["p4-gate-x"]
    assert f"replay reproduces the recorded digest: {code == 0}" in result.stdout


# ------------------------------------------------------------------------ gate-set register
class _Identity:
    run_seed = 4001
    episode_ids = ("a", "b")
    tier1_seed = 4101
    tier2_counts: ClassVar[dict[str, int]] = {"sensor_anomaly_debug": 40, "scene_discovery": 40}


class _Record:
    eval_set_id = EVAL_SET
    corpus_name = "bench-gate"
    index_name = "bench-gate"
    tier1_version = "v-abc"
    identity = _Identity()


REGISTER = (
    "eval",
    "gate-set",
    "register",
    "--corpus-name",
    "bench-gate",
    "--run-seed",
    "4001",
    "--index-name",
    "bench-gate",
    "--tier1-version",
    "v-abc",
    "--tier2-queries",
    "labels/tier2/queries/gate-v1/queries.yaml",
)


def test_register_builds_the_request_and_prints_the_eval_set_id(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []

    def fake(request: Any, **kwargs: Any) -> _Record:
        calls.append((request, kwargs))
        return _Record()

    monkeypatch.setattr("robosearch.ltr.promotion.register_gate_set", fake)
    result = run(*REGISTER)
    assert result.exit_code == 0, result.output
    assert f"eval set {EVAL_SET} is registered" in result.stdout
    assert "run seed 4001, 2 episodes" in result.stdout
    assert "scene_discovery=40, sensor_anomaly_debug=40" in result.stdout
    [(request, kwargs)] = calls
    assert (request.corpus_name, request.run_seed, request.index_name) == (
        "bench-gate",
        4001,
        "bench-gate",
    )
    assert request.tier1_version == "v-abc"
    assert request.tier2_queries == "labels/tier2/queries/gate-v1/queries.yaml"
    assert request.judge_partition_id == kwargs["config"].gate_set.judge_partition_id
    assert kwargs["paths"] == PromotionPaths.from_settings(settings)
    assert type(kwargs["sources"]).__name__ == "LakeGateSources"
    other = run(*REGISTER, "--judge-partition-id", "mine")
    assert other.exit_code == 0 and calls[-1][0].judge_partition_id == "mine"


@pytest.mark.parametrize(
    "extra",
    [
        ["--tier2-queries", "/abs/queries.yaml"],
        ["--tier2-queries", "../outside.yaml"],
        ["--corpus-name", "../x"],
        ["--index-name", "a/b"],
        ["--run-seed", "-1"],
    ],
)
def test_register_usage_errors_exit_2(extra: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(*args: object, **kwargs: object) -> None:
        raise AssertionError("registration must not run")

    monkeypatch.setattr("robosearch.ltr.promotion.register_gate_set", fake)
    result = run(*REGISTER, *extra)
    assert result.exit_code == 2, result.output


def test_a_refused_registration_lists_every_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(*args: object, **kwargs: object) -> None:
        raise PromotionRefusedError(["400 episodes are needed", "the run seed was used"])

    monkeypatch.setattr("robosearch.ltr.promotion.register_gate_set", fake)
    result = run(*REGISTER)
    assert result.exit_code == 1
    assert [x for x in lines_of(result.stderr) if x.startswith("error: refused:")] == [
        "error: refused: 400 episodes are needed",
        "error: refused: the run seed was used",
    ]


# ---------------------------------------------------------------------------- hygiene
COMMANDS: list[tuple[str, ...]] = [
    ("retrain", "--profile", SENSOR.value, "--real-traffic"),
    ("promote", "init"),
    ("promote", "rollback", "--profile", SENSOR.value),
    ("promote", "share", "--profile", SENSOR.value, "--share-bp", "1"),
    RUN_ARGS,
    ("promote", "replay", "--run-id", "x"),
    ("promote", "status"),
    REGISTER,
]


@pytest.mark.parametrize("command", COMMANDS, ids=lambda c: " ".join(c[:2]))
def test_omp_is_pinned_before_ltr_is_imported(
    monkeypatch: pytest.MonkeyPatch, command: tuple[str, ...]
) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    seen: list[str | None] = []

    class Stub(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            seen.append(os.environ.get("OMP_NUM_THREADS"))
            raise AttributeError(name)

    for name in ("robosearch.ltr.promotion", "robosearch.ltr.retrain"):
        monkeypatch.setitem(sys.modules, name, Stub(name))
    result = run(*command)
    assert result.exit_code == 1, result.output  # the stub cannot be imported from
    assert seen and set(seen) == {"1"}


@pytest.mark.parametrize(
    "command",
    [("retrain",), ("promote", "run"), ("promote", "replay")],
    ids=lambda c: " ".join(c),
)
def test_the_heavy_commands_document_the_lock_and_the_omp_pin(command: tuple[str, ...]) -> None:
    result = run(*command, "--help")
    assert result.exit_code == 0, result.output
    text = " ".join(result.stdout.replace("│", " ").split())
    assert "OMP_NUM_THREADS=1 uv run python scripts/heavy_lock.py -- robosearch" in text


def test_the_command_groups_are_listed() -> None:
    for args, names in (
        (("--help",), ("retrain", "promote")),
        (("promote", "--help"), ("init", "rollback", "share", "run", "replay", "status")),
        (("eval", "--help"), ("gate-set",)),
        (("eval", "gate-set", "--help"), ("register",)),
    ):
        result = run(*args)
        assert result.exit_code == 0, result.output
        for name in names:
            assert name in result.stdout, (args, name)


def test_no_command_asks_a_question() -> None:
    source = Path(__file__).resolve().parents[2] / "src" / "robosearch" / "cli.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    attributes = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    assert not {"confirm", "prompt"} & attributes
    assert "input" not in names
    keywords = {k.arg for n in ast.walk(tree) if isinstance(n, ast.Call) for k in n.keywords}
    assert not {"prompt", "confirmation_prompt"} & keywords


def test_a_fixed_cutoff_is_kept_as_given(retrain_fake: RetrainFake) -> None:
    result = run(
        "retrain",
        "--profile",
        SENSOR.value,
        "--real-traffic",
        "--cutoff",
        "2026-11-29T00:00:00Z",
    )
    assert result.exit_code == 0, result.output
    assert retrain_fake.calls[0][1].cutoff == datetime(2026, 11, 29, tzinfo=UTC)
