"""CLI of the second Phase 4 iteration (ADR-0019 D-2, D-3, D-7, D-8).

* Scope refusals: for ``training_data_mining`` (``schemas.RRF_ONLY_PROFILES``) ``retrain``,
  ``promote run`` (also ``--negative-control``), ``promote share`` and ``promote rollback`` with
  or without ``--restore-demoted`` exit 2 with a message naming ADR-0019 and ``schemas/scope.py``
  and write nothing (the whole tmp tree is snapshotted). These run the REAL ``robosearch.ltr``
  functions: the refusal is theirs; the CLI maps it and offers no override.
* Still allowed for mining: ``promote rollback --to-rrf``, ``promote replay``, ``promote status``;
  ``promote init`` prints the skip notice.
* ``retrain``'s new options reach ``ltr.retrain.retrain`` (a recording fake) under their names.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from robosearch.cli import app
from robosearch.ltr._promotion.ledger import Ledger, RunRejectedBody
from robosearch.ltr.promotion import (
    RRF_ONLY_REASON,
    PromoteOutcome,
    PromotionPaths,
    read_pointer,
)
from robosearch.ltr.retrain import CandidateRef, RetrainRequest, RetrainResult
from robosearch.settings import Settings, get_settings
from tests.unit.api.phase3_support import (
    SENSOR,
    TRAINING,
    demotion,
    export,
    model_block,
    point,
    previous_of,
    promote,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

runner = CliRunner()
VERSION = "20261129T000000000000Z-0123456789ab"
EVAL_SET = "0123456789abcdef"
MINING = TRAINING.value


@pytest.fixture
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    before = dict(os.environ)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k != "PYTEST_CURRENT_TEST"]:
            del os.environ[key]
        os.environ.update(before)


def run(*args: str) -> Result:
    return runner.invoke(app, list(args), env={"COLUMNS": "200"})


def snapshot(root: Path) -> dict[str, str]:
    """Every path under ``root`` -> a content digest (``dir`` for directories)."""
    out: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_dir():
            out[rel] = "dir"
        else:
            out[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


@pytest.fixture
def demoted(tmp_path: Path) -> tuple[Settings, str]:
    """The real state of the repository after G4 FAIL: a demoted mining pointer naming no
    version (its model kept), plus a served anomaly model. Returns the settings and the version
    of the demoted mining model."""
    settings = get_settings()
    assert settings.data_dir.is_relative_to(tmp_path)  # hermetic: never the real data dir
    block = model_block(export(settings, TRAINING))
    point(settings, TRAINING, None, demotions=(demotion(block),), previous=previous_of(block))
    promote(settings, SENSOR)
    # a readable ledger (a pointer citing gate runs makes a missing one fail closed)
    Ledger(PromotionPaths.from_settings(settings).ledger).append(
        RunRejectedBody(
            profile=TRAINING,
            eval_set_id=EVAL_SET,
            run_id="p4-gate-rejected",
            candidate_version="v",
            candidate_sha256=None,
            negative_control=False,
            reasons=("the set is closed",),
        )
    )
    return settings, block.version


@pytest.fixture
def bootstrapped() -> Settings:
    """A mining pointer that names a (bootstrap) model, as before ADR-0019."""
    settings = get_settings()
    promote(settings, TRAINING)
    promote(settings, SENSOR)
    return settings


SCOPE_REFUSED = [
    ("retrain", "--profile", MINING, "--real-traffic"),
    ("retrain", "--profile", MINING, "--real-traffic", "--negative-control"),
    ("retrain", "--profile", MINING, "--session-dir", "sim/x", "--only-sessions"),
    ("promote", "run", "--profile", MINING, "--candidate", VERSION, "--eval-set", EVAL_SET),
    (
        "promote",
        "run",
        "--profile",
        MINING,
        "--candidate",
        VERSION,
        "--eval-set",
        EVAL_SET,
        "--negative-control",
    ),
    ("promote", "share", "--profile", MINING, "--share-bp", "5000"),
    ("promote", "share", "--profile", MINING, "--share-bp", "10000"),
    ("promote", "rollback", "--profile", MINING),
    ("promote", "rollback", "--profile", MINING, "--restore-demoted"),
]


@pytest.mark.parametrize(
    "args",
    SCOPE_REFUSED,
    ids=[
        "retrain",
        "retrain-negative-control",
        "retrain-only-sessions",
        "promote-run",
        "promote-run-negative-control",
        "share",
        "share-end",
        "rollback",
        "rollback-restore-demoted",
    ],
)
def test_scope_refusals_exit_2_name_the_adr_and_write_nothing(
    demoted: tuple[Settings, str], tmp_path: Path, args: tuple[str, ...]
) -> None:
    settings, _ = demoted
    paths = PromotionPaths.from_settings(settings)
    before = snapshot(tmp_path)
    pointer_before = read_pointer(paths.models, TRAINING).digest
    result = run(*args)
    assert result.exit_code == 2, result.output
    [message] = [x for x in result.stderr.splitlines() if x.startswith("Error: ")]
    assert "ADR-0019" in message and "src/robosearch/schemas/scope.py" in message
    assert "RRF_ONLY_PROFILES" in message and "nothing was written" in message
    assert "Traceback" not in result.output
    assert str(settings.data_dir) not in result.output and str(tmp_path) not in result.output
    assert snapshot(tmp_path) == before  # no pointer, ledger, lock, report, candidate or log
    assert read_pointer(paths.models, TRAINING).digest == pointer_before


def test_the_cli_has_no_scope_override() -> None:
    for command in (
        ("retrain",),
        ("promote", "run"),
        ("promote", "share"),
        ("promote", "rollback"),
    ):
        result = run(*command, "--help")
        assert result.exit_code == 0, result.output
        assert "rrf-only" not in result.stdout.lower() and "--scope" not in result.stdout


def test_to_rrf_with_restore_demoted_is_a_plain_usage_error_for_mining(
    demoted: tuple[Settings, str], tmp_path: Path
) -> None:
    del demoted
    before = snapshot(tmp_path)
    result = run("promote", "rollback", "--profile", MINING, "--to-rrf", "--restore-demoted")
    assert result.exit_code == 2, result.output
    assert "exclude each other" in result.stderr
    assert "schemas/scope.py" not in result.stderr  # not a scope refusal
    assert snapshot(tmp_path) == before


def test_rollback_to_rrf_stays_allowed_for_mining(bootstrapped: Settings) -> None:
    result = run("promote", "rollback", "--profile", MINING, "--to-rrf")
    assert result.exit_code == 0, result.output
    assert "ADR-0019" not in result.output
    assert f"promote rollback: pointers written: {MINING}" in result.stdout
    pointer = read_pointer(PromotionPaths.from_settings(bootstrapped).models, TRAINING).pointer
    assert pointer is not None and pointer.block() is None  # serves no model


def test_rollback_to_rrf_of_the_demoted_mining_pointer_is_not_a_scope_refusal(
    demoted: tuple[Settings, str], tmp_path: Path
) -> None:
    del demoted
    before = snapshot(tmp_path)
    result = run("promote", "rollback", "--profile", MINING, "--to-rrf")
    assert result.exit_code == 1, result.output  # already RRF: nothing to do
    assert "nothing to do" in result.stderr
    assert "ADR-0019" not in result.output
    assert snapshot(tmp_path) == before


def test_status_shows_rrf_only_and_the_recorded_mining_demotion(
    demoted: tuple[Settings, str], tmp_path: Path
) -> None:
    _, version = demoted
    before = snapshot(tmp_path)
    result = run("promote", "status", "--profile", MINING)
    assert result.exit_code == 0, result.output
    out = result.stdout
    assert f"{MINING}: serves RRF (rrf_only: {RRF_ONLY_REASON}); pointer ok" in out
    assert f"warning: {MINING}: demoted to RRF (served model {version}" in out
    assert SENSOR.value not in out  # filtered
    assert snapshot(tmp_path) == before  # read only


def test_replay_stays_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    def fake(settings: Settings, run_id: str) -> PromoteOutcome:
        del settings
        seen.append(run_id)
        return PromoteOutcome("completed", TRAINING, EVAL_SET, 0, run_id=run_id)

    monkeypatch.setattr("robosearch.ltr.promotion.replay_run", fake)
    result = run("promote", "replay", "--run-id", "p4-gate-mining")
    assert result.exit_code == 0, result.output
    assert seen == ["p4-gate-mining"]
    assert "ADR-0019" not in result.output


def test_init_prints_the_skip_notice_for_mining(demoted: tuple[Settings, str]) -> None:
    del demoted  # every other shipped profile has a pointer: nothing to bootstrap
    result = run("promote", "init")
    assert result.exit_code == 0, result.output
    assert "promote init: pointers written: none" in result.stdout
    assert f"{MINING}: skipped (served by RRF only, ADR-0019 D-2" in result.stdout


# ------------------------------------------------------------------ retrain options (D-3, D-7, D-8)
class RetrainFake:
    def __init__(self) -> None:
        self.calls: list[tuple[RetrainRequest, bool, Path | None]] = []

    def __call__(
        self,
        settings: Settings,
        request: RetrainRequest,
        *,
        no_null_ensemble: bool = False,
        trainer_config_path: Path | None = None,
    ) -> RetrainResult:
        self.calls.append((request, no_null_ensemble, trainer_config_path))
        ref = CandidateRef(VERSION, "a" * 64, None, None, "c" * 64, ())
        report = {
            "tier3": {"n_queries": 250, "min_queries": 200, "eta": 1.0, "eta_source": "fitted"},
            "alpha": 0.3,
        }
        return RetrainResult(
            "ok",
            request.profile,
            ref,
            None,
            report,
            settings.reports_dir / "p4-retrain" / VERSION / "report.json",
        )


@pytest.fixture
def retrain_fake(monkeypatch: pytest.MonkeyPatch) -> RetrainFake:
    fake = RetrainFake()
    monkeypatch.setattr("robosearch.ltr.retrain.retrain", fake)
    return fake


def test_retrain_maps_every_new_option(retrain_fake: RetrainFake, tmp_path: Path) -> None:
    session = tmp_path / "sim" / "s1"
    scratch = tmp_path / "scratch" / "trainer.yaml"
    result = run(
        "retrain",
        "--profile",
        SENSOR.value,
        "--session-dir",
        str(session),
        "--only-sessions",
        "--frames-version",
        "g2-s42-aug01234567",
        "--frames-corpus",
        "bench-medium",
        "--leave-out-description",
        "--no-null-ensemble",
        "--trainer-config",
        str(scratch),
    )
    assert result.exit_code == 0, result.output
    [(request, no_null_ensemble, trainer_config_path)] = retrain_fake.calls
    assert request == RetrainRequest(
        profile=SENSOR,
        session_dirs=(session.resolve(),),
        exclude_description_queries=True,
        frames_version="g2-s42-aug01234567",
        frames_corpus="bench-medium",
        only_sessions=True,
    )
    assert no_null_ensemble is True
    assert trainer_config_path == scratch.resolve()


def test_retrain_new_options_default_off(retrain_fake: RetrainFake) -> None:
    result = run("retrain", "--profile", SENSOR.value, "--real-traffic")
    assert result.exit_code == 0, result.output
    [(request, no_null_ensemble, trainer_config_path)] = retrain_fake.calls
    assert request == RetrainRequest(profile=SENSOR, real_traffic=True)
    assert (no_null_ensemble, trainer_config_path) == (False, None)


@pytest.mark.parametrize(
    "extra",
    [
        ["--real-traffic", "--only-sessions"],
        ["--real-traffic", "--frames-corpus", "bench-medium"],
        ["--real-traffic", "--frames-version", "../up"],
        ["--real-traffic", "--frames-version", "v1", "--frames-corpus", "a/b"],
    ],
    ids=["only-sessions-real-traffic", "corpus-without-version", "bad-version", "bad-corpus"],
)
def test_retrain_option_usage_errors_exit_2_before_training(
    retrain_fake: RetrainFake, tmp_path: Path, extra: list[str]
) -> None:
    before = snapshot(tmp_path)
    result = run("retrain", "--profile", SENSOR.value, *extra)
    assert result.exit_code == 2, result.output
    assert retrain_fake.calls == []
    assert snapshot(tmp_path) == before


def test_retrain_help_marks_the_development_only_options() -> None:
    result = run("retrain", "--help")
    assert result.exit_code == 0, result.output
    text = " ".join(result.stdout.split())
    for option in ("--no-null-ensemble", "--trainer-config", "--leave-out-description"):
        assert option in text
    assert text.count("DEVELOPMENT ONLY") >= 2
    assert (
        "no augmentation" in text
    )  # --leave-out-description also builds the final candidate (D-056)
    assert "cannot pass the promotion gate" in text
    for option in ("--frames-version", "--frames-corpus", "--only-sessions"):
        assert option in text


def test_a_library_usage_error_of_retrain_is_exit_2(tmp_path: Path) -> None:
    """A usage error ``ltr.retrain`` raises itself (a scratch trainer config that is not there)
    maps to exit 2 without the scope hint, and nothing is written."""
    before = snapshot(tmp_path)
    result = run(
        "retrain",
        "--profile",
        SENSOR.value,
        "--real-traffic",
        "--trainer-config",
        str(tmp_path / "missing.yaml"),
    )
    assert result.exit_code == 2, result.output
    assert "scratch trainer config" in result.stderr
    assert "schemas/scope.py" not in result.output
    assert "Traceback" not in result.output
    assert snapshot(tmp_path) == before


def test_the_missing_frames_hint_names_the_required_tier1_version(tmp_path: Path) -> None:
    """``python -m robosearch.ltr.collect run`` needs ``--tier1-version`` (ADR-0019 D-6)."""
    before = snapshot(tmp_path)
    result = run("train", "--profile", SENSOR.value, "--no-export")
    assert result.exit_code == 1, result.output
    text = " ".join(result.stderr.split())
    assert "python -m robosearch.ltr.collect run --tier1-version <Tier 1 version>" in text
    assert snapshot(tmp_path) == before
