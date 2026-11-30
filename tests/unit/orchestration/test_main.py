"""``python -m robosearch.orchestration`` (arguments, exit codes, missing extra) and the evidence
collection behind ``compare``."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from robosearch.orchestration import evidence, runner
from robosearch.orchestration.__main__ import main
from robosearch.orchestration.compare import IndexDocument, IndexSnapshot, RunEvidence, ShardTally
from robosearch.settings import Settings, clear_settings_cache
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import create_run
from tests.fixture_support import load_episodes
from tests.unit.orchestration.support import isolated_env, make_config

pytestmark = pytest.mark.unit

__all__ = ["isolated_env"]

STAGES = ("pass1", "pass2", "annotate", "index")
CONFIG = "configs/orchestration/smoke.yaml"


def _summary(success: bool = True, requests: int | None = None) -> runner.RunSummary:
    outcome = runner.StageOutcome(
        stage="pass1",
        status="success" if success else "failed",
        exit_code=0 if success else 1,
        output_tail=("pass1 run_id=x",),
        message=None if success else "stage pass1 failed (exit 1)",
    )
    return runner.RunSummary(
        run_id="orchestration-smoke",
        dagster_run_id="abc",
        success=success,
        telemetry_enabled=False,
        nux_enabled=False,
        run_requests=requests,
        stages=(outcome,),
    )


@pytest.mark.parametrize(("success", "code"), [(True, 0), (False, 1)])
def test_run_prints_the_summary_and_exits_by_success(
    isolated_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    success: bool,
    code: int,
) -> None:
    seen: list[Settings] = []

    def fake(config: Any, settings: Settings) -> runner.RunSummary:
        seen.append(settings)
        return _summary(success)

    monkeypatch.setattr(runner, "run_job", fake)
    argv = [
        "run",
        "--config",
        CONFIG,
        "--data-dir",
        str(tmp_path / "d"),
        "--workers",
        "2",
        "--json",
    ]
    assert main(argv) == code
    body = json.loads(capsys.readouterr().out)
    assert body["success"] is success and body["stages"][0]["stage"] == "pass1"
    assert seen[0].data_dir == (tmp_path / "d").resolve() and seen[0].workers == 2


def test_tick_passes_the_scheduled_time(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    times: list[datetime] = []

    def fake(config: Any, settings: Settings, *, at: datetime) -> runner.RunSummary:
        times.append(at)
        return _summary(requests=1)

    monkeypatch.setattr(runner, "tick_schedule", fake)
    assert main(["tick", "--at", "2026-11-30T03:00:00+00:00"]) == 0
    assert times[0].isoformat() == "2026-11-30T03:00:00+00:00"
    assert "pass1: success" in capsys.readouterr().out
    assert main(["tick", "--at", "2026-11-30T03:00:00"]) == 2  # a time zone is required
    assert main(["tick", "--at", "yesterday"]) == 2


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["nope"],
        ["run", "--workers", "0"],
        ["run", "--config", "configs/orchestration/missing.yaml"],
        ["compare", "--data-dir-a", "a", "--data-dir-b", "b"],
        ["compare", "--data-dir-a", "a", "--data-dir-b", "b", "--exit-codes-a", "0,0",
         "--exit-codes-b", "0,0,0,0"],
        ["compare", "--data-dir-a", "a", "--data-dir-b", "b", "--exit-codes-a", "0,0,0,x",
         "--exit-codes-b", "0,0,0,0"],
    ],
)  # fmt: skip
def test_usage_errors_exit_2(
    isolated_env: Path, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    assert "Traceback" not in capsys.readouterr().err


def test_run_without_the_extra_says_how_to_install_it(
    isolated_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setitem(sys.modules, "dagster", None)
    monkeypatch.delitem(sys.modules, "robosearch.orchestration.definitions", raising=False)
    assert main(["run", "--data-dir", str(tmp_path / "d")]) == 1
    err = capsys.readouterr().err
    assert "--extra orchestration" in err and str(tmp_path) not in err


def test_a_refused_dagster_home_exits_1_with_one_line(
    isolated_env: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "d" / "dagster" / "dagster.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("telemetry:\n  enabled: true\n", encoding="utf-8")
    assert main(["run", "--data-dir", str(tmp_path / "d")]) == 1
    err = capsys.readouterr().err.strip()
    assert err.startswith("error: ") and "telemetry" in err and str(tmp_path) not in err


def _evidence(fingerprint: str) -> RunEvidence:
    document = IndexDocument(fields={"a": 1}, vectors={"text_emb": (1.0,)})
    manifest = {"vector_fields": [{"field": "text_emb", "provider": "mock"}]}
    return RunEvidence(
        exit_codes=dict.fromkeys(STAGES, 0),
        shards={s: ShardTally(total=1, done=1) for s in STAGES},
        fingerprint=fingerprint,
        index=IndexSnapshot(count=1, manifest=manifest, documents={"s": document}),
    )


@pytest.mark.parametrize(("other", "code"), [("a", 0), ("b", 1)])
def test_compare_collects_both_runs_and_exits_by_verdict(
    isolated_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    other: str,
    code: int,
) -> None:
    seen: list[tuple[Path, dict[str, int]]] = []

    def collect(config: Any, settings: Settings, exit_codes: dict[str, int]) -> RunEvidence:
        seen.append((settings.data_dir, exit_codes))
        return _evidence("a" if len(seen) == 1 else other)

    monkeypatch.setattr(evidence, "collect_evidence", collect)
    argv = [
        "compare", "--data-dir-a", str(tmp_path / "a"), "--data-dir-b", str(tmp_path / "b"),
        "--exit-codes-a", "0,0,0,0", "--exit-codes-b", "0,0,1,0", "--json",
    ]  # fmt: skip
    assert main(argv) == code
    assert json.loads(capsys.readouterr().out)["verdict"] == ("equal" if code == 0 else "unequal")
    assert [d for d, _ in seen] == [(tmp_path / "a").resolve(), (tmp_path / "b").resolve()]
    assert seen[1][1] == {"pass1": 0, "pass2": 0, "annotate": 1, "index": 0}


def test_compare_with_real_model_vectors_exits_3_without_an_equality_claim(
    isolated_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real = _evidence("a")
    manifest = {"vector_fields": [{"field": "text_emb", "provider": "hf_local"}]}
    snapshot = IndexSnapshot(count=1, manifest=manifest, documents=real.index.documents)

    def collect(config: Any, settings: Settings, exit_codes: dict[str, int]) -> RunEvidence:
        return RunEvidence(real.exit_codes, real.shards, real.fingerprint, snapshot)

    monkeypatch.setattr(evidence, "collect_evidence", collect)
    argv = [
        "compare", "--data-dir-a", str(tmp_path / "a"), "--data-dir-b", str(tmp_path / "b"),
        "--exit-codes-a", "0,0,0,0", "--exit-codes-b", "0,0,0,0",
    ]  # fmt: skip
    assert main(argv) == 3
    out = capsys.readouterr().out
    assert "verdict: no_claim" in out and "max abs diff text_emb: 0" in out


def _compare_argv(a: Path, b: Path) -> list[str]:
    return [
        "compare", "--data-dir-a", str(a), "--data-dir-b", str(b),
        "--exit-codes-a", "0,0,0,0", "--exit-codes-b", "0,0,0,0",
    ]  # fmt: skip


@pytest.fixture
def never_collect(monkeypatch: pytest.MonkeyPatch) -> None:
    def collect(*_: object) -> RunEvidence:
        raise AssertionError("evidence was collected")

    monkeypatch.setattr(evidence, "collect_evidence", collect)


@pytest.mark.parametrize("spelling", ["same", "dotted", "symlink", "case", "missing"])
def test_compare_refuses_one_data_directory_twice(
    isolated_env: Path,
    tmp_path: Path,
    never_collect: None,
    capsys: pytest.CaptureFixture[str],
    spelling: str,
) -> None:
    run = tmp_path / "RunA"
    if spelling != "missing":
        run.mkdir()
    other = {
        "same": run,
        "missing": run,
        "dotted": tmp_path / "x" / ".." / "RunA",
        "symlink": tmp_path / "link",
        "case": tmp_path / "runa",
    }[spelling]
    if spelling == "symlink":
        other.symlink_to(run, target_is_directory=True)
    if spelling == "case" and not other.exists():
        pytest.skip("case-sensitive filesystem")
    assert main(_compare_argv(run, other)) == 2
    err = capsys.readouterr().err
    assert "same data directory" in err and str(tmp_path) not in err


@pytest.mark.parametrize("how", ["environment", "symlink", "remote"])
def test_compare_refuses_two_runs_over_one_lake(
    isolated_env: Path,
    tmp_path: Path,
    never_collect: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    how: str,
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    (a / "lake").mkdir(parents=True)
    b.mkdir()
    if how == "symlink":
        (b / "lake").symlink_to(a / "lake", target_is_directory=True)
    elif how == "environment":
        monkeypatch.setenv("ROBOSEARCH_LAKE_URI", (tmp_path / "shared").as_uri())
    else:
        monkeypatch.setenv("ROBOSEARCH_LAKE_URI", "s3://secret-bucket/lake")
        monkeypatch.setenv("ROBOSEARCH_S3_ENDPOINT_URL", "http://127.0.0.1:8333")
    clear_settings_cache()
    assert main(_compare_argv(a, b)) == 2
    err = capsys.readouterr().err
    assert "same data lake" in err and "secret-bucket" not in err and str(tmp_path) not in err


def _manifest(runs: Path, run_id: str, done: Sequence[str] = (), released: Sequence[str] = (),
              failed: Sequence[str] = ()) -> None:  # fmt: skip
    manifest = create_run(runs, "s", {"id": run_id}, run_id=run_id)
    for shard in (*done, *released, *failed):
        assert manifest.claim(shard, ttl_sec=60.0, worker="w")
    for shard in done:
        manifest.mark_done(shard, {}, worker="w")
    for shard in released:
        assert manifest.release(shard, worker="w")
    for shard in failed:
        manifest.mark_failed(shard, "boom", worker="w")
    manifest.close()


def _catalog(settings: Settings, rendered: Sequence[bool]) -> list[str]:
    """Catalog rows of run ``orch-unit``; returns their episode ids."""
    template = load_episodes()[0]
    ids = [template.episode_id[:-1] + str(i) for i in range(len(rendered))]
    rows = [
        template.model_copy(update={"episode_id": e, "run_id": "orch-unit", "rendered": r})
        for e, r in zip(ids, rendered, strict=True)
    ]
    Catalog(LakePaths.from_settings(settings)).append_episodes(rows)
    return ids


def _fake_queries(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def capture(argv: Sequence[str], *, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        assert env["ROBOSEARCH_ALLOW_API"] == "0"
        args = list(argv)[list(argv).index("--workers") + 2 :]
        calls.append(args)
        if args[1] == "fingerprint":
            out = "e" * 64 + "\n"
        else:
            out = json.dumps({"layout": 1, "count": 0, "manifest": {}, "documents": {}})
        return subprocess.CompletedProcess(list(argv), 0, out, "")

    monkeypatch.setattr(evidence, "run_capture", capture)
    return calls


def test_collect_evidence_uses_only_read_only_commands_and_the_run_manifests(
    isolated_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config()
    settings = Settings(data_dir=tmp_path / "data", workers=2)
    runs = settings.runs_dir
    first, _ = _catalog(settings, [True, False])
    _manifest(runs, "orch-unit", done=("a", "b"))
    _manifest(runs, "pass2-orch-unit", released=(first,))
    _manifest(runs, "annotate-orch-unit-0123abcd", done=("a",))
    _manifest(runs, "annotate-orch-unit-x-0123abcd", done=("a", "b", "c"))  # another run
    _manifest(runs, "index-orch-unit-index", done=("a",), failed=("b",))
    calls = _fake_queries(monkeypatch)
    found = evidence.collect_evidence(config, settings, dict.fromkeys(STAGES, 0))
    assert calls == [
        ["corpus", "fingerprint", "orch-unit"],
        ["corpus", "documents", "orch-unit", "--index-name", "orch-unit-index"],
    ]
    assert found.fingerprint == "e" * 64
    assert found.shards == {
        "pass1": ShardTally(total=2, done=2),
        "pass2": ShardTally(total=1, done=1),
        "annotate": ShardTally(total=1, done=1),
        "index": ShardTally(total=2, done=1),
    }


@pytest.mark.parametrize(
    ("rendered", "released", "failed", "expected"),
    [
        # Pass 2 releases a claim once the catalog says rendered (it never marks it done)
        ([True, True], (0, 1), (), ShardTally(total=2, done=2)),
        # released by an interrupted run: the episode is not rendered
        ([True, False], (0, 1), (), ShardTally(total=2, done=1)),
        # a failed render is never complete, whatever else is rendered
        ([True, True], (0,), (1,), ShardTally(total=2, done=1)),
    ],
)
def test_a_pass2_shard_counts_as_done_only_when_the_catalog_says_rendered(
    isolated_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rendered: list[bool],
    released: tuple[int, ...],
    failed: tuple[int, ...],
    expected: ShardTally,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    ids = _catalog(settings, rendered)
    _manifest(
        settings.runs_dir,
        "pass2-orch-unit",
        released=[ids[i] for i in released],
        failed=[ids[i] for i in failed],
    )
    _fake_queries(monkeypatch)
    found = evidence.collect_evidence(make_config(), settings, {})
    assert found.shards == {"pass2": expected}


def test_a_failed_evidence_command_is_an_error_without_paths(
    isolated_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def capture(argv: Sequence[str], *, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(list(argv), 1, "", f"error: {tmp_path}/x missing\n")

    monkeypatch.setattr(evidence, "run_capture", capture)
    settings = Settings(data_dir=tmp_path / "data")
    with pytest.raises(evidence.EvidenceError, match="corpus fingerprint") as failed:
        evidence.collect_evidence(make_config(), settings, {})
    assert str(tmp_path) not in str(failed.value)


def test_importing_the_entry_point_does_not_import_dagster() -> None:
    code = (
        "import sys, robosearch.orchestration.__main__, robosearch.orchestration.compare, "
        "robosearch.orchestration.evidence, robosearch.orchestration.runner\n"
        "assert 'dagster' not in sys.modules, 'dagster imported'\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
