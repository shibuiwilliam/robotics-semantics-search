"""Tests for the Phase 2 CLI commands (PLAN.md P2-17): annotate, index, search, train-ts, serve.

Hermetic and fast. The stage callables are replaced by fakes (monkeypatched at the module the CLI
imports from lazily); ``search`` and ``serve --check`` additionally run end to end against a tiny
real ``LocalIndexBackend`` index with mock-tier embedders. The real runs on the lake are done by
hand under the heavy lock (see the task report).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.api.config import DEFAULT_HOST, MAX_TOP_K
from robosearch.cli import _DEFAULT_HOST, _MAX_TOP_K, app  # pyright: ignore[reportPrivateUsage]
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline._annotate.config import AnnotatorConfig
from robosearch.pipeline.annotator import AnnotateReport
from robosearch.pipeline.indexer import (
    IndexBuildError,
    IndexBuildMismatchError,
    IndexLedgerError,
    IndexReport,
)
from robosearch.pipeline.ts_encoder import TrainTsReport
from robosearch.schemas import IndexManifest, ManifestMismatchError, uri_from_local_path
from robosearch.settings import Settings, get_settings
from robosearch.storage.run_manifest import create_run
from tests.integration.contract_support import base_manifest, make_doc, replace_vector_field

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

_VOLATILE_ENV = ("PYTEST_CURRENT_TEST",)


def _environ_snapshot() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _VOLATILE_ENV}


@pytest.fixture(autouse=True)
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    before = _environ_snapshot()
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k not in _VOLATILE_ENV]:
            del os.environ[key]
        os.environ.update(before)


runner = CliRunner()


def _error_lines(stderr: str) -> list[str]:
    """The ``error:`` lines (advisory heavy-job notices share stderr)."""
    return [ln for ln in stderr.splitlines() if ln.startswith("error:")]


RUN = "bench-x"
SECRET_PATH = "/Users/someone/private/data/lake/episodes/x"


# --------------------------------------------------------------------------- annotate
def _annotate_report(**overrides: Any) -> AnnotateReport:
    fields: dict[str, Any] = {
        "run_id": RUN,
        "annotation_config_sha256": "ab" * 32,
        "episodes_total": 3,
        "annotated": 1,
        "recovered": 2,
        "skipped": {"e3": "failure_mode:divergence"},
        "segments_annotated": 10,
        "segments_total": 30,
        "segments_by_type": {"sliding_2s": 20, "event_phase": 10},
        "rendered_episodes": 1,
        "wall_sec": 1.5,
    }
    fields.update(overrides)
    return AnnotateReport(**fields)


class AnnotateCalls:
    def __init__(self) -> None:
        self.run_ids: list[str] = []
        self.kwargs: list[dict[str, Any]] = []
        self.report: AnnotateReport = _annotate_report()
        self.raises: BaseException | None = None
        self.events: list[tuple[str, str]] = []


@pytest.fixture
def fake_annotate(monkeypatch: pytest.MonkeyPatch) -> AnnotateCalls:
    calls = AnnotateCalls()

    def annotate_run(run_id: str, **kwargs: Any) -> AnnotateReport:
        calls.run_ids.append(run_id)
        calls.kwargs.append(kwargs)
        for eid, status in calls.events:
            kwargs["progress"](eid, status)
        if calls.raises is not None:
            raise calls.raises
        return calls.report

    monkeypatch.setattr("robosearch.pipeline.annotator.annotate_run", annotate_run)
    return calls


def test_annotate_passes_run_and_settings_and_defaults_the_vlm_off(
    fake_annotate: AnnotateCalls, tmp_path: Path
) -> None:
    data = tmp_path / "d"
    result = runner.invoke(app, ["--data-dir", str(data), "annotate", "--run-id", RUN])
    assert result.exit_code == 0, result.output
    assert fake_annotate.run_ids == [RUN]
    kwargs = fake_annotate.kwargs[0]
    assert kwargs["settings"].data_dir == data.resolve()
    assert isinstance(kwargs["config"], AnnotatorConfig)
    assert kwargs["config"].vlm.enabled is False  # ADR-0004: off by default
    assert kwargs["episode_ids"] is None
    assert f"annotate run_id={RUN}" in result.stdout
    assert "annotated 1, recovered 2, skipped 1, failed 0, busy 0" in result.stdout
    assert "segments: 30 total" in result.stdout


def test_annotate_vlm_flag_and_episode_ids(fake_annotate: AnnotateCalls) -> None:
    argv = ["annotate", "--vlm", "--episode-id", "e1", "--episode-id", "e2"]
    assert runner.invoke(app, argv).exit_code == 0
    assert fake_annotate.run_ids == ["latest"]  # the stage resolves the alias
    kwargs = fake_annotate.kwargs[0]
    assert kwargs["config"].vlm.enabled is True
    assert kwargs["episode_ids"] == ["e1", "e2"]
    assert runner.invoke(app, ["annotate", "--no-vlm"]).exit_code == 0
    assert fake_annotate.kwargs[1]["config"].vlm.enabled is False


def test_annotate_json_prints_the_report_dict_only_on_stdout(fake_annotate: AnnotateCalls) -> None:
    result = runner.invoke(app, ["annotate", "--run-id", RUN, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == fake_annotate.report.to_dict()


def test_annotate_progress_is_compact_and_failures_are_immediate(
    fake_annotate: AnnotateCalls,
) -> None:
    fake_annotate.events = [(f"e{i}", "recovered") for i in range(50)] + [("bad", "busy")]
    result = runner.invoke(app, ["annotate", "--run-id", RUN])
    assert result.exit_code == 0, result.output  # the fake report is ok; busy is only printed
    lines = result.stderr.splitlines()
    assert "annotate: busy bad" in lines
    counts = [ln for ln in lines if ln.startswith("annotate: ") and "episodes (" in ln]
    assert [ln.split()[1] for ln in counts] == ["25", "50"]
    assert "recovered=25" in counts[0]


def test_annotate_failed_episodes_exit_1_with_scrubbed_message(
    fake_annotate: AnnotateCalls,
) -> None:
    fake_annotate.report = _annotate_report(failed={"e9": f"OSError: cannot read {SECRET_PATH}"})
    result = runner.invoke(app, ["annotate", "--run-id", RUN])
    assert result.exit_code == 1
    assert "annotate incomplete: 1 failed" in result.stderr
    assert SECRET_PATH not in result.stderr and "<path>" in result.stderr
    assert f"--run-id {RUN}" in result.stderr
    busy = _annotate_report(busy=["e4"])
    fake_annotate.report = busy
    assert runner.invoke(app, ["annotate", "--run-id", RUN]).exit_code == 1


def test_annotate_failed_json_still_prints_the_report_then_exits_1(
    fake_annotate: AnnotateCalls,
) -> None:
    fake_annotate.report = _annotate_report(failed={"e9": "boom"})
    result = runner.invoke(app, ["annotate", "--run-id", RUN, "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["failed"] == {"e9": "boom"}


def test_annotate_stage_error_is_one_scrubbed_line(fake_annotate: AnnotateCalls) -> None:
    fake_annotate.raises = ValueError(f"no episodes of run 'x' in {SECRET_PATH}")
    result = runner.invoke(app, ["annotate", "--run-id", RUN])
    assert result.exit_code == 1
    assert result.stderr.strip() == "error: ValueError: no episodes of run 'x' in <path>"


def test_annotate_unsafe_run_id_is_a_usage_error(fake_annotate: AnnotateCalls) -> None:
    result = runner.invoke(app, ["annotate", "--run-id", "../../x"])
    assert result.exit_code == 2
    assert fake_annotate.run_ids == []


# --------------------------------------------------------------------------- index
def _index_report(**overrides: Any) -> IndexReport:
    fields: dict[str, Any] = {
        "index_name": RUN,
        "run_id": RUN,
        "annotation_config_sha256": "cd" * 32,
        "vector_fields": {"text_emb": "m@rev"},
        "episodes_total": 3,
        "episodes_annotated": 3,
        "skipped_done": 3,
        "docs_in_index": 30,
        "vectors_by_field": {"text_emb": 30},
        "index_bytes": 2048,
        "wall_sec": 0.5,
    }
    fields.update(overrides)
    return IndexReport(**fields)


class IndexCalls:
    def __init__(self) -> None:
        self.run_ids: list[str] = []
        self.kwargs: list[dict[str, Any]] = []
        self.report: IndexReport = _index_report()
        self.raises: BaseException | None = None


@pytest.fixture
def fake_index(monkeypatch: pytest.MonkeyPatch) -> IndexCalls:
    calls = IndexCalls()

    def index_run(run_id: str, **kwargs: Any) -> IndexReport:
        calls.run_ids.append(run_id)
        calls.kwargs.append(kwargs)
        if calls.raises is not None:
            raise calls.raises
        return calls.report

    monkeypatch.setattr("robosearch.pipeline.indexer.index_run", index_run)
    return calls


def test_index_name_defaults_to_the_run_id(fake_index: IndexCalls) -> None:
    result = runner.invoke(app, ["index", "--run-id", RUN])
    assert result.exit_code == 0, result.output
    assert fake_index.run_ids == [RUN]
    kwargs = fake_index.kwargs[0]
    assert kwargs["index_name"] == RUN
    assert kwargs["rebuild"] is False
    assert f"index name={RUN} run_id={RUN}" in result.stdout
    assert "vectors: text_emb=m@rev (30 fed now)" in result.stdout


def test_index_latest_resolves_through_the_runs_dir_and_strips_the_stage_prefix(
    fake_index: IndexCalls,
) -> None:
    runs_dir = get_settings().runs_dir
    create_run(runs_dir, "pass1", {"k": 1}, run_id=RUN)
    create_run(runs_dir, "pass2", {"k": 2}, run_id=f"pass2-{RUN}")
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 0, result.output
    assert fake_index.run_ids == [RUN]
    assert fake_index.kwargs[0]["index_name"] == RUN  # the resolved id, not "latest"


def test_index_latest_without_runs_is_one_error_line(fake_index: IndexCalls) -> None:
    result = runner.invoke(app, ["index"])
    assert result.exit_code == 1
    assert result.stderr.startswith("error: ")
    assert len(result.stderr.strip().splitlines()) == 1
    assert fake_index.run_ids == []


def test_index_explicit_name_and_rebuild(fake_index: IndexCalls) -> None:
    result = runner.invoke(
        app, ["index", "--run-id", RUN, "--index-name", "mine", "--rebuild", "--backend", "local"]
    )
    assert result.exit_code == 0, result.output
    assert fake_index.kwargs[0]["index_name"] == "mine"
    assert fake_index.kwargs[0]["rebuild"] is True


def test_index_json_prints_the_report_dict(fake_index: IndexCalls) -> None:
    result = runner.invoke(app, ["index", "--run-id", RUN, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == fake_index.report.to_dict()


@pytest.mark.parametrize("extra", [["--backend", "vespa"], ["--export-vespa"]])
def test_index_vespa_is_a_clear_phase5_error(fake_index: IndexCalls, extra: list[str]) -> None:
    result = runner.invoke(app, ["index", "--run-id", RUN, *extra])
    assert result.exit_code == 2
    assert "Phase 5" in result.stderr
    assert fake_index.run_ids == []


def test_index_rejects_an_unsafe_index_name(fake_index: IndexCalls) -> None:
    result = runner.invoke(app, ["index", "--run-id", RUN, "--index-name", "../evil"])
    assert result.exit_code == 2  # usage error (RV-2 P2-16f1: invalid names are rejected up front)
    assert fake_index.run_ids == []


@pytest.mark.parametrize(
    "error",
    [
        ManifestMismatchError(["text_emb.revision: a != b"]),
        IndexBuildMismatchError("the ledger was built with another configuration"),
        IndexLedgerError("the ledger claims more documents than the index holds"),
    ],
)
def test_index_mismatch_errors_hint_at_rebuild(fake_index: IndexCalls, error: Exception) -> None:
    fake_index.raises = error
    result = runner.invoke(app, ["index", "--run-id", RUN])
    assert result.exit_code == 1
    assert "use --rebuild" in result.stderr
    assert len(_error_lines(result.stderr)) == 1


def test_index_without_annotations_says_to_annotate_first(fake_index: IndexCalls) -> None:
    fake_index.raises = IndexBuildError(f"run {RUN} has no annotation records")
    result = runner.invoke(app, ["index", "--run-id", RUN])
    assert result.exit_code == 1
    assert f"robosearch annotate --run-id {RUN}" in result.stderr
    assert "--rebuild" not in result.stderr


def test_index_incomplete_report_exits_1_with_scrubbed_detail(fake_index: IndexCalls) -> None:
    fake_index.report = _index_report(failed={"e1": f"OSError: {SECRET_PATH}"}, rejected=2)
    result = runner.invoke(app, ["index", "--run-id", RUN])
    assert result.exit_code == 1
    assert "index incomplete: 1 failed" in result.stderr
    assert SECRET_PATH not in result.stderr
    assert f"--index-name {RUN}" in result.stderr


# --------------------------------------------------------------------------- search + serve
PROVIDERS_YAML = """\
text_embed: {tier: mock, provider: mock, dims: 16}
video_embed: {tier: mock, provider: mock, dims: 8}
ts_embed: {tier: mock, provider: mock, dims: 8}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
"""


def _mock_manifest() -> IndexManifest:
    manifest = base_manifest()
    for vf in manifest.vector_fields:
        manifest = replace_vector_field(manifest, vf.field, model="mock", revision="mock")
    return manifest


def _build_mock_index(settings: Settings, name: str) -> None:
    path = settings.index_dir / name
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), _mock_manifest(), create=True)
    report = backend.feed([make_doc(i, episode=i) for i in range(4)])
    assert report.n_failed == 0, report.errors
    backend.close()


@pytest.fixture
def mock_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    """``<data_dir>/index/default`` (4 segments) + providers.yaml with mock-tier embedders."""
    providers = tmp_path / "providers.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(providers))
    from robosearch.settings import clear_settings_cache

    clear_settings_cache()
    settings = get_settings()
    _build_mock_index(settings, "default")
    return settings


def test_search_prints_a_ranked_table_from_a_real_index(mock_index: Settings) -> None:
    result = runner.invoke(app, ["search", "alpha beta", "--top-k", "3"])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].split()[:3] == ["#", "segment_id", "robot"]
    rows = [ln for ln in lines[1:] if ln[:1].isdigit() or ln[:1] == " "]
    assert 1 <= len([r for r in rows if r.split()[0].isdigit()]) <= 3
    assert "franka_emika_panda" in result.stdout
    assert "legs: " in result.stdout
    assert str(mock_index.data_dir) not in result.output


def test_search_json_is_the_full_result_and_stdout_is_pure_json(mock_index: Settings) -> None:
    result = runner.invoke(app, ["search", "alpha beta", "--top-k", "2", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["index_name"] == "default"
    assert payload["query"] == "alpha beta"
    assert len(payload["hits"]) <= 2
    hit = payload["hits"][0]
    assert {"segment_id", "rank", "score", "robot_model", "caption_en", "channel_ranks"} <= set(hit)
    assert hit["rank"] == 1
    assert {leg["leg_id"] for leg in payload["legs"]}
    assert "total" in payload["timings_ms"]
    assert str(mock_index.data_dir) not in result.stdout


def test_search_profile_option_is_applied(mock_index: Settings) -> None:
    result = runner.invoke(app, ["search", "alpha beta", "--profile", "SCENE_DISCOVERY", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["ranking_profile"] == "scene_discovery"


def test_search_japanese_query_round_trips_without_escaping(mock_index: Settings) -> None:
    result = runner.invoke(app, ["search", "摩擦が0.3以下で物体が滑った", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["query"] == "摩擦が0.3以下で物体が滑った"
    assert "摩擦" in result.stdout  # ensure_ascii=False


def test_search_missing_index_is_one_clear_line_without_paths(mock_index: Settings) -> None:
    result = runner.invoke(app, ["search", "franka", "--index-name", "nope"])
    assert result.exit_code == 1
    err = result.stderr.strip()
    assert len(err.splitlines()) == 1
    assert "no index named 'nope'" in err and "available: default" in err
    assert "robosearch index" in err
    assert str(mock_index.data_dir) not in err and "Traceback" not in result.output


def test_search_with_no_index_at_all(tmp_path: Path) -> None:
    result = runner.invoke(app, ["search", "franka"])
    assert result.exit_code == 1
    assert "no index has been built yet" in result.stderr


def test_search_manifest_mismatch_exits_1_with_the_rebuild_hint(
    mock_index: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    other = tmp_path / "other.yaml"
    other.write_text(PROVIDERS_YAML.replace("dims: 16", "dims: 12"), encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(other))
    from robosearch.settings import clear_settings_cache

    clear_settings_cache()
    result = runner.invoke(app, ["search", "franka"])
    assert result.exit_code == 1
    assert "manifest mismatch" in result.stderr and "--rebuild" in result.stderr
    assert str(mock_index.data_dir) not in result.stderr


def test_search_closes_the_services_even_when_the_query_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[bool] = []

    class _Orch:
        def search(self, *_a: object, **_k: object) -> object:
            raise ValueError(f"bad query near {SECRET_PATH}")

    class _Services:
        orchestrator = _Orch()

        def close(self) -> None:
            closed.append(True)

    def build(*_args: object, **_kwargs: object) -> _Services:
        return _Services()

    monkeypatch.setattr("robosearch.api.state.build_default_services", build)
    result = runner.invoke(app, ["search", "x"])
    assert result.exit_code == 1
    assert _error_lines(result.stderr) == ["error: ValueError: bad query near <path>"]
    assert closed == [True]


@pytest.mark.parametrize("argv", [["search"], ["search", "x", "--top-k", "0"],
                                  ["search", "x", "--top-k", "201"],
                                  ["search", "x", "--profile", "nonsense"]])  # fmt: skip
def test_search_usage_errors_exit_2(argv: list[str]) -> None:
    assert runner.invoke(app, argv).exit_code == 2


def test_cli_constants_match_the_api_layer() -> None:
    assert _DEFAULT_HOST == DEFAULT_HOST == "127.0.0.1"
    assert _MAX_TOP_K == MAX_TOP_K


# --------------------------------------------------------------------------- serve
@pytest.fixture
def fake_uvicorn(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def run(application: object, **kwargs: Any) -> None:
        calls.append({"app": application, **kwargs})

    monkeypatch.setattr("uvicorn.run", run)
    return calls


def test_serve_binds_loopback_by_default(
    fake_uvicorn: list[dict[str, Any]], mock_index: Settings
) -> None:
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 0, result.output
    [call] = fake_uvicorn
    assert (call["host"], call["port"]) == ("127.0.0.1", 8000)
    assert call["app"].state.robosearch.settings.data_dir == mock_index.data_dir


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "127.0.0.2"])
def test_serve_accepts_loopback_hosts(
    fake_uvicorn: list[dict[str, Any]], mock_index: Settings, host: str
) -> None:
    result = runner.invoke(app, ["serve", "--host", host, "--port", "9001"])
    assert result.exit_code == 0, result.output
    assert fake_uvicorn[0]["host"] == host and fake_uvicorn[0]["port"] == 9001
    assert "warning" not in result.stderr.lower().replace("starting degraded", "")


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "::", "example.com"])
def test_serve_refuses_non_loopback_hosts(fake_uvicorn: list[dict[str, Any]], host: str) -> None:
    result = runner.invoke(app, ["serve", "--host", host])
    assert result.exit_code == 2
    assert "--allow-remote" in result.stderr
    assert fake_uvicorn == []


def test_serve_allow_remote_binds_with_a_visible_warning(
    fake_uvicorn: list[dict[str, Any]], mock_index: Settings
) -> None:
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--allow-remote"])
    assert result.exit_code == 0, result.output
    assert fake_uvicorn[0]["host"] == "0.0.0.0"
    assert "warning: serving on non-loopback address '0.0.0.0' without authentication" in (
        result.stderr
    )


def test_serve_without_an_index_warns_but_starts_degraded(
    fake_uvicorn: list[dict[str, Any]], tmp_path: Path
) -> None:
    result = runner.invoke(app, ["serve", "--index-name", "nope"])
    assert result.exit_code == 0, result.output
    assert "starting degraded" in result.stderr and "no index" in result.stderr
    assert len(fake_uvicorn) == 1


def test_serve_check_runs_startup_and_shutdown_and_prints_health(
    fake_uvicorn: list[dict[str, Any]], mock_index: Settings
) -> None:
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output
    assert fake_uvicorn == []  # nothing was bound
    assert "serve check: ok (index 'default')" in result.stdout
    assert "segments: 4" in result.stdout
    assert "reranker IdentityReranker" in result.stdout
    assert "vectors: text_emb=mock@mock dims=16" in result.stdout
    assert str(mock_index.data_dir) not in result.output
    # the lifespan released the single-writer index lock: it can be opened again
    assert runner.invoke(app, ["serve", "--check"]).exit_code == 0


def test_serve_check_json_is_the_health_body(mock_index: Settings) -> None:
    result = runner.invoke(app, ["serve", "--check", "--json"])
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["status"] == "ok" and body["index"]["segment_count"] == 4


def test_serve_check_degraded_exits_1(fake_uvicorn: list[dict[str, Any]], tmp_path: Path) -> None:
    result = runner.invoke(app, ["serve", "--check", "--index-name", "nope"])
    assert result.exit_code == 1
    assert "serve check: degraded (index_unavailable)" in result.stdout
    assert "would start degraded" in result.stderr
    assert fake_uvicorn == []


def test_serve_check_manifest_mismatch_is_degraded(
    mock_index: Settings, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    other = tmp_path / "other.yaml"
    other.write_text(PROVIDERS_YAML.replace("dims: 16", "dims: 12"), encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(other))
    from robosearch.settings import clear_settings_cache

    clear_settings_cache()
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 1
    assert "manifest_mismatch" in result.stderr


def test_serve_option_validation() -> None:
    assert runner.invoke(app, ["serve", "--port", "0"]).exit_code == 2
    assert runner.invoke(app, ["serve", "--port", "70000"]).exit_code == 2
    assert runner.invoke(app, ["serve", "--index-name", "../x", "--check"]).exit_code == 2


# --------------------------------------------------------------------------- train-ts
def _ts_report(revision: str, **overrides: Any) -> TrainTsReport:
    fields: dict[str, Any] = {
        "n_pool": 200,
        "n_episodes": 120,
        "n_skipped": 3,
        "n_windows": 4000,
        "n_rows": 90_000,
        "split_digest": "0123456789abcdef",
        "artifact_path": str(Path.cwd() / "configs" / "pipeline" / "ts_summary.json"),
        "revision": revision,
        "dims": 80,
        "written": False,
        "seconds": 0.4,
    }
    fields.update(overrides)
    return TrainTsReport(**fields)


class TrainTsCalls:
    def __init__(self) -> None:
        self.args: list[tuple[Path | None, Path | None]] = []
        self.revision = ""
        self.raises: BaseException | None = None


@pytest.fixture
def fake_train_ts(monkeypatch: pytest.MonkeyPatch) -> TrainTsCalls:
    calls = TrainTsCalls()
    calls.revision = get_settings().load_providers().get("ts_embed").revision or ""

    def train_ts_summary(
        config_path: Path | None = None, *, output: Path | None = None, **_k: Any
    ) -> TrainTsReport:
        calls.args.append((config_path, output))
        if calls.raises is not None:
            raise calls.raises
        return _ts_report(calls.revision)

    monkeypatch.setattr("robosearch.pipeline.ts_encoder.train_ts_summary", train_ts_summary)
    return calls


def test_train_ts_prints_the_revision_and_succeeds_when_it_matches(
    fake_train_ts: TrainTsCalls,
) -> None:
    result = runner.invoke(app, ["train-ts"])
    assert result.exit_code == 0, result.output
    assert fake_train_ts.args == [(None, None)]
    assert f"revision: {fake_train_ts.revision}" in result.stdout
    assert "n_windows" not in result.stdout and "windows 4000" in result.stdout
    assert "episodes: 120 used of 200" in result.stdout
    assert "(match)" in result.stdout
    assert "written: false" in result.stdout
    assert str(Path.cwd()) not in result.output  # artifact shown repo-relative


def test_train_ts_default_output_with_a_different_revision_fails(
    fake_train_ts: TrainTsCalls,
) -> None:
    fake_train_ts.revision = "f" * 40
    result = runner.invoke(app, ["train-ts"])
    assert result.exit_code == 1
    assert "DIFFERS" in result.stdout
    assert "update providers.yaml" in result.stderr and "f" * 40 in result.stderr


def test_train_ts_custom_output_with_a_different_revision_only_reports(
    fake_train_ts: TrainTsCalls, tmp_path: Path
) -> None:
    fake_train_ts.revision = "f" * 40
    out = tmp_path / "ts.json"
    result = runner.invoke(app, ["train-ts", "--output", str(out)])
    assert result.exit_code == 0, result.output
    assert fake_train_ts.args == [(None, out.resolve())]
    assert "DIFFERS" in result.stdout


def test_train_ts_config_is_resolved_and_json_is_machine_readable(
    fake_train_ts: TrainTsCalls,
) -> None:
    result = runner.invoke(
        app, ["train-ts", "--config", "configs/pipeline/ts_encoder.yaml", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["revision"] == fake_train_ts.revision
    assert payload["matches_pinned"] is True and payload["pinned_revision"] == payload["revision"]
    assert payload["artifact_path"] == "configs/pipeline/ts_summary.json"
    [(config_path, _)] = fake_train_ts.args
    assert config_path is not None and config_path.name == "ts_encoder.yaml"


def test_train_ts_missing_config_and_stage_errors_are_one_line(
    fake_train_ts: TrainTsCalls, tmp_path: Path
) -> None:
    result = runner.invoke(app, ["train-ts", "--config", str(tmp_path / "nope.yaml")])
    assert result.exit_code == 1 and "config file not found: nope.yaml" in result.stderr
    fake_train_ts.raises = ValueError(f"no episodes in {SECRET_PATH}")
    result = runner.invoke(app, ["train-ts"])
    assert result.exit_code == 1
    assert result.stderr.strip() == "error: ValueError: no episodes in <path>"


# --------------------------------------------------------------------------- stub + help
def test_help_lists_the_phase2_commands() -> None:
    out = runner.invoke(app, ["--help"]).stdout
    for command in ("annotate", "index", "search", "train-ts", "serve", "train"):
        assert command in out


# --------------------------------------------------------------------------- lazy imports
def test_importing_the_cli_does_not_load_heavy_packages() -> None:
    """``import robosearch.cli`` (and ``--help``) stay light: no torch, transformers, mlx,
    fastapi, uvicorn, numpy, mujoco or zarr; the commands import them lazily."""
    code = (
        "import sys\n"
        "import robosearch.cli\n"
        "from typer.testing import CliRunner\n"
        "assert CliRunner().invoke(robosearch.cli.app, ['--help']).exit_code == 0\n"
        "heavy = ('torch', 'transformers', 'mlx', 'fastapi', 'uvicorn', 'starlette', 'numpy',\n"
        "         'mujoco', 'zarr', 'duckdb', 'tantivy', 'lightgbm', 'sentence_transformers')\n"
        "loaded = sorted(m for m in heavy if m in sys.modules)\n"
        "print('LOADED=' + ','.join(loaded))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "LOADED="
