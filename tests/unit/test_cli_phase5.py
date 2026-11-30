"""CLI wiring of the Phase 5 options (ADR-0014..0018): ``pass1 --backend/--max-steps``,
``index --backend vespa``, ``logs sync``, ``serve`` on a remote lake and ``corpus documents``.

Hermetic: the stage callables and the service clients are fakes; no server is contacted.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.cli import app
from robosearch.index._vespa.client import PyvespaTransport
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.index.vespa_backend import IndexNotOwnedError, VespaIndexBackendFactory
from robosearch.ltr.log_sink import BackfillReport
from robosearch.pipeline.indexer import IndexReport
from robosearch.schemas import IndexManifest, SegmentDocument, uri_from_local_path
from robosearch.schemas.errors import IndexUnavailableError, LogSinkError
from robosearch.schemas.physics import PhysicsBackend
from robosearch.settings import Settings, clear_settings_cache, get_settings
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim.episode_ids import check_run_id
from robosearch.sim.pass1_physics import Pass1Summary
from tests.integration.contract_support import base_manifest, make_doc

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

_VOLATILE_ENV = ("PYTEST_CURRENT_TEST",)


@pytest.fixture(autouse=True)
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    before = {k: v for k, v in os.environ.items() if k not in _VOLATILE_ENV}
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k not in _VOLATILE_ENV]:
            del os.environ[key]
        os.environ.update(before)


runner = CliRunner()
RUN = "bench-x"


def _errors(stderr: str) -> list[str]:
    return [ln for ln in stderr.splitlines() if ln.startswith("error:")]


# --------------------------------------------------------------------------- pass1
class Pass1Calls:
    def __init__(self) -> None:
        self.configs: list[Pass1Config] = []
        self.run_ids: list[str] = []
        self.raises: BaseException | None = None


@pytest.fixture
def fake_pass1(monkeypatch: pytest.MonkeyPatch) -> Pass1Calls:
    calls = Pass1Calls()

    def run_pass1(config: Pass1Config, *, run_id: str, **_: object) -> Pass1Summary:
        calls.configs.append(config)
        calls.run_ids.append(run_id)
        if calls.raises is not None:
            raise calls.raises
        return Pass1Summary(
            run_id=run_id,
            n_episodes=config.n_episodes,
            shards_total=1,
            shards_done=1,
            failed_shards=[],
            skipped_shards=[],
            episodes_done=config.n_episodes,
            episodes_run=0,
            episodes_recovered=0,
            failures_by_mode={},
            bytes_written=0,
            wall_sec=0.1,
            sec_per_episode=None,
            episodes_per_hour=None,
            workers=0,
        )

    monkeypatch.setattr("robosearch.sim.pass1_physics.run_pass1", run_pass1)
    return calls


def _config_file(tmp_path: Path, name: str = "mycfg.yaml", **fields: object) -> str:
    body = {"dr_spec": "configs/sim/dr/default.yaml", "n_episodes": 4, "run_seed": 1, **fields}
    path = tmp_path / name
    path.write_text("".join(f"{k}: {v}\n" for k, v in body.items()), encoding="utf-8")
    return str(path)


def test_pass1_without_the_new_options_keeps_the_config_and_the_run_id(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    plain = _config_file(tmp_path)
    capped = _config_file(tmp_path, "capped.yaml", physics_backend="mjx", max_steps=50)
    assert runner.invoke(app, ["pass1", "--config", plain]).exit_code == 0
    assert runner.invoke(app, ["pass1", "--config", capped]).exit_code == 0
    first, second = fake_pass1.configs
    assert (first.physics_backend, first.max_steps) == (PhysicsBackend.mujoco, None)
    assert (second.physics_backend, second.max_steps) == (PhysicsBackend.mjx, 50)
    assert fake_pass1.run_ids == ["mycfg-s1-n4", "capped-s1-n4"]


def test_pass1_backend_and_max_steps_override_the_config(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    cfg = _config_file(tmp_path)
    argv = ["pass1", "--config", cfg, "--backend", "mjx", "--max-steps", "200"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert fake_pass1.configs[0].physics_backend is PhysicsBackend.mjx
    assert fake_pass1.configs[0].max_steps == 200
    # another generation recipe: not the id of the plain run
    assert fake_pass1.run_ids == ["mycfg-s1-n4-mjx-t200"]


def test_pass1_options_equal_to_the_config_do_not_change_the_run_id(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    cfg = _config_file(tmp_path, max_steps=7)
    argv = ["pass1", "--config", cfg, "--backend", "MuJoCo", "--max-steps", "7"]
    assert runner.invoke(app, argv).exit_code == 0
    assert fake_pass1.run_ids == ["mycfg-s1-n4"]


def test_pass1_derived_run_id_with_options_stays_valid_for_long_names(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    cfg = _config_file(tmp_path, "x" * 80 + ".yaml")
    argv = ["pass1", "--config", cfg, "--backend", "mjx", "--max-steps", "123456789"]
    argv += ["--seed", str(2**40), "--episodes", "10000000"]
    assert runner.invoke(app, argv).exit_code == 0
    run_id = fake_pass1.run_ids[0]
    check_run_id(run_id)
    assert run_id.endswith("-mjx-t123456789") and len(run_id) <= 64


def test_pass1_explicit_run_id_is_used_as_given(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    argv = ["pass1", "--config", _config_file(tmp_path), "--backend", "mjx", "--run-id", "mine"]
    assert runner.invoke(app, argv).exit_code == 0
    assert fake_pass1.run_ids == ["mine"]


@pytest.mark.parametrize(
    "extra", [["--backend", "warp"], ["--max-steps", "0"], ["--max-steps", "x"]]
)
def test_pass1_invalid_new_options_are_usage_errors(
    fake_pass1: Pass1Calls, extra: list[str]
) -> None:
    assert runner.invoke(app, ["pass1", *extra]).exit_code == 2
    assert fake_pass1.configs == []


def test_pass1_help_documents_the_new_options() -> None:
    out = runner.invoke(app, ["pass1", "--help"], terminal_width=200).stdout
    assert "--backend" in out and "--max-steps" in out


def test_pass1_without_the_mjx_extra_says_how_to_install_it(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    fake_pass1.raises = ModuleNotFoundError("No module named 'jax'", name="jax")
    argv = ["pass1", "--config", _config_file(tmp_path), "--backend", "mjx"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 1
    assert "--extra mjx" in _errors(result.stderr)[0]


def test_pass1_an_unrelated_import_error_is_not_relabelled(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    fake_pass1.raises = ModuleNotFoundError("No module named 'zzz'", name="zzz")
    result = runner.invoke(app, ["pass1", "--config", _config_file(tmp_path)])
    assert result.exit_code == 1 and "mjx" not in result.stderr


def test_pass1_on_mjx_recommends_the_heavy_lock_even_for_a_tiny_run(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    cfg = _config_file(tmp_path)
    assert "heavy_lock.py" not in runner.invoke(app, ["pass1", "--config", cfg]).stderr
    on_mjx = runner.invoke(app, ["pass1", "--config", cfg, "--backend", "mjx"])
    assert "heavy_lock.py" in on_mjx.stderr


# --------------------------------------------------------------------------- index
class IndexCalls:
    def __init__(self) -> None:
        self.kwargs: list[dict[str, Any]] = []
        self.raises: BaseException | None = None


@pytest.fixture
def fake_index(monkeypatch: pytest.MonkeyPatch) -> IndexCalls:
    calls = IndexCalls()

    def index_run(run_id: str, **kwargs: Any) -> IndexReport:
        calls.kwargs.append(kwargs)
        if calls.raises is not None:
            raise calls.raises
        return IndexReport(
            index_name=kwargs["index_name"], run_id=run_id, annotation_config_sha256="a" * 64
        )

    monkeypatch.setattr("robosearch.pipeline.indexer.index_run", index_run)
    return calls


def test_index_defaults_to_the_local_backend_factory(fake_index: IndexCalls) -> None:
    result = runner.invoke(app, ["index", "--run-id", RUN])
    assert result.exit_code == 0, result.output
    assert fake_index.kwargs[0]["backend_factory"] is None  # index_run's local default
    assert "vespa" not in result.stdout


def test_index_backend_vespa_passes_the_vespa_factory(fake_index: IndexCalls) -> None:
    result = runner.invoke(app, ["index", "--run-id", RUN, "--backend", "vespa", "--rebuild"])
    assert result.exit_code == 0, result.output
    assert isinstance(fake_index.kwargs[0]["backend_factory"], VespaIndexBackendFactory)
    assert fake_index.kwargs[0]["rebuild"] is True
    assert "backend=vespa" in result.stdout


@pytest.mark.parametrize("backend", ["local", "vespa"])
def test_index_export_vespa_is_still_refused(fake_index: IndexCalls, backend: str) -> None:
    argv = ["index", "--run-id", RUN, "--backend", backend, "--export-vespa"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 2
    assert "--export-vespa" in result.stderr and "--backend vespa" in result.stderr
    assert fake_index.kwargs == []


def test_index_vespa_without_the_layout_names_the_deploy_command(fake_index: IndexCalls) -> None:
    deploy = "uv run --no-sync python scripts/vespa_deploy.py deploy --layout 768,768,768,80,0"
    fake_index.raises = IndexUnavailableError(
        "no deployed Vespa schema covers the vector fields of this index; deploy it with: " + deploy
    )
    result = runner.invoke(app, ["index", "--run-id", RUN, "--backend", "vespa"])
    assert result.exit_code == 1
    lines = _errors(result.stderr)
    assert len(lines) == 1 and lines[0].endswith(deploy)


def test_index_vespa_unreachable_says_how_to_deploy(fake_index: IndexCalls) -> None:
    fake_index.raises = IndexUnavailableError(
        "the Vespa server is unreachable (URLError: <urlopen error [Errno 61] refused>)"
    )
    result = runner.invoke(app, ["index", "--run-id", RUN, "--backend", "vespa"])
    assert result.exit_code == 1
    line = _errors(result.stderr)[0]
    assert "unreachable" in line and "scripts/vespa_deploy.py deploy --layout" in line


def test_index_vespa_ownership_refusal_is_one_line_with_the_way_out(
    fake_index: IndexCalls,
) -> None:
    fake_index.raises = IndexNotOwnedError(
        "index directory 'x' does not own its data on the Vespa server; "
        "rebuild this directory from the data lake (index --rebuild)"
    )
    result = runner.invoke(app, ["index", "--run-id", RUN, "--backend", "vespa"])
    assert result.exit_code == 1
    assert "Traceback" not in result.output + result.stderr
    lines = _errors(result.stderr)
    assert len(lines) == 1 and "does not own" in lines[0] and lines[0].endswith("--rebuild)")
    assert "unexpected" not in lines[0].lower() and "--verbose" not in result.stderr


def test_index_vespa_without_the_extra_says_only_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def index_run(run_id: str, **_: object) -> IndexReport:
        PyvespaTransport("http://127.0.0.1:8080")  # where the real backend imports pyvespa
        raise AssertionError("unreachable")

    monkeypatch.setitem(sys.modules, "vespa.application", None)
    monkeypatch.setattr("robosearch.pipeline.indexer.index_run", index_run)
    result = runner.invoke(app, ["index", "--run-id", RUN, "--backend", "vespa"])
    assert result.exit_code == 1
    line = _errors(result.stderr)[0]
    assert line.endswith("uv sync --extra ml-local --extra vespa") and "vespa_deploy" not in line


def test_building_the_cli_for_a_local_index_imports_no_optional_client() -> None:
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from robosearch.cli import app\n"
        "r = CliRunner()\n"
        "assert r.invoke(app, ['index', '--help']).exit_code == 0\n"
        "assert r.invoke(app, ['logs', '--help']).exit_code == 0\n"
        "bad = [m for m in ('vespa', 'clickhouse_connect', 'dagster', 'jax', 's3fs')\n"
        "       if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr


# --------------------------------------------------------------------------- logs sync
class FakeSink:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.schema_error: Exception | None = None

    def ensure_schema(self) -> None:
        self.calls.append("ensure_schema")
        if self.schema_error is not None:
            raise self.schema_error

    def close(self) -> None:
        self.calls.append("close")


class SinkSetup:
    def __init__(self) -> None:
        self.sink = FakeSink()
        self.report = BackfillReport(partitions=3, rows=12)
        self.roots: list[tuple[Path, Path]] = []


@pytest.fixture
def fake_mirror(monkeypatch: pytest.MonkeyPatch) -> SinkSetup:
    setup = SinkSetup()

    def from_settings(settings: Settings, *, table_prefix: str = "rs_") -> FakeSink:
        return setup.sink

    def backfill(sink: FakeSink, *, search_root: Path, feedback_root: Path) -> BackfillReport:
        sink.calls.append("backfill")
        setup.roots.append((Path(search_root), Path(feedback_root)))
        return setup.report

    monkeypatch.setattr(
        "robosearch.ltr.clickhouse_sink.ClickHouseLogSink.from_settings", from_settings
    )
    monkeypatch.setattr("robosearch.ltr.log_sink.backfill", backfill)
    return setup


def test_logs_sync_prepares_the_tables_backfills_both_logs_and_closes(
    fake_mirror: SinkSetup,
) -> None:
    result = runner.invoke(app, ["logs", "sync"])
    assert result.exit_code == 0, result.output
    assert fake_mirror.sink.calls == ["ensure_schema", "backfill", "close"]
    settings = get_settings()
    from robosearch.ltr.feature_logger import load_logger_config

    assert fake_mirror.roots == [
        (settings.data_dir / load_logger_config().log_root, settings.feedback_logs_dir)
    ]
    assert "partitions: 3; rows: 12; failed: 0; skipped: 0" in result.stdout
    assert str(settings.data_dir) not in result.output


def test_logs_sync_prints_failed_and_skipped_and_fails_when_any_failed(
    fake_mirror: SinkSetup,
) -> None:
    failed = "queries/dt=2026-11-30/part-1-" + "a" * 32 + ".parquet"
    skipped = "features/dt=2026-11-29/part-2-" + "b" * 32 + ".parquet"
    fake_mirror.report = BackfillReport(1, 2, failed=(failed,), skipped=(skipped,))
    result = runner.invoke(app, ["logs", "sync"])
    assert result.exit_code == 1
    assert f"failed: {failed}" in result.stdout and f"skipped: {skipped}" in result.stdout
    assert "1 partition(s)" in _errors(result.stderr)[0]
    assert fake_mirror.sink.calls[-1] == "close"


def test_logs_sync_with_only_skipped_partitions_succeeds(fake_mirror: SinkSetup) -> None:
    fake_mirror.report = BackfillReport(0, 0, skipped=("features/x",))
    result = runner.invoke(app, ["logs", "sync"])
    assert result.exit_code == 0, result.output
    assert "skipped: features/x" in result.stdout


def test_logs_sync_json(fake_mirror: SinkSetup) -> None:
    fake_mirror.report = BackfillReport(1, 2, failed=("queries/x",))
    result = runner.invoke(app, ["logs", "sync", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout) == {
        "partitions": 1,
        "rows": 2,
        "failed": ["queries/x"],
        "skipped": [],
    }


def test_logs_sync_closes_the_sink_when_the_server_fails(fake_mirror: SinkSetup) -> None:
    fake_mirror.sink.schema_error = LogSinkError("ensure_schema failed: OperationalError")
    result = runner.invoke(app, ["logs", "sync"])
    assert result.exit_code == 1
    assert fake_mirror.sink.calls == ["ensure_schema", "close"]
    assert len(_errors(result.stderr)) == 1


def test_logs_sync_without_a_user_is_one_clear_line() -> None:
    result = runner.invoke(app, ["logs", "sync"])  # real sink class: it does not connect
    assert result.exit_code == 1
    lines = _errors(result.stderr)
    assert len(lines) == 1 and "ROBOSEARCH_CLICKHOUSE_USER" in lines[0]


# --------------------------------------------------------------------------- serve
@pytest.fixture
def no_server(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    started: list[str] = []

    def run(*_: object, **__: object) -> None:
        started.append("uvicorn")

    monkeypatch.setattr("uvicorn.run", run)
    return started


@pytest.mark.parametrize("extra", [[], ["--check"]])
def test_serve_refuses_a_remote_lake(
    monkeypatch: pytest.MonkeyPatch, no_server: list[str], extra: list[str]
) -> None:
    monkeypatch.setenv("ROBOSEARCH_LAKE_URI", "s3://secret-bucket/prefix")
    monkeypatch.setenv("ROBOSEARCH_S3_ENDPOINT_URL", "http://127.0.0.1:8333")
    clear_settings_cache()
    built: list[str] = []

    def create_app(*_: object, **__: object) -> None:
        built.append("app")

    monkeypatch.setattr("robosearch.api.app.create_app", create_app)
    result = runner.invoke(app, ["serve", *extra])
    assert result.exit_code == 2
    assert "ADR-0015" in result.stderr and "ROBOSEARCH_LAKE_URI" in result.stderr
    assert "secret-bucket" not in result.output and "8333" not in result.output
    assert built == [] and no_server == []


def test_serve_accepts_a_local_lake_uri(
    monkeypatch: pytest.MonkeyPatch, no_server: list[str], tmp_path: Path
) -> None:
    monkeypatch.setenv("ROBOSEARCH_LAKE_URI", uri_from_local_path(tmp_path / "other-lake"))
    clear_settings_cache()
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 0, result.output
    assert no_server == ["uvicorn"]


@pytest.mark.parametrize("configured", [False, True])
def test_serve_check_reports_a_configured_mirror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configured: bool
) -> None:
    from tests.unit.api.phase3_support import make_settings

    made = make_settings(tmp_path / "served")
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(made.data_dir))
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(made.providers_config_path))
    if configured:
        monkeypatch.setenv("ROBOSEARCH_LOG_SINK", "clickhouse")  # no user: it stays off
    clear_settings_cache()
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output
    lines = [ln for ln in result.stdout.splitlines() if ln.startswith("log mirror:")]
    if not configured:
        assert lines == []
    else:
        assert len(lines) == 1 and lines[0].startswith("log mirror: off (")
        assert "ROBOSEARCH_CLICKHOUSE_USER" in lines[0]


# --------------------------------------------------------------------------- corpus documents
def test_corpus_documents_needs_the_index(tmp_path: Path) -> None:
    result = runner.invoke(app, ["corpus", "documents", RUN])
    assert result.exit_code == 1
    assert "no index named" in _errors(result.stderr)[0]


def _mock_manifest() -> IndexManifest:
    from tests.integration.contract_support import replace_vector_field

    manifest = base_manifest()
    for vf in manifest.vector_fields:
        manifest = replace_vector_field(manifest, vf.field, model="mock", revision="mock")
    return manifest


def _fake_lake_records(monkeypatch: pytest.MonkeyPatch, docs: list[SegmentDocument]) -> None:
    """The catalog episodes and annotation records of ``docs`` (nothing else of a lake)."""

    def query_episodes(self: object, **_: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(episode_id=d.episode_id) for d in docs]

    def read(self: object, episode_id: str) -> SimpleNamespace:
        mine = [d for d in docs if d.episode_id == episode_id]
        return SimpleNamespace(segments=[SimpleNamespace(segment_id=d.segment_id) for d in mine])

    monkeypatch.setattr("robosearch.storage.catalog.Catalog.query_episodes", query_episodes)
    monkeypatch.setattr("robosearch.storage.annotation_store.AnnotationStore.read", read)


def test_corpus_documents_dumps_every_annotated_segment_with_the_lake_root_removed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from robosearch.storage.lake_paths import LakePaths

    settings = get_settings()
    root = LakePaths.from_settings(settings).root
    docs = [make_doc(i, episode=i) for i in range(3)]
    docs = [
        d.model_copy(
            update={
                "uris": d.uris.model_copy(
                    update={"zarr_uri": f"{root}/episodes/{d.episode_id}/telemetry.zarr"}
                )
            }
        )
        for d in docs
    ]
    docs = [
        d.model_copy(
            update={
                "uris": type(d.uris)(zarr_uri=d.uris.zarr_uri),
                "auto_caption_en": "a force of 3 N/m near /tmp-like text",
            }
        )
        for d in docs
    ]
    path = settings.index_dir / RUN
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), _mock_manifest(), create=True)
    assert backend.feed(docs).n_failed == 0
    backend.close()

    _fake_lake_records(monkeypatch, docs)
    result = runner.invoke(app, ["corpus", "documents", RUN])
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body["layout"] == 1 and body["count"] == 3
    assert body["manifest"]["vector_fields"][0]["provider"]
    assert "created_at" not in body["manifest"]
    assert sorted(body["documents"]) == sorted(d.segment_id for d in docs)
    entry = body["documents"][docs[0].segment_id]
    assert entry["fields"]["uris"]["zarr_uri"].startswith("<lake>/episodes/")
    assert "vectors" not in entry["fields"]
    # document text is data, not an error line: it is not rewritten
    assert entry["fields"]["auto_caption_en"] == "a force of 3 N/m near /tmp-like text"
    fetched = LocalIndexBackendFactory()(uri_from_local_path(path), _mock_manifest())
    try:
        stored = fetched.fetch([docs[0].segment_id])[0]
    finally:
        fetched.close()
    assert entry["vectors"] == stored.vectors.model_dump(mode="json")
    assert str(settings.data_dir) not in result.stdout


def test_corpus_documents_refuses_a_pointer_outside_the_lake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    doc = make_doc(0)  # its URIs point nowhere near this lake
    path = settings.index_dir / RUN
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), _mock_manifest(), create=True)
    assert backend.feed([doc]).n_failed == 0
    backend.close()
    _fake_lake_records(monkeypatch, [doc])
    result = runner.invoke(app, ["corpus", "documents", RUN])
    assert result.exit_code == 1
    assert "outside the data lake" in _errors(result.stderr)[0]
    assert result.stdout == ""
