"""``POST /v1/export`` and the archive download: guards, errors, no paths, no feedback."""

from __future__ import annotations

import errno
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, ExportServingConfig
from robosearch.index.base import IndexBackend
from robosearch.ltr import labeler
from robosearch.schemas import FailureMode, SegmentDocument
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.settings import Settings
from robosearch.storage import export as export_module
from tests.integration.contract_support import episode_id_of, make_doc
from tests.unit.api.feedback_support import MemorySink
from tests.unit.storage.export_support import (
    SECRET_DIR,
    STABILITY_FLOOR,
    export_config,
    extract,
    plant_episode,
    segment_id,
)
from tests.unit.storage.test_zarr_store import make_arrays

pytestmark = pytest.mark.unit

LOCAL = "http://127.0.0.1:8000"
URL = "/v1/export"


@pytest.fixture
def lake(tmp_path: Path) -> Path:
    root = tmp_path / "lake"
    plant_episode(root, 0, steps=1500)
    return root


def config_file(tmp_path: Path, **limits: int) -> Path:
    path = tmp_path / "export.yaml"
    path.write_text(
        yaml.safe_dump(export_config(**limits).model_dump(mode="json")),  # pyright: ignore[reportUnknownMemberType]
        encoding="utf-8",
    )
    return path


def build(
    tmp_path: Path, lake: Path, export: ExportServingConfig | None = None, **kwargs: Any
) -> FastAPI:
    """An app with NO index (search degraded) over the planted lake."""
    chosen = export or ExportServingConfig(config_path=config_file(tmp_path))
    return create_app(
        Settings(data_dir=tmp_path / "data"),
        media_roots=[lake],
        config=ApiConfig(export=chosen),
        **kwargs,
    )


@contextmanager
def client_of(app: FastAPI, base_url: str = LOCAL) -> Generator[TestClient]:
    with TestClient(app, base_url=base_url, raise_server_exceptions=False) as client:
        yield client


def body(fmt: str = "parquet", **extra: Any) -> dict[str, Any]:
    if not extra:
        extra = {"episode_ids": [episode_id_of(0)]}
    return {"format": fmt, **extra}


def assert_problem(response: Any, status: int, code: str, tmp_path: Path) -> None:
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/problem+json")
    assert response.json()["code"] == code, response.text
    assert str(tmp_path) not in response.text and SECRET_DIR not in response.text


@pytest.mark.parametrize("fmt", ["parquet", "hdf5", "lerobot_v3"])
def test_export_and_download(tmp_path: Path, lake: Path, fmt: str) -> None:
    sink = MemorySink()
    app = build(tmp_path, lake, feedback_sink=sink)
    with client_of(app) as client:
        response = client.post(URL, json=body(fmt))
        assert response.status_code == 200, response.text
        made = response.json()
        assert made["format"] == fmt and made["n_items"] == 1 and made["n_steps"] == 1500
        assert made["download_url"] == f"/v1/export/{made['export_id']}/download"
        assert str(tmp_path) not in response.text and SECRET_DIR not in response.text
        assert all(not f["path"].startswith("/") for f in made["files"])

        head = client.head(made["download_url"])
        assert head.status_code == 200 and head.content == b""
        assert head.headers["content-length"] == str(made["archive_bytes"])
        download = client.get(made["download_url"])
        assert download.status_code == 200
        assert download.headers["content-type"] == "application/zip"
        assert download.headers["x-content-type-options"] == "nosniff"
        assert download.headers["content-disposition"] == (
            f'attachment; filename="robosearch-export-{made["export_id"]}.zip"'
        )
        assert len(download.content) == made["archive_bytes"]
    stored = tmp_path / "data" / "exports" / f"{made['export_id']}.zip"
    assert stored.read_bytes() == download.content
    out = extract(download.content, tmp_path / "out")
    assert {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} == {
        f["path"] for f in made["files"]
    }
    # ADR-0013 D-4: an export writes no feedback and no impression
    assert sink.batches == [] and sink.impression_calls == []
    assert not (tmp_path / "data" / "logs").exists()


def test_a_segment_export_works_without_an_index(tmp_path: Path, lake: Path) -> None:
    with client_of(build(tmp_path, lake)) as client:
        assert client.get("/v1/health").status_code == 503  # degraded: no index
        response = client.post(URL, json=body(segment_ids=[segment_id(0, 1)]))
        assert response.status_code == 200, response.text
        assert response.json()["n_steps"] == 1000


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"format": "parquet"},
        {"format": "csv", "episode_ids": [episode_id_of(0)]},
        {"format": "parquet", "episode_ids": []},
        {"format": "parquet", "episode_ids": ["../../etc/passwd"]},
        {"format": "parquet", "segment_ids": ["a/b"]},
        {"format": "parquet", "episode_ids": [episode_id_of(0)] * 2},
        {
            "format": "parquet",
            "episode_ids": [episode_id_of(0)],
            "segment_ids": [segment_id(0, 1)],
        },
        {"format": "parquet", "episode_ids": [episode_id_of(0)], "directory": "/tmp/x"},
        {"format": "parquet", "segment_ids": [f"s{i}" for i in range(10_001)]},
    ],
)
def test_invalid_bodies_are_422_and_write_nothing(
    tmp_path: Path, lake: Path, payload: dict[str, Any]
) -> None:
    with client_of(build(tmp_path, lake)) as client:
        assert_problem(client.post(URL, json=payload), 422, "invalid_request", tmp_path)
        broken = client.post(URL, content=b"{", headers={"content-type": "application/json"})
        assert broken.status_code == 422
    assert not (tmp_path / "data" / "exports").exists()


@pytest.mark.parametrize(
    ("headers", "status", "code"),
    [
        ({"host": "evil.example"}, 403, "forbidden_host"),
        ({"origin": "http://evil.example"}, 403, "forbidden_origin"),
        ({"origin": "null"}, 403, "forbidden_origin"),
        ({"content-type": "text/plain"}, 415, "unsupported_media_type"),
    ],
)
def test_the_write_guards_apply_before_the_body_is_read(
    tmp_path: Path, lake: Path, headers: dict[str, str], status: int, code: str
) -> None:
    with client_of(build(tmp_path, lake)) as client:
        sent = {"content-type": "application/json", **headers}
        response = client.post(URL, content=b"not even json", headers=sent)
        assert_problem(response, status, code, tmp_path)
        own = client.post(URL, json=body(), headers={"origin": LOCAL})
        assert own.status_code == 200
    assert len(list((tmp_path / "data" / "exports").iterdir())) == 1


def test_a_foreign_base_url_cannot_export(tmp_path: Path, lake: Path) -> None:
    with client_of(build(tmp_path, lake), "http://testserver") as client:
        assert_problem(client.post(URL, json=body()), 403, "forbidden_host", tmp_path)


def test_lake_and_cap_errors_map_to_their_statuses(tmp_path: Path, lake: Path) -> None:
    with client_of(build(tmp_path, lake)) as client:
        missing = client.post(URL, json=body(episode_ids=[episode_id_of(5)]))
        assert_problem(missing, 404, "episode_not_found", tmp_path)
        segment = client.post(URL, json=body(segment_ids=[segment_id(0, 9)]))
        assert_problem(segment, 404, "segment_not_found", tmp_path)
    tight = ExportServingConfig(config_path=config_file(tmp_path, max_steps=10))
    with client_of(build(tmp_path, lake, tight)) as client:
        assert_problem(client.post(URL, json=body()), 413, "export_too_large", tmp_path)
    full = ExportServingConfig(
        config_path=config_file(tmp_path, max_bytes=1000, max_stored_bytes=1000)
    )
    (tmp_path / "data" / "exports").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "exports" / "old.zip").write_bytes(b"x" * 1000)
    with client_of(build(tmp_path, lake, full)) as client:
        assert_problem(client.post(URL, json=body()), 507, "export_storage_full", tmp_path)


def test_unreadable_lake_data_is_a_500_without_a_path(tmp_path: Path, lake: Path) -> None:
    (lake / "episodes" / episode_id_of(0) / "wrist_cam.mp4").write_bytes(b"junk" * 64)
    with client_of(build(tmp_path, lake)) as client:
        response = client.post(URL, json=body())
        assert response.status_code == 500
        assert response.json()["code"].startswith(("export_", "video_", "unexpected_"))
        assert str(tmp_path) not in response.text


def test_a_concurrent_export_is_429(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = threading.Event(), threading.Event()
    real = export_module.write_parquet_dataset

    def slow(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(export_module, "write_parquet_dataset", slow)
    with client_of(build(tmp_path, lake)) as client:
        first: list[int] = []
        thread = threading.Thread(
            target=lambda: first.append(client.post(URL, json=body()).status_code)
        )
        thread.start()
        try:
            assert entered.wait(30)
            assert_problem(client.post(URL, json=body()), 429, "export_busy", tmp_path)
        finally:
            release.set()
            thread.join(60)
        assert first == [200]


@pytest.mark.parametrize(
    "export_id", ["0" * 32, "..%2F..%2Fsecret", "A" * 32, "0" * 31, "export.zip"]
)
def test_download_answers_only_published_exports(
    tmp_path: Path, lake: Path, export_id: str
) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "secret.zip").write_bytes(b"secret")
    with client_of(build(tmp_path, lake)) as client:
        response = client.get(f"/v1/export/{export_id}/download")
        assert response.status_code in (404, 422), response.text
        assert b"secret" not in response.content.replace(b"secret.zip", b"")
        assert str(tmp_path) not in response.text


@pytest.mark.parametrize("kind", ["disabled", "missing_file", "invalid_file"])
def test_export_is_off_without_a_usable_configuration(
    tmp_path: Path, lake: Path, kind: str
) -> None:
    bad = tmp_path / "bad.yaml"
    if kind == "invalid_file":
        bad.write_text("version: 99\n", encoding="utf-8")
    config = (
        ExportServingConfig(enabled=False)
        if kind == "disabled"
        else ExportServingConfig(config_path=bad)
    )
    with client_of(build(tmp_path, lake, config)) as client:
        assert_problem(client.post(URL, json=body()), 503, "export_unavailable", tmp_path)
        download = client.get(f"/v1/export/{'0' * 32}/download")
        assert_problem(download, 503, "export_unavailable", tmp_path)
        assert client.get("/ui/").status_code == 200  # the rest of the app is unaffected
    assert not (tmp_path / "data" / "exports").exists()


def test_export_is_off_for_remote_connections_unless_allowed(tmp_path: Path, lake: Path) -> None:
    """The server address of the connection is not loopback although the Host header is."""
    sent = {"host": "127.0.0.1:8000"}
    with client_of(build(tmp_path, lake), "http://192.168.1.20:8000") as client:
        response = client.post(URL, json=body(), headers=sent)
        assert_problem(response, 503, "export_unavailable", tmp_path)
        download = client.get(f"/v1/export/{'0' * 32}/download")
        assert_problem(download, 503, "export_unavailable", tmp_path)
    allowed = ExportServingConfig(config_path=config_file(tmp_path), allow_non_loopback=True)
    with client_of(build(tmp_path, lake, allowed), "http://192.168.1.20:8000") as client:
        assert client.post(URL, json=body(), headers=sent).status_code == 200
        assert_problem(client.post(URL, json=body()), 403, "forbidden_host", tmp_path)


class Backend:
    """The two calls the export route and the app make on an index."""

    def __init__(self, documents: list[SegmentDocument], *, broken: bool = False) -> None:
        self.documents = {d.segment_id: d for d in documents}
        self.broken = broken
        self.fetched: list[list[str]] = []

    def fetch(self, ids: list[str]) -> list[SegmentDocument]:
        self.fetched.append(list(ids))
        if self.broken:
            raise RuntimeError("index offline")
        return [self.documents[i] for i in ids if i in self.documents]


@pytest.mark.parametrize(
    ("start", "broken", "status"), [(0.5, False, 200), (1.0, False, 409), (1.0, True, 200)]
)
def test_a_segment_that_differs_from_the_index_is_409(
    tmp_path: Path, lake: Path, start: float, broken: bool, status: int
) -> None:
    backend = Backend([make_doc(1, episode=0, start_sec=start)], broken=broken)
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        media_roots=[lake],
        config=ApiConfig(export=ExportServingConfig(config_path=config_file(tmp_path))),
        orchestrator=cast(SearchOrchestrator, object()),  # no search is made
        backend=cast(IndexBackend, backend),
    )
    with client_of(app) as client:
        response = client.post(URL, json=body(segment_ids=[segment_id(0, 1)]))
        assert response.status_code == status, response.text
        if status == 409:
            assert_problem(response, 409, "segment_stale", tmp_path)
    assert backend.fetched == [[segment_id(0, 1)]]


def test_corrupted_rollouts_are_422_for_the_training_format(tmp_path: Path) -> None:
    root = tmp_path / "lake"
    diverged = {
        "failure_mode": FailureMode.divergence,
        "task_success": False,
        "physics_stability_score": 0.0,
    }
    plant_episode(root, 0, steps=600, cameras=(), segments=(), outcome=diverged)
    arrays = make_arrays(600)
    arrays.qvel[101, 0] = np.inf  # between two frames of the 30 fps grid (steps 100 and 117)
    plant_episode(root, 1, arrays=arrays, cameras=(), segments=())
    with client_of(build(tmp_path, root)) as client:
        first = client.post(URL, json=body("lerobot_v3", episode_ids=[episode_id_of(0)]))
        assert_problem(first, 422, "corrupted_rollout", tmp_path)
        second = client.post(URL, json=body("lerobot_v3", episode_ids=[episode_id_of(1)]))
        assert_problem(second, 422, "non_finite_data", tmp_path)
        assert not list((tmp_path / "data" / "exports").glob("*"))
        kept = client.post(URL, json=body("parquet", episode_ids=[episode_id_of(0)]))
        assert kept.status_code == 200, kept.text


def test_the_corruption_floor_is_read_from_the_label_configuration(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = build(tmp_path, lake)
    assert app.state.robosearch.exporter.corrupt_stability_below == STABILITY_FLOOR
    config = labeler.load_tier1_config()
    mining = config.rules.training_data_mining.model_copy(update={"corrupt_stability_below": 0.25})
    changed = config.model_copy(
        update={"rules": config.rules.model_copy(update={"training_data_mining": mining})}
    )
    monkeypatch.setattr(labeler, "load_tier1_config", lambda: changed)
    other = build(tmp_path, lake)
    assert other.state.robosearch.exporter.corrupt_stability_below == 0.25  # never a copy


def test_an_unreadable_label_configuration_switches_off_only_the_training_format(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> Any:
        raise OSError("cannot read /Users/someone/configs/ltr/labels.yaml")

    monkeypatch.setattr(labeler, "load_tier1_config", broken)
    with client_of(build(tmp_path, lake)) as client:
        off = client.post(URL, json=body("lerobot_v3"))
        assert_problem(off, 503, "corruption_rule_unavailable", tmp_path)
        assert "someone" not in off.text
        for fmt in ("parquet", "hdf5"):
            assert client.post(URL, json=body(fmt)).status_code == 200


def test_a_full_disk_is_a_507(tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def full(*args: object, **kwargs: object) -> Any:
        raise OSError(errno.ENOSPC, "No space left on device", str(tmp_path / "x"))

    monkeypatch.setattr(export_module, "write_parquet_dataset", full)
    with client_of(build(tmp_path, lake)) as client:
        assert_problem(client.post(URL, json=body()), 507, "export_storage_full", tmp_path)


def test_the_routes_are_documented(tmp_path: Path, lake: Path) -> None:
    with client_of(build(tmp_path, lake)) as client:
        paths = client.get("/v1/openapi.json").json()["paths"]
    assert set(paths["/v1/export"]) == {"post"}
    assert set(paths["/v1/export/{export_id}/download"]) == {"get"}
