"""Who owns an index's data on the server, recovery of damaged locations, stale deployments and
never-silently-empty answers (ADR-0014; P5-A review findings 1, 3, 4, 13)."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import pytest

from robosearch.index._local.errors import IndexCorruptedError
from robosearch.index._vespa.layout import META_NAMESPACE, META_SCHEMA
from robosearch.index.base import VESPA_POINTER_FILE
from robosearch.index.vespa_backend import IndexNotOwnedError, VespaIndexBackendFactory
from robosearch.schemas import IndexUnavailableError, uri_from_local_path
from tests.integration.contract_support import (
    base_manifest,
    make_doc,
    make_plan,
    make_request,
)
from tests.unit.index.vespa_fake import FakeServer, open_fake

pytestmark = pytest.mark.unit


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def factory(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> VespaIndexBackendFactory:
    return server.factory(monkeypatch)


def pointer_of(path: Path) -> dict[str, Any]:
    return json.loads((path / VESPA_POINTER_FILE).read_text(encoding="utf-8"))


def built(factory: VespaIndexBackendFactory, path: Path, n: int = 4) -> str:
    with open_fake(factory, path) as backend:
        assert backend.feed([make_doc(i) for i in range(n)]).n_failed == 0
    return str(pointer_of(path)["index_id"])


# ------------------------------------------------------------------------------ ownership
def test_the_owner_token_binds_the_directory_without_naming_it(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    ids = [built(factory, p) for p in (a, b)]
    owners = [server.meta()[i]["owner"] for i in ids]
    assert len(set(owners)) == 2
    for owner in owners:
        assert isinstance(owner, str) and len(owner) == 64 and int(owner, 16) >= 0
    for text in [json.dumps(list(server.meta().values())), (a / VESPA_POINTER_FILE).read_text()]:
        assert str(tmp_path) not in text and tmp_path.name not in text
    # the same directory keeps its token across opens
    open_fake(factory, a, create=False).close()


@pytest.mark.parametrize("create", [True, False])
def test_a_copy_of_the_directory_is_refused_while_the_original_stays_usable(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path, create: bool
) -> None:
    original, copy = tmp_path / "orig", tmp_path / "copy"
    index_id = built(factory, original)
    shutil.copytree(original, copy)
    with open_fake(factory, original, create=False) as backend:
        with pytest.raises(IndexNotOwnedError) as info:
            open_fake(factory, copy, create=create)
        assert backend.count() == 4
    message = str(info.value)
    assert "copy" in message and "move it back" in message and "--rebuild" in message
    assert str(tmp_path) not in message
    assert server.segments() == {index_id: 4} and list(server.meta()) == [index_id]
    assert isinstance(info.value, ValueError)


def test_resetting_a_copy_removes_only_its_local_files(
    factory: VespaIndexBackendFactory,
    server: FakeServer,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original, copy = tmp_path / "orig", tmp_path / "copy"
    index_id = built(factory, original)
    shutil.copytree(original, copy)
    server.deletes.clear()
    with caplog.at_level(logging.WARNING):
        factory.reset(uri_from_local_path(copy))
    assert server.deletes == [] and server.segments() == {index_id: 4}
    assert index_id in server.meta()
    assert sorted(p.name for p in copy.iterdir()) == ["writer.lock"]
    assert "another directory" in caplog.text and index_id in caplog.text
    # the rebuild of the copy is a new index of its own; the original is untouched
    with open_fake(factory, copy) as backend:
        assert backend.count() == 0
        backend.feed([make_doc(9)])
    assert pointer_of(copy)["index_id"] != index_id
    with open_fake(factory, original, create=False) as backend:
        assert backend.count() == 4


def test_creating_over_a_copied_unfinished_directory_never_purges_the_owner(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    original, copy = tmp_path / "orig", tmp_path / "copy"
    index_id = built(factory, original)
    shutil.copytree(original, copy)
    (copy / "index_manifest.json").unlink()  # looks like an interrupted creation
    server.deletes.clear()
    open_fake(factory, copy).close()
    assert server.deletes == [] and server.segments()[index_id] == 4
    assert pointer_of(copy)["index_id"] != index_id


def test_a_moved_directory_is_refused_until_it_is_moved_back(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    home, away = tmp_path / "home", tmp_path / "away"
    built(factory, home)
    home.rename(away)
    with pytest.raises(IndexNotOwnedError):
        open_fake(factory, away, create=False)
    away.rename(home)
    with open_fake(factory, home, create=False) as backend:
        assert backend.count() == 4


def test_a_directory_replaced_at_the_same_path_is_not_the_owner(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path, backup = tmp_path / "idx", tmp_path / "backup"
    built(factory, path)
    shutil.copytree(path, backup)
    path.rename(tmp_path / "original-moved-aside")
    backup.rename(path)  # same path, another directory
    with pytest.raises(IndexNotOwnedError):
        open_fake(factory, path, create=False)


def test_a_symlink_to_the_directory_is_the_same_index(
    factory: VespaIndexBackendFactory, tmp_path: Path
) -> None:
    path, link = tmp_path / "idx", tmp_path / "link"
    built(factory, path)
    link.symlink_to(path, target_is_directory=True)
    with open_fake(factory, link, create=False) as backend:
        assert backend.count() == 4


def test_a_meta_document_without_an_owner_is_not_owned(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    index_id = built(factory, path)
    key = (META_NAMESPACE, META_SCHEMA, index_id)
    server.docs[key] = {k: v for k, v in server.docs[key].items() if k != "owner"}
    with pytest.raises(IndexNotOwnedError):
        open_fake(factory, path, create=False)
    server.deletes.clear()
    factory.reset(uri_from_local_path(path))
    assert server.deletes == []


def test_reset_without_a_meta_document_deletes_nothing_on_the_server(
    factory: VespaIndexBackendFactory,
    server: FakeServer,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Ownership cannot be proven: the documents may belong to another directory."""
    path = tmp_path / "idx"
    index_id = built(factory, path)
    del server.docs[(META_NAMESPACE, META_SCHEMA, index_id)]
    server.deletes.clear()
    with caplog.at_level(logging.WARNING):
        factory.reset(uri_from_local_path(path))
    assert server.deletes == [] and server.segments() == {index_id: 4}
    assert sorted(p.name for p in path.iterdir()) == ["writer.lock"]
    assert "orphaned" in caplog.text


# ------------------------------------------------------------------------------ recovery
UNREADABLE: dict[str, str] = {
    "truncated": '{"layout_ver',
    "empty": "",
    "list": "[1]",
    "no_id": json.dumps({"layout_version": 1, "schema": "segment_t16_w8_p8_c8_r8"}),
    "bad_id": json.dumps(
        {"layout_version": 1, "index_id": "x", "schema": "segment_t16_w8_p8_c8_r8"}
    ),
    # the right id and owner, but no segment schema: nothing may be deleted through it
    "meta_schema": json.dumps(
        {"layout_version": 1, "index_id": "<id>", "schema": "robosearch_meta"}
    ),
}


@pytest.mark.parametrize("kind", sorted(UNREADABLE))
def test_reset_recovers_from_an_unreadable_pointer(
    factory: VespaIndexBackendFactory,
    server: FakeServer,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    kind: str,
) -> None:
    path = tmp_path / "idx"
    index_id = built(factory, path)
    content = UNREADABLE[kind].replace("<id>", index_id)
    (path / VESPA_POINTER_FILE).write_text(content, encoding="utf-8")
    (path / "notes.txt").write_text("keep")
    with pytest.raises(IndexCorruptedError, match="--rebuild"):
        open_fake(factory, path, create=False)
    server.deletes.clear()
    with caplog.at_level(logging.WARNING):
        factory.reset(uri_from_local_path(path))
    assert server.deletes == [] and server.segments() == {index_id: 4}
    assert index_id in server.meta()
    assert sorted(p.name for p in path.iterdir()) == ["notes.txt", "writer.lock"]
    assert "orphaned" in caplog.text
    open_fake(factory, path).close()


def test_creating_over_an_unreadable_pointer_works(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    built(factory, path)
    (path / "index_manifest.json").unlink()
    (path / VESPA_POINTER_FILE).write_text("{", encoding="utf-8")
    with open_fake(factory, path) as backend:
        assert backend.count() == 0


@pytest.mark.parametrize("version", [0, 2, "2"])
def test_another_layout_version_is_purged_by_reset(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path, version: object
) -> None:
    path = tmp_path / "idx"
    built(factory, path)
    pointer = {**pointer_of(path), "layout_version": version, "added_later": {"x": 1}}
    (path / VESPA_POINTER_FILE).write_text(json.dumps(pointer), encoding="utf-8")
    with pytest.raises(IndexCorruptedError, match="--rebuild"):
        open_fake(factory, path, create=False)
    factory.reset(uri_from_local_path(path))
    assert server.segments() == {} and server.meta() == {}
    assert sorted(p.name for p in path.iterdir()) == ["writer.lock"]


# ------------------------------------------------------------------------------ stale deployment
@pytest.mark.parametrize("create", [True, False])
def test_a_stale_deployment_is_refused_with_the_deploy_command(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path, create: bool
) -> None:
    path = tmp_path / "idx"
    built(factory, path)
    server.stale = ("schemas/segment_t16_w8_p8_c8_r8.sd",)
    for target in (path, tmp_path / "new"):
        if target != path and not create:
            continue
        with pytest.raises(IndexUnavailableError, match=r"deploy --layout 16,8,8,8,8") as info:
            open_fake(factory, target, create=create)
        assert "segment_t16_w8_p8_c8_r8.sd" in str(info.value)
    assert not (tmp_path / "new" / "index_manifest.json").exists()
    assert len(server.meta()) == 1
    factory.reset(uri_from_local_path(path))  # a stale deployment never blocks a reset
    assert server.meta() == {}


# ------------------------------------------------------------------------------ never empty
def test_an_empty_answer_after_the_server_was_wiped_is_an_error(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    with open_fake(factory, tmp_path / "idx") as backend:
        docs = [make_doc(i) for i in range(3)]
        backend.feed(docs)
        server.docs.clear()  # wiped while open
        calls = [
            backend.count,
            backend.manifest,
            lambda: backend.recall(make_request("param_only")),
            lambda: backend.recall(make_request("bm25f", plan=make_plan(lexical_query="alpha"))),
            lambda: backend.recall(make_request("event_phrase")),
            lambda: backend.recall(make_request("ann_text:text_to_text_emb")),
            lambda: backend.fetch([docs[0].segment_id]),
        ]
        for call in calls:
            with pytest.raises(IndexUnavailableError, match="no longer holds"):
                call()


def test_an_empty_answer_of_a_healthy_index_is_just_empty(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    with open_fake(factory, tmp_path / "idx") as backend:
        assert backend.count() == 0 and backend.fetch(["unknown"]) == []
        assert backend.recall(make_request("param_only")) == []
        backend.feed([make_doc(1)])
        server.gets.clear()
        assert backend.count() == 1 and backend.recall(make_request("param_only"))
        assert server.gets == [], "a non-empty answer reads no meta document"
        assert backend.fetch([]) == [] and server.gets == []


def test_an_index_taken_over_while_open_is_an_error(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    with open_fake(factory, tmp_path / "idx") as backend:
        (key,) = [k for k in server.docs if k[1] == META_SCHEMA]
        server.docs[key] = {**server.docs[key], "owner": "0" * 64}
        with pytest.raises(IndexUnavailableError):
            backend.count()


def test_base_manifest_round_trips_through_the_meta_document(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    index_id = built(factory, tmp_path / "idx")
    meta = server.meta()[index_id]
    assert set(meta) == {"index_id", "schema_name", "manifest", "owner"}
    assert json.loads(meta["manifest"])["corpus_name"] == base_manifest().corpus_name
