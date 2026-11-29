"""Extra files of an export, lineage sealing and the verified publication of a candidate
(ADR-0013 D-6, D-8.5)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robosearch.ltr._export.lineage import LINEAGE_FILE, Lineage, LineageError, read_lineage
from robosearch.ltr._export.publish import find_versions_by_sha, publish_model_dir
from robosearch.ltr.exporter import (
    ModelExistsError,
    ModelExportError,
    ModelIntegrityError,
    export_model_dir,
    list_models,
    load_model_dir,
)

from .test_promotion_support import ANOMALY, SCENE, GateWorld, trained

pytestmark = pytest.mark.unit


def test_extra_files_are_published_with_the_model(tmp_path: Path) -> None:
    model = trained(ANOMALY, "weak", False)
    manifest = export_model_dir(
        model, root=tmp_path, extra_files=lambda m: {"note.json": m.model_sha256.encode()}
    )
    directory = tmp_path / ANOMALY.value / manifest.version
    assert (directory / "note.json").read_text() == manifest.model_sha256
    assert load_model_dir(directory).model_text() == model.model_text()
    assert [r.version for r in list_models(tmp_path)] == [manifest.version]


@pytest.mark.parametrize("name", ["model.txt", "manifest.json", ".hidden", "a/b.json"])
def test_an_extra_file_cannot_replace_or_hide_anything(tmp_path: Path, name: str) -> None:
    model = trained(ANOMALY, "weak", False)
    with pytest.raises(ModelExportError, match="extra file"):
        export_model_dir(model, root=tmp_path, extra_files=lambda m: {name: b"x"})
    assert not any(tmp_path.rglob("*.txt"))


def test_a_failing_extra_file_leaves_nothing_behind(tmp_path: Path) -> None:
    model = trained(ANOMALY, "weak", False)

    def boom(manifest: object) -> dict[str, bytes]:
        raise LineageError("no")

    with pytest.raises(LineageError):
        export_model_dir(model, root=tmp_path, extra_files=boom)
    assert list_models(tmp_path) == [] and not any(tmp_path.rglob("model.txt"))


def test_lineage_is_sealed_and_holds_no_path(tmp_path: Path) -> None:
    world = GateWorld(tmp_path)
    version = world.candidate("weak")
    directory = world.paths.candidates / ANOMALY.value / version
    lineage = read_lineage(directory)
    assert lineage is not None and lineage.lineage_sha256 == lineage.compute_sha256()
    path = directory / LINEAGE_FILE
    body = json.loads(path.read_text())
    body["training_corpora"] = ["other"]
    path.write_text(json.dumps(body))
    with pytest.raises(LineageError, match="altered"):
        read_lineage(directory)
    path.write_text("{")
    with pytest.raises(LineageError, match="malformed"):
        read_lineage(directory)
    path.unlink()
    assert read_lineage(directory) is None
    fields = {
        k: v for k, v in body.items() if k not in ("schema", "lineage_sha256", "training_corpora")
    }
    with pytest.raises(LineageError, match="path-like"):
        Lineage.sealed({**fields, "training_corpora": ["/Users/someone/corpus"]})
    with pytest.raises(ValueError, match="sorted"):
        Lineage.sealed({**fields, "training_corpora": ["b", "a"]})


def test_publish_is_a_verified_idempotent_copy(tmp_path: Path) -> None:
    world = GateWorld(tmp_path)
    version = world.candidate("weak")
    source = world.paths.candidates / ANOMALY.value / version
    manifest = publish_model_dir(source, world.paths.models)
    target = world.paths.models / ANOMALY.value / version
    assert {p.name: p.read_bytes() for p in target.iterdir()} == {
        p.name: p.read_bytes() for p in source.iterdir()
    }
    assert publish_model_dir(source, world.paths.models) == manifest  # a resumed run
    found = find_versions_by_sha(world.paths.models, ANOMALY, manifest.model_sha256)
    assert [r.version for r in found] == [version]
    assert find_versions_by_sha(world.paths.models, SCENE, manifest.model_sha256) == []
    assert [p.name for p in target.parent.iterdir()] == [version]  # no temp directory left


def test_publish_never_replaces_another_target_or_copies_a_broken_source(
    tmp_path: Path,
) -> None:
    world = GateWorld(tmp_path)
    version = world.candidate("weak")
    source = world.paths.candidates / ANOMALY.value / version
    manifest = publish_model_dir(source, world.paths.models)
    target = world.paths.models / ANOMALY.value / version
    (target / LINEAGE_FILE).write_text("{}")
    with pytest.raises(ModelExistsError):
        publish_model_dir(source, world.paths.models)
    assert (target / LINEAGE_FILE).read_text() == "{}"
    # a target that does not verify is skipped by the search
    (target / "model.txt").write_text("x")
    assert find_versions_by_sha(world.paths.models, ANOMALY, manifest.model_sha256) == []
    (source / "model.txt").write_text("x")
    with pytest.raises(ModelIntegrityError):
        publish_model_dir(source, tmp_path / "elsewhere")
    assert not (tmp_path / "elsewhere").exists()
