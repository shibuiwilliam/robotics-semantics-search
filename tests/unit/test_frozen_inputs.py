"""``scripts/frozen_inputs.py``: the frozen-input check of ADR-0019 D-1, on temp trees only."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pa: Any = importlib.import_module("pyarrow")  # no type stubs shipped
pq: Any = importlib.import_module("pyarrow.parquet")
pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "frozen_inputs.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("frozen_inputs_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


fi = _load()
EP_A, EP_B, EP_C = (
    "01KB3W4W000406V1FFAGQA4M1N",
    "01KB3W4W002MEFCE8A4CY0JYVG",
    "01KB3W4W0091RK03Z2RZARKSCQ",
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _catalog(root: Path, rows: list[tuple[str, str, float]]) -> None:
    table = pa.table(
        {
            "episode_id": [r[0] for r in rows],
            "run_id": [r[1] for r in rows],
            "object_mass_kg": [r[2] for r in rows],
        }
    )
    path = root / "data/lake/catalog/episodes.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    _write(r / "configs/ltr/ship.yaml", "shipped: [a]\n")
    _write(r / "src/mod.py", "X = 1\n")
    _write(r / "data/index/bench-medium/index_manifest.json", "{}")
    _write(r / "data/index/bench-medium/seg/part-0.bin", "0123456789")
    _write(r / "data/labels/tier2/queries/v1/queries.yaml", "q: 1\n")
    for ep in (EP_A, EP_B):
        _write(r / f"data/lake/episodes/{ep}/telemetry.zarr/0.0", f"chunk-{ep}")
        _write(r / f"data/lake/episodes/{ep}/ground_truth.json", "{}")
    _catalog(r, [(EP_A, "bench-medium", 0.5), (EP_B, "bench-medium", 0.7)])
    return r


def _spec() -> object:
    return fi.FrozenSpec(
        paths=(
            "configs/ltr/ship.yaml",
            "src/mod.py",
            "data/index/bench-medium",
            "data/labels/tier2/queries/v1",
        ),
        corpus="bench-medium",
    )


def _snap(root: Path, name: str = "frozen.json") -> Path:
    manifest = root.parent / name
    assert fi.run_snapshot(root, _spec(), manifest, workers=2) == 0
    return manifest


def _check(root: Path, manifest: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    capsys.readouterr()
    code = fi.run_check(root, _spec(), manifest, workers=2)
    cap = capsys.readouterr()
    return code, cap.out + cap.err


def test_a_clean_tree_checks_clean(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _snap(tree)
    code, _ = _check(tree, manifest, capsys)
    assert code == 0
    doc = json.loads(manifest.read_text())
    assert doc["schema"] == "robosearch-frozen-inputs-v1"
    assert "data/index/bench-medium/seg/part-0.bin" in doc["files"]
    assert f"data/lake/episodes/{EP_A}/telemetry.zarr/0.0" in doc["files"]  # the corpus' files
    assert doc["catalog"]["n_rows"] == 2 and len(doc["catalog"]["rows_sha256"]) == 64
    assert not any(str(tree) in k for k in doc["files"])  # relative paths only
    assert str(tree) not in manifest.read_text()


def test_a_changed_file_is_reported_by_path(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _snap(tree)
    _write(tree / "data/index/bench-medium/seg/part-0.bin", "0123456780")  # same size, other bytes
    code, out = _check(tree, manifest, capsys)
    assert code == 1
    assert "data/index/bench-medium/seg/part-0.bin" in out and "changed" in out


def test_an_added_file_inside_a_frozen_path_is_reported(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _snap(tree)
    _write(tree / "data/index/bench-medium/write.lock", "")  # what opening an index would leave
    code, out = _check(tree, manifest, capsys)
    assert code == 1 and "data/index/bench-medium/write.lock" in out and "added" in out


def test_a_removed_file_is_reported(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = _snap(tree)
    (tree / "data/labels/tier2/queries/v1/queries.yaml").unlink()
    code, out = _check(tree, manifest, capsys)
    assert code == 1 and "data/labels/tier2/queries/v1/queries.yaml" in out and "removed" in out


def test_a_file_outside_the_frozen_paths_is_ignored(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _snap(tree)
    _write(tree / "data/index/bench-medium-i2/anything", "x")
    _write(tree / "configs/ltr/other.yaml", "y: 1\n")
    code, _ = _check(tree, manifest, capsys)
    assert code == 0


def test_a_changed_catalog_row_of_the_frozen_corpus_is_reported(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _snap(tree)
    _catalog(tree, [(EP_A, "bench-medium", 0.5), (EP_B, "bench-medium", 0.71)])
    code, out = _check(tree, manifest, capsys)
    assert code == 1 and "catalog:bench-medium" in out


def test_a_dropped_catalog_row_of_the_frozen_corpus_is_reported(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _snap(tree)
    _catalog(tree, [(EP_A, "bench-medium", 0.5)])
    code, out = _check(tree, manifest, capsys)
    assert code == 1 and "catalog:bench-medium" in out


def test_appending_another_corpus_changes_nothing(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _snap(tree)
    # another run appended (rows interleaved, file rewritten), with its own episode directory
    _write(tree / f"data/lake/episodes/{EP_C}/telemetry.zarr/0.0", "other corpus")
    _catalog(
        tree,
        [(EP_C, "bench-gate2", 0.9), (EP_A, "bench-medium", 0.5), (EP_B, "bench-medium", 0.7)],
    )
    code, out = _check(tree, manifest, capsys)
    assert code == 0, out


def test_a_catalog_schema_change_is_reported(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _snap(tree)
    table = pa.table(
        {
            "episode_id": [EP_A, EP_B],
            "run_id": ["bench-medium", "bench-medium"],
            "object_mass_kg": [0.5, 0.7],
            "new_column": [1, 2],
        }
    )
    pq.write_table(table, tree / "data/lake/catalog/episodes.parquet")
    code, out = _check(tree, manifest, capsys)
    assert code == 1 and "catalog:bench-medium" in out


def test_snapshot_and_check_never_write_inside_the_frozen_paths(tree: Path) -> None:
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tree.rglob("*") if p.is_file()}
    manifest = _snap(tree)
    assert fi.run_check(tree, _spec(), manifest, workers=2) == 0
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in tree.rglob("*") if p.is_file()}
    assert after == before  # no file added, none touched


def test_the_manifest_is_deterministic(tree: Path) -> None:
    a = _snap(tree, "a.json")
    b = _snap(tree, "b.json")
    ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
    assert ja == jb


def test_a_manifest_inside_a_frozen_path_is_refused(tree: Path) -> None:
    bad = tree / "data/index/bench-medium/frozen.json"
    assert fi.run_snapshot(tree, _spec(), bad, workers=2) == 2
    assert not bad.exists()


def test_an_existing_manifest_is_not_overwritten_without_force(tree: Path) -> None:
    manifest = _snap(tree)
    manifest.write_text("sentinel", encoding="utf-8")
    assert fi.run_snapshot(tree, _spec(), manifest, workers=2) == 2
    assert manifest.read_text() == "sentinel"
    assert fi.run_snapshot(tree, _spec(), manifest, workers=2, force=True) == 0


def test_a_missing_frozen_path_fails_the_snapshot(tree: Path) -> None:
    (tree / "src/mod.py").unlink()
    assert fi.run_snapshot(tree, _spec(), tree.parent / "m.json", workers=2) == 2


def test_check_without_a_manifest_is_an_error(tree: Path) -> None:
    assert fi.run_check(tree, _spec(), tree.parent / "absent.json", workers=2) == 2


def test_a_symlink_is_hashed_by_target_not_followed(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tree / "outside.txt"
    target.write_text("a")
    os.symlink(target, tree / "data/index/bench-medium/link")
    manifest = _snap(tree)
    entry = json.loads(manifest.read_text())["files"]["data/index/bench-medium/link"]
    assert entry["symlink"] is True
    target.write_text("b")  # the target changes, the link does not
    code, _ = _check(tree, manifest, capsys)
    assert code == 0
    (tree / "data/index/bench-medium/link").unlink()
    os.symlink(tree / "configs", tree / "data/index/bench-medium/link")
    code, out = _check(tree, manifest, capsys)
    assert code == 1 and "link" in out


# ------------------------------------------------------------------- the real specification
def test_the_default_spec_lists_exactly_the_frozen_items_of_the_adr() -> None:
    spec = fi.default_spec()
    expected = {
        "data/index/bench-medium",
        "data/labels/tier1/bench-medium/g2-s42-c251d80c1-fdb0bf2b0-q1000",
        "data/labels/tier2/queries/v1",
        "data/labels/tier2/qrels/v5",
        "data/reports/p3-eval/p3-eval-cf330fdf543c",
        "configs/ltr/ship.yaml",
        "configs/ltr/eval.yaml",
        "configs/ltr/labels.yaml",
        "data/reports/p3-24/g3_models",
        "data/reports/p3-24/g3_snapshot",
        "src/robosearch/ltr/ship.py",
        "src/robosearch/ltr/_labels/tier1_config.py",
        "src/robosearch/schemas/ltr.py",
        "tests/ranking_eval/test_ranking_gate.py",
    } | {
        f"src/robosearch/ltr/_eval/{m}.py"
        for m in (
            "gate", "latency_gate", "rederive", "report", "verdict", "served", "config",
            "verdict_file", "split",
        )
    }  # fmt: skip
    assert set(spec.paths) == expected
    assert spec.corpus == "bench-medium"
    assert spec.catalog == "data/lake/catalog/episodes.parquet"


def test_every_byte_frozen_source_of_the_spec_exists_in_the_repository() -> None:
    for rel in fi.default_spec().paths:
        if rel.startswith(("src/", "configs/", "tests/")):
            assert (ROOT / rel).is_file(), rel
