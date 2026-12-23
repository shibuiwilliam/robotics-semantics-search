"""The gold reader: lazy, pinned per task, fail closed; and the scorers never see a file."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from robosearch.casp.bench.gold import GoldError, GoldReader
from robosearch.casp.bench.tasks import load_task_set
from tests.unit.casp.bench._support import budgets, sha, task_line, write_p8

pytestmark = pytest.mark.unit

SRC = Path(__file__).resolve().parents[4] / "src" / "robosearch" / "casp" / "bench"
GOLD_OBJECT = {"items": ["e1", "e2"], "kind": "episode_ids"}


def world(tmp_path: Path) -> tuple[Path, Any]:
    lines = [task_line("casp-dev-01", "T1"), task_line("casp-dev-02", "T1")]
    p8 = write_p8(tmp_path, lines, gold_lines={"casp-dev-01": GOLD_OBJECT})
    return p8, load_task_set("casp-dev", p8, budgets())


def test_the_record_of_a_task_is_read_and_verified(tmp_path: Path) -> None:
    p8, loaded = world(tmp_path)
    reader = GoldReader(p8 / "gold")
    record = reader.record(loaded.tasks[0].record)
    assert record.task_id == "casp-dev-01" and record.task_class == "T1"
    assert dict(record.gold) == GOLD_OBJECT
    assert record.line_sha256 == loaded.tasks[0].record.gold_ref
    assert reader.manifest_sha256() == sha((p8 / "gold" / "manifest.json").read_bytes())


def test_nothing_is_read_until_a_record_is_asked_for(tmp_path: Path) -> None:
    p8, _ = world(tmp_path)
    reader = GoldReader(p8 / "gold")
    for path in (p8 / "gold").iterdir():
        path.unlink()  # a reader that read eagerly would have kept the manifest
    with pytest.raises(GoldError, match="cannot read the gold manifest"):
        reader.manifest()


def test_a_changed_gold_line_is_refused_by_its_pin(tmp_path: Path) -> None:
    p8, loaded = world(tmp_path)
    path = p8 / "gold" / "gold-dev.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"e1"', '"e9"'), encoding="utf-8")
    manifest = p8 / "gold" / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    del data["gold_files"]  # leave the line pin as the only guard
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(GoldError, match="differs from its pin"):
        GoldReader(p8 / "gold").record(loaded.tasks[0].record)


def test_a_gold_file_that_differs_from_its_file_pin_is_refused(tmp_path: Path) -> None:
    p8, loaded = world(tmp_path)
    path = p8 / "gold" / "gold-dev.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(GoldError, match="differs from its pin in the gold manifest"):
        GoldReader(p8 / "gold").record(loaded.tasks[0].record)


def test_a_gold_ref_that_differs_from_the_manifest_pin_is_refused(tmp_path: Path) -> None:
    p8, loaded = world(tmp_path)
    forged = loaded.tasks[0].record.model_copy(update={"gold_ref": "0" * 64})
    with pytest.raises(GoldError, match="differs from the task's gold_ref"):
        GoldReader(p8 / "gold").record(forged)


def test_a_task_without_a_pin_or_a_line_and_a_bad_file_name_are_refused(tmp_path: Path) -> None:
    p8, loaded = world(tmp_path)
    reader = GoldReader(p8 / "gold")
    stranger = loaded.tasks[0].record.model_copy(update={"task_id": "casp-dev-77"})
    with pytest.raises(GoldError, match="no gold pin"):
        reader.record(stranger)
    manifest = p8 / "gold" / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["gold_by_task"]["casp-dev-01"]["file"] = "../gold-dev.jsonl"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(GoldError, match="plain file name"):
        GoldReader(p8 / "gold").record(loaded.tasks[0].record)


def test_a_line_that_names_another_class_is_refused(tmp_path: Path) -> None:
    lines = [task_line("casp-dev-01", "T1")]
    p8 = write_p8(tmp_path, lines)
    loaded = load_task_set("casp-dev", p8, budgets())
    other = loaded.tasks[0].record.model_copy(update={"task_class": "T2"})
    with pytest.raises(GoldError, match="another class or scorer"):
        GoldReader(p8 / "gold").record(other)


# ------------------------------------------------------------------ no gold in the scorer code
@pytest.mark.parametrize("module", ["answers.py", "scorers.py"])
def test_the_scorer_modules_import_no_file_access_and_no_gold_reader(module: str) -> None:
    tree = ast.parse((SRC / module).read_text(encoding="utf-8"))
    imported: set[str] = set()
    calls: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
        elif isinstance(node, ast.Call):
            func = node.func
            calls.add(func.id if isinstance(func, ast.Name) else getattr(func, "attr", ""))
    assert not imported & {"pathlib", "os", "io", "json", "glob", "shutil", "tempfile", "builtins"}
    assert not any("gold" in name for name in imported)
    assert not calls & {"open", "read_text", "read_bytes", "listdir", "scandir", "glob", "rglob"}
    source = (SRC / module).read_text(encoding="utf-8")
    for needle in ("gold-dev", "gold-v1", "gold-examples", "SHA256SUMS"):
        assert needle not in source, needle
    assert re.search(r"\b01[0-9A-Z]{24}\b", source) is None  # no episode id (ULID) is embedded
    assert re.search(r"\b[0-9a-f]{64}\b", source) is None  # no digest of a gold file either


def test_importing_the_bench_modules_opens_no_file(tmp_path: Path) -> None:
    code = """
import builtins, importlib, io, os, pathlib, sys
import robosearch.schemas, robosearch.casp.registry, robosearch.casp.runtime_dir
import robosearch.casp.sdk, robosearch.casp.generate, robosearch.casp.session
import robosearch.casp.workspace, robosearch.casp.runtime_result, robosearch.providers.base
import yaml
def boom(*a, **k):
    raise AssertionError("a file was opened at import time")
builtins.open = boom
io.open = boom
pathlib.Path.open = boom
pathlib.Path.read_text = boom
pathlib.Path.read_bytes = boom
os.listdir = boom
os.scandir = boom
for name in ("answers", "scorers", "tasks", "gold", "accounting", "scoring", "b1", "b4", "drivers"):
    importlib.import_module("robosearch.casp.bench." + name)
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=tmp_path,
    )
    assert result.returncode == 0, result.stderr[-800:]
    assert result.stdout.strip() == "ok"
