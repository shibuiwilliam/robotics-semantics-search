"""The strict loader of the frozen task files (P8-B3a): pins, unknown fields, budget mapping."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from robosearch.casp.bench.tasks import TaskFileError, load_task_set
from tests.unit.casp.bench._support import (
    REAL_P8,
    budgets,
    sha,
    task_line,
    write_p8,
)

pytestmark = pytest.mark.unit


def lines() -> list[dict[str, Any]]:
    return [task_line("casp-dev-01", "T1"), task_line("casp-dev-02", "T2")]


def test_a_synthetic_set_loads_with_gold_pins_options_and_the_raw_request(tmp_path: Path) -> None:
    p8 = write_p8(tmp_path, lines())
    loaded = load_task_set("casp-dev", p8, budgets())
    assert [t.task_id for t in loaded.tasks] == ["casp-dev-01", "casp-dev-02"]
    first = loaded.tasks[0]
    assert first.record.task_class == "T1" and first.record.scorer == "recall_precision"
    assert first.scorer_options["k_cap"] == 200
    assert first.request.llm_calls_max == 8 and first.request.primitive_calls == 12
    assert first.record.gold_ref == sha(
        json.dumps(
            {
                "task_id": "casp-dev-01",
                "class": "T1",
                "scorer_id": "recall_precision",
                "gold": {},
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    )
    assert loaded.raw_budgets["casp-dev-02"] == {
        "exec_wall_sec": 30.0,
        "llm_calls_max": 8.0,
        "primitive_calls": 12.0,
    }
    assert loaded.records == tuple(t.record for t in loaded.tasks)


def test_exec_wall_sec_only_tightens_the_class_budget(tmp_path: Path) -> None:
    short = [
        task_line(
            "casp-dev-01",
            "T1",
            request={"exec_wall_sec": 20, "llm_calls_max": 8, "primitive_calls": 5},
        )
    ]
    tight = load_task_set("casp-dev", write_p8(tmp_path / "a", short), budgets())
    assert tight.tasks[0].record.budget.wall_sec == 20.0
    long = [
        task_line(
            "casp-dev-01",
            "T1",
            request={"exec_wall_sec": 900, "llm_calls_max": 8, "primitive_calls": 5},
        )
    ]
    capped = load_task_set("casp-dev", write_p8(tmp_path / "b", long), budgets())
    assert capped.tasks[0].record.budget.wall_sec == budgets().for_class("T1").wall_sec


def test_a_task_file_that_differs_from_its_pin_is_refused(tmp_path: Path) -> None:
    p8 = write_p8(tmp_path, lines())
    path = p8 / "tasks" / "casp-dev.jsonl"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(TaskFileError, match=r"differs from its pin in tasks/manifest.json"):
        load_task_set("casp-dev", p8, budgets())


def test_a_manifest_that_differs_from_its_sidecar_digest_is_refused(tmp_path: Path) -> None:
    p8 = write_p8(tmp_path, lines(), sidecar=True)
    manifest = p8 / "tasks" / "manifest.json"
    manifest.write_text(manifest.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(TaskFileError, match=r"manifest.json.sha256"):
        load_task_set("casp-dev", p8, budgets())


def test_a_gold_manifest_that_pins_other_task_files_is_refused(tmp_path: Path) -> None:
    p8 = write_p8(tmp_path, lines(), tasks_pins=True)
    assert load_task_set("casp-dev", p8, budgets()).tasks  # consistent pins pass
    gold_manifest = p8 / "gold" / "manifest.json"
    data = json.loads(gold_manifest.read_text(encoding="utf-8"))
    data["tasks_pins"]["files"]["casp-dev.jsonl"] = "0" * 64
    gold_manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TaskFileError, match=r"pin of gold/manifest.json"):
        load_task_set("casp-dev", p8, budgets())


def test_an_unknown_field_is_an_error_not_a_silent_drop(tmp_path: Path) -> None:
    bad = [task_line("casp-dev-01", "T1", hidden_extra=1)]
    with pytest.raises(TaskFileError, match=r"unknown field.*hidden_extra"):
        load_task_set("casp-dev", write_p8(tmp_path, bad), budgets())


@pytest.mark.parametrize("field", ["scorer", "budget", "answer_shape", "params", "text_ja"])
def test_a_missing_required_field_is_an_error(tmp_path: Path, field: str) -> None:
    line = task_line("casp-dev-01", "T1")
    del line[field]
    with pytest.raises(TaskFileError, match=f"missing field.*{field}"):
        load_task_set("casp-dev", write_p8(tmp_path, [line]), budgets())


def test_a_budget_with_another_key_set_is_refused(tmp_path: Path) -> None:
    extra = task_line(
        "casp-dev-01",
        "T1",
        request={"exec_wall_sec": 5, "llm_calls_max": 8, "primitive_calls": 5, "tokens": 1},
    )
    with pytest.raises(TaskFileError, match="budget must hold exactly"):
        load_task_set("casp-dev", write_p8(tmp_path, [extra]), budgets())
    missing = task_line("casp-dev-01", "T1", request={"exec_wall_sec": 5, "llm_calls_max": 8})
    with pytest.raises(TaskFileError, match="budget must hold exactly"):
        load_task_set("casp-dev", write_p8(tmp_path / "b", [missing]), budgets())


def test_a_scorer_object_with_another_shape_is_refused(tmp_path: Path) -> None:
    line = task_line("casp-dev-01", "T1")
    line["scorer"] = {"id": "recall_precision", "options": {}, "extra": 1}
    with pytest.raises(TaskFileError, match="scorer must be an object"):
        load_task_set("casp-dev", write_p8(tmp_path, [line]), budgets())


def test_a_task_without_a_gold_pin_a_wrong_set_or_a_repeated_id_is_refused(tmp_path: Path) -> None:
    p8 = write_p8(tmp_path / "a", lines())
    manifest = p8 / "gold" / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    del data["gold_by_task"]["casp-dev-02"]
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(TaskFileError, match="casp-dev-02 has no gold pin"):
        load_task_set("casp-dev", p8, budgets())
    wrong = [task_line("casp-dev-01", "T1", set_name="casp-v1")]
    with pytest.raises(TaskFileError, match="belongs to set"):
        load_task_set("casp-dev", write_p8(tmp_path / "b", wrong), budgets())
    twice = [task_line("casp-dev-01", "T1"), task_line("casp-dev-01", "T1")]
    with pytest.raises(TaskFileError, match="appears twice"):
        load_task_set("casp-dev", write_p8(tmp_path / "c", twice), budgets())
    unknown_class = [task_line("casp-dev-01", "T1")]
    unknown_class[0]["class"] = "T9"
    with pytest.raises(TaskFileError, match="unknown class"):
        load_task_set("casp-dev", write_p8(tmp_path / "d", unknown_class), budgets())


def test_a_missing_file_is_a_clear_error_without_an_absolute_path(tmp_path: Path) -> None:
    p8 = write_p8(tmp_path, lines())
    with pytest.raises(TaskFileError, match=r"no task file casp-v1.jsonl") as info:
        load_task_set("casp-v1", p8, budgets())
    assert str(tmp_path) not in str(info.value)


def test_a_line_that_is_not_json_is_a_clear_error(tmp_path: Path) -> None:
    p8 = write_p8(tmp_path, lines())
    path = p8 / "tasks" / "casp-dev.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    manifest = p8 / "tasks" / "manifest.json"
    manifest.write_text(
        json.dumps({"files": {"casp-dev.jsonl": {"sha256": sha(path.read_bytes())}}}),
        encoding="utf-8",
    )
    with pytest.raises(TaskFileError, match=r"line 1 of casp-dev.jsonl is not valid JSON"):
        load_task_set("casp-dev", p8, budgets())


def test_seen_template_must_be_boolean_or_null(tmp_path: Path) -> None:
    bad = [task_line("casp-dev-01", "T1", seen_template="yes")]
    with pytest.raises(TaskFileError, match="seen_template"):
        load_task_set("casp-dev", write_p8(tmp_path, bad), budgets())


@pytest.mark.skipif(
    not (REAL_P8 / "tasks" / "manifest.json").is_file()
    or not (REAL_P8 / "gold" / "manifest.json").is_file(),
    reason="the frozen P8 task sets are not on this machine",
)
def test_the_real_frozen_sets_load_strictly() -> None:
    dev = load_task_set("casp-dev", REAL_P8, budgets())
    v1 = load_task_set("casp-v1", REAL_P8, budgets())
    examples = load_task_set("casp-examples", REAL_P8, budgets())
    assert (len(dev.tasks), len(v1.tasks), len(examples.tasks)) == (20, 60, 6)
    assert all(t.request.llm_calls_max == 8 for t in dev.tasks)
    assert {t.record.budget.wall_sec for t in dev.tasks} == {60.0}
    assert all(t.seen_template is not None for t in v1.tasks)
    assert dev.tasks[0].scorer_options  # the frozen options travel with the task


@pytest.mark.skipif(
    not (REAL_P8 / "tasks" / "manifest.json").is_file(),
    reason="the frozen P8 task sets are not on this machine",
)
def test_a_copy_of_the_real_dev_file_with_one_changed_byte_is_refused(tmp_path: Path) -> None:
    p8 = tmp_path / "p8"
    shutil.copytree(REAL_P8 / "tasks", p8 / "tasks", ignore=shutil.ignore_patterns("scripts"))
    shutil.copytree(REAL_P8 / "gold", p8 / "gold", ignore=shutil.ignore_patterns("scripts"))
    path = p8 / "tasks" / "casp-dev.jsonl"
    path.write_bytes(path.read_bytes().replace(b"casp-dev-01", b"casp-dev-0X", 1))
    with pytest.raises(TaskFileError, match="differs from its pin"):
        load_task_set("casp-dev", p8, budgets())
