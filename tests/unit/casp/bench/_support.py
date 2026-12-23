"""Fixtures of the bench tests: a synthetic frozen task set with its pins and a synthetic gold."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from robosearch.casp.registry import BudgetProfile, load_budgets

REPO_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = REPO_ROOT / "configs" / "casp"
REAL_P8 = REPO_ROOT / "data" / "reports" / "p8"

OPTIONS: dict[str, dict[str, Any]] = {
    "recall_precision": {"k_cap": 200, "pass_precision": 0.9, "pass_recall": 0.9},
    "exact_value": {"identity": "cell", "n_exact": True, "rate_abs_tol": 0.0005},
    "table_equal": {
        "abs_tol": {
            "count_*": 0,
            "friction": 0.0005,
            "kg": 0.0005,
            "mean_stability": 0.0005,
            "n": 0,
            "seconds": 0.005,
            "success_rate": 0.0005,
        },
        "missing_or_extra_row": "fail",
        "pass_rule": "all cells within tolerance",
    },
    "set_f1": {"pass_f1": 0.9, "score": "f1"},
    "constraint_sat": {
        "pass_rule": "all constraints satisfied",
        "score": "fraction of constraints satisfied",
    },
    "cell_set_equal": {"pass_rule": "cell set equal and termination_reason == objective_satisfied"},
    "empty_ok": {
        "pass_rule": "no items and an own unresolved entry (or termination_reason == no_results)"
    },
}
SCORER_OF = {
    "T1": "recall_precision",
    "T2": "exact_value",
    "T3": "table_equal",
    "T4": "set_f1",
    "T5": "constraint_sat",
    "T6": "set_f1",
    "T7": "cell_set_equal",
    "T8": "empty_ok",
}
PARAMS: dict[str, dict[str, Any]] = {
    "T1": {"filters": {"task_type": "stack"}, "events": ["GRASP_ACQUIRED"]},
    "T2": {"keys": ["task_type", "target_object"], "min_n": 10, "direction": "lowest"},
    "T3": {"keys": ["task_type"], "columns": ["n", "success_rate", "median_duration_sec"]},
    "T4": {"axis": "surface_friction", "relation": "higher"},
    "T5": {"cell_keys": ["target_object"], "total": 3, "max_per_family": 1, "per_cell_min": 1},
    "T6": {"axis": "surface_friction", "relation": "higher", "events": ["GRASP_LOSS"]},
    "T7": {"keys": ["task_type", "target_object"], "count": "failures", "threshold": 5},
    "T8": {"probe": {"type": "select_zero"}, "request": "extreme_cell"},
}


def budgets() -> BudgetProfile:
    return load_budgets(CONFIG_DIR / "budgets.yaml")


def task_line(
    task_id: str,
    task_class: str,
    *,
    set_name: str = "casp-dev",
    request: Mapping[str, Any] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    line: dict[str, Any] = {
        "task_id": task_id,
        "set": set_name,
        "template_id": f"{task_class}.synthetic",
        "class": task_class,
        "text_en": f"Synthetic question {task_id}.",
        "text_ja": f"{task_id} の合成質問。",
        "params": PARAMS[task_class],
        "answer_shape": {"kind": "episode_ids", "result_field": "items"},
        "scorer": {"id": SCORER_OF[task_class], "options": OPTIONS[SCORER_OF[task_class]]},
        "budget": dict(request or {"exec_wall_sec": 30, "llm_calls_max": 8, "primitive_calls": 12}),
        "difficulty": "easy",
        "gold_ref": None,
        "labels_as_stored": True,
        "seen_template": None,
    }
    line.update(extra)
    return line


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def write_p8(
    root: Path,
    lines: Sequence[dict[str, Any]],
    *,
    name: str = "casp-dev",
    gold_lines: Mapping[str, dict[str, Any]] | None = None,
    mutate_manifest: Callable[[dict[str, Any]], None] | None = None,
    sidecar: bool = False,
    tasks_pins: bool = False,
) -> Path:
    """A p8 directory: ``tasks/<name>.jsonl`` + pinned manifest, ``gold/`` with the gold lines.

    ``gold_lines`` maps task id to the ``gold`` object; the gold file, its manifest and the pins
    are written canonically (one JSON line per task, ``gold_sha256`` = sha of the line).
    """
    p8 = root / "p8"
    (p8 / "tasks").mkdir(parents=True)
    (p8 / "gold").mkdir()
    data = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
    (p8 / "tasks" / f"{name}.jsonl").write_text(data, encoding="utf-8")
    manifest: dict[str, Any] = {"files": {f"{name}.jsonl": {"sha256": sha(data)}}}
    if mutate_manifest is not None:
        mutate_manifest(manifest)
    manifest_bytes = json.dumps(manifest, sort_keys=True).encode()
    (p8 / "tasks" / "manifest.json").write_bytes(manifest_bytes)
    if sidecar:
        (p8 / "tasks" / "manifest.json.sha256").write_text(sha(manifest_bytes) + "\n")
    gold_file = f"gold-{name.split('-')[1]}.jsonl"
    gold_text: list[str] = []
    by_task: dict[str, Any] = {}
    for line in lines:
        task_id = line["task_id"]
        record = {
            "task_id": task_id,
            "class": line["class"],
            "scorer_id": line.get("scorer", {}).get("id", "none"),
            "gold": (gold_lines or {}).get(task_id, {}),
        }
        text = json.dumps(record, sort_keys=True, separators=(",", ":"))
        gold_text.append(text)
        by_task[task_id] = {"file": gold_file, "gold_sha256": sha(text), "class": line["class"]}
    gold_data = "\n".join(gold_text) + "\n"
    (p8 / "gold" / gold_file).write_text(gold_data, encoding="utf-8")
    gold_manifest: dict[str, Any] = {
        "gold_by_task": by_task,
        "gold_files": {gold_file: {"sha256": sha(gold_data), "tasks": len(lines)}},
    }
    if tasks_pins:
        gold_manifest["tasks_pins"] = {
            "manifest_json_sha256": sha(manifest_bytes),
            "files": {f"{name}.jsonl": sha(data)},
        }
    (p8 / "gold" / "manifest.json").write_text(json.dumps(gold_manifest), encoding="utf-8")
    return p8
