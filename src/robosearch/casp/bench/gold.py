"""Read the independent gold of a task, at run time, from a directory the caller names.

The gold (``data/reports/p8/gold/``, task P8-B1) is written by an independent builder and is not
part of the code: this module only knows its FORMAT (a manifest ``manifest.json`` and one JSON line
per task in the files it names) and reads it when :class:`GoldReader` is asked for a task. It reads
nothing at import time and holds no gold. The scorers (``scorers.py``) never import it.

Fail closed (:class:`GoldError`): the manifest or a gold file is unreadable, the file name is not a
plain name inside the directory, a file differs from its pin in ``gold_files``, the task has no
pin, no line carries its id, the sha256 of its line differs from the pin of the manifest or from
``TaskRecord.gold_ref`` (the pin the run directory stores), or the line names another class or
another scorer. A gold line is pinned by the sha256 of the line text without its newline (the
``gold_ref`` convention of the builder).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from robosearch.schemas import TaskRecord

__all__ = ["GoldError", "GoldReader", "GoldRecord"]

_MANIFEST = "manifest.json"


class GoldError(ValueError):
    """The gold directory, a gold file or a pin is missing, malformed or does not match."""


@dataclass(frozen=True)
class GoldRecord:
    """The gold of one task: the ``gold`` object (scorer input) and the pins it was read under."""

    task_id: str
    task_class: str
    scorer_id: str
    line_sha256: str
    gold: Mapping[str, object]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class GoldReader:
    """The gold of a directory, read lazily (one gold file at most once)."""

    def __init__(self, gold_dir: Path) -> None:
        self._dir = gold_dir
        self._manifest: dict[str, Any] | None = None
        self._lines: dict[str, dict[str, str]] = {}

    # ------------------------------------------------------------------ manifest
    def manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            path = self._dir / _MANIFEST
            try:
                raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                raise GoldError("cannot read the gold manifest (manifest.json)") from exc
            if not isinstance(raw, dict):
                raise GoldError("the gold manifest is not a JSON object")
            self._manifest = cast("dict[str, Any]", raw)
        return self._manifest

    def manifest_sha256(self) -> str:
        """sha256 of the gold manifest file (names the gold a report was scored against)."""
        try:
            return _sha256((self._dir / _MANIFEST).read_bytes())
        except OSError as exc:
            raise GoldError("cannot read the gold manifest (manifest.json)") from exc

    def _pin(self, task_id: str) -> dict[str, Any]:
        by_task = self.manifest().get("gold_by_task")
        pin = cast("dict[str, Any]", by_task).get(task_id) if isinstance(by_task, dict) else None
        if not isinstance(pin, dict):
            raise GoldError(f"task {task_id} has no gold pin in the gold manifest")
        return cast("dict[str, Any]", pin)

    # ------------------------------------------------------------------ files
    def _file_lines(self, name: str) -> dict[str, str]:
        """``task_id -> line text`` of one gold file (checked against ``gold_files``)."""
        cached = self._lines.get(name)
        if cached is not None:
            return cached
        if not name or Path(name).name != name or name.startswith("."):
            raise GoldError("a gold file name must be a plain file name")
        try:
            data = (self._dir / name).read_bytes()
        except OSError as exc:
            raise GoldError(f"cannot read the gold file {name}") from exc
        files = self.manifest().get("gold_files")
        entry = cast("dict[str, Any]", files).get(name) if isinstance(files, dict) else None
        if isinstance(entry, dict):
            stated = cast("dict[str, Any]", entry).get("sha256")
            if stated is not None and stated != _sha256(data):
                raise GoldError(f"the gold file {name} differs from its pin in the gold manifest")
        lines: dict[str, str] = {}
        for text in data.decode("utf-8").split("\n"):
            if not text.strip():
                continue
            try:
                record = cast("object", json.loads(text))
            except ValueError as exc:
                raise GoldError(f"a line of {name} is not valid JSON") from exc
            task_id = (
                cast("dict[str, Any]", record).get("task_id") if isinstance(record, dict) else None
            )
            if isinstance(task_id, str):
                lines[task_id] = text
        self._lines[name] = lines
        return lines

    # ------------------------------------------------------------------ records
    def record(self, task: TaskRecord) -> GoldRecord:
        """The verified gold record of ``task`` (see the module docstring for the checks)."""
        pin = self._pin(task.task_id)
        name = pin.get("file")
        wanted = pin.get("gold_sha256")
        if not isinstance(name, str) or not isinstance(wanted, str):
            raise GoldError(f"the gold pin of {task.task_id} is malformed")
        if wanted != task.gold_ref:
            raise GoldError(f"the gold pin of {task.task_id} differs from the task's gold_ref")
        text = self._file_lines(name).get(task.task_id)
        if text is None:
            raise GoldError(f"no gold line for task {task.task_id}")
        if _sha256(text.encode("utf-8")) != wanted:
            raise GoldError(f"the gold line of {task.task_id} differs from its pin")
        record = cast("dict[str, Any]", json.loads(text))
        task_class, scorer_id, gold = (
            record.get("class"),
            record.get("scorer_id"),
            record.get("gold"),
        )
        if task_class != task.task_class or scorer_id != task.scorer:
            raise GoldError(f"the gold line of {task.task_id} names another class or scorer")
        if not isinstance(gold, dict):
            raise GoldError(f"the gold line of {task.task_id} has no gold object")
        return GoldRecord(
            task_id=task.task_id,
            task_class=str(task_class),
            scorer_id=str(scorer_id),
            line_sha256=wanted,
            gold=cast("Mapping[str, object]", gold),
        )
