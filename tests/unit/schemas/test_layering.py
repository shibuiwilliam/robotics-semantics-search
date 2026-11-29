"""L1 must import nothing internal (CLAUDE.md 3.1 and invariant 8), checked via the AST."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import robosearch.schemas as schemas_pkg

pytestmark = pytest.mark.unit

SCHEMAS_DIR = Path(schemas_pkg.__file__).parent


def _violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "robosearch" and not (len(parts) >= 2 and parts[1] == "schemas"):
                    bad.append(f"{path.name}:{node.lineno} import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            parts = mod.split(".") if mod else []
            if node.level > 1:
                bad.append(f"{path.name}:{node.lineno} relative import escapes schemas ({mod})")
            elif node.level == 0 and parts and parts[0] == "robosearch":
                if len(parts) == 1:
                    # `from robosearch import x` may pull in any subpackage / settings
                    bad.append(f"{path.name}:{node.lineno} from robosearch import ...")
                elif parts[1] != "schemas":
                    bad.append(f"{path.name}:{node.lineno} from {mod} import ...")
    return bad


def test_there_are_modules_to_check() -> None:
    names = {p.name for p in SCHEMAS_DIR.glob("*.py")}
    assert {"uri.py", "events.py", "episode.py", "segment.py", "search.py"} <= names
    assert {"ltr.py", "index.py", "__init__.py"} <= names
    assert {"errors.py", "raw.py", "channels.py", "candidates.py", "recall.py"} <= names
    assert {"feature_log.py", "feedback.py", "_json.py"} <= names


def test_schemas_import_no_other_robosearch_subpackage() -> None:
    violations: list[str] = []
    for path in sorted(SCHEMAS_DIR.rglob("*.py")):
        violations.extend(_violations(path))
    assert violations == []


def test_detector_catches_violations(tmp_path: Path) -> None:
    f = tmp_path / "bad.py"
    f.write_text(
        "import robosearch.settings\n"
        "from robosearch.providers import base\n"
        "from robosearch import settings\n"
        "from .. import settings as s\n"
        "from robosearch.schemas import ok\n"
    )
    assert len(_violations(f)) == 4
