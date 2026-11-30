"""AST layering checks for the Protocol modules (CLAUDE.md 3.1, invariant 8, ADR-0001)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

import robosearch

pytestmark = pytest.mark.unit

PKG = Path(robosearch.__file__).parent
FORBIDDEN_FROM_L2 = {"pipeline", "search", "ltr", "api"}


def scan_imports(source: str, module_parts: tuple[str, ...]) -> set[str]:
    """Return the second-level names imported from ``robosearch`` (e.g. ``ltr``, ``settings``).

    ``module_parts`` is the module's dotted path below ``robosearch`` (``("search", "ranker")``).
    ``from robosearch import x`` counts as importing ``x``; relative imports are resolved.
    """
    tree = ast.parse(source)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "robosearch" and len(parts) > 1:
                    found.add(parts[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = ["robosearch", *module_parts[:-1]]
                base = base[: len(base) - (node.level - 1)]
                parts = [*base, *(node.module.split(".") if node.module else [])]
            else:
                parts = node.module.split(".") if node.module else []
            if not parts or parts[0] != "robosearch":
                continue
            if len(parts) > 1:
                found.add(parts[1])
            else:
                found.update(alias.name for alias in node.names)
    return found


def imported_subpackages(path: Path) -> set[str]:
    parts = path.relative_to(PKG).with_suffix("").parts
    return scan_imports(path.read_text(encoding="utf-8"), parts)


def test_ranker_imports_no_l5_l6_or_pipeline() -> None:
    imports = imported_subpackages(PKG / "search" / "ranker.py")
    assert not imports & {"ltr", "api", "pipeline"}
    assert imports <= {"schemas", "index"}


@pytest.mark.parametrize(
    ("rel", "allowed"),
    [
        ("index/base.py", {"schemas"}),
        ("providers/base.py", {"schemas", "settings"}),
        ("sim/base.py", {"schemas"}),
        ("ltr/base.py", {"schemas"}),
    ],
)
def test_l2_protocol_modules_import_only_allowed_layers(rel: str, allowed: set[str]) -> None:
    imports = imported_subpackages(PKG / rel)
    assert not imports & FORBIDDEN_FROM_L2
    assert imports <= allowed, imports - allowed


def test_l2_siblings_stay_independent() -> None:
    assert "index" not in imported_subpackages(PKG / "providers" / "base.py")
    assert "providers" not in imported_subpackages(PKG / "index" / "base.py")
    assert "settings" not in imported_subpackages(PKG / "index" / "base.py")


def test_detector_resolves_all_import_forms() -> None:
    src = (
        "from robosearch import ltr\n"
        "import robosearch.api.x\n"
        "from robosearch.schemas import A\n"
        "from ..pipeline import y\n"
        "from . import sibling\n"
        "import numpy\n"
    )
    found = scan_imports(src, ("search", "ranker"))
    assert found == {"ltr", "api", "schemas", "pipeline", "search"}


def test_importing_schemas_pulls_no_providers_or_index() -> None:
    code = (
        "import sys\n"
        "import robosearch.schemas\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] == 'robosearch' and "
        "m.split('.')[1:2] in (['providers'], ['index'], ['search'], ['ltr'], ['api'], "
        "['pipeline'], ['settings']))\n"
        "print(bad)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True
    )
    assert proc.stdout.strip() == "[]"
