"""The process rules of ADR-0024 (D-3, D-4) that the import linter cannot see.

Written before the code they guard (P8-C2): every scan is also exercised on synthetic sources so
the checks cannot go vacuous on the docstring-only stubs.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SRC_ROOT = Path(__file__).resolve().parents[3] / "src" / "robosearch"
CASP_ROOT = SRC_ROOT / "casp"
LANG_ROOT = CASP_ROOT / "lang"
STRUCTURE_MODULE = CASP_ROOT / "structure.py"

FORBIDDEN_LOADED = ("mujoco", "openai", "transformers", "mlx", "httpx", "requests")
FORBIDDEN_CALLS = frozenset({"exec", "eval", "compile", "__import__"})
LANG_FORBIDDEN_CALLS = frozenset(
    {"getattr", "setattr", "delattr", "vars", "globals", "locals", "open"}
)
LANG_ALLOWED_IMPORTS = frozenset(
    {"__future__", "ast", "collections.abc", "dataclasses", "enum", "math", "typing"}
)
LANG_PACKAGE = "robosearch.casp.lang"


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC_ROOT.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _casp_modules() -> list[str]:
    names = [_module_name(p) for p in sorted(CASP_ROOT.rglob("*.py"))]
    return [*names, "robosearch.cli_casp"]


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _is_package(path: Path) -> bool:
    return path.name == "__init__.py"


# --------------------------------------------------------------------------
# Rule: importing casp and cli_casp loads no renderer and no model SDK or HTTP client
# --------------------------------------------------------------------------


@pytest.mark.parametrize("module", _casp_modules())
def test_importing_casp_leaves_the_renderer_and_the_sdks_out(module: str) -> None:
    code = (
        "import sys\n"
        f"import {module}\n"
        f"bad = [m for m in sys.modules if m.split('.')[0] in {FORBIDDEN_LOADED!r}"
        " or m.startswith('google.genai')]\n"
        "assert not bad, bad\n"
    )
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-800:]


def test_the_two_named_entry_modules_are_covered() -> None:
    names = _casp_modules()
    assert "robosearch.casp" in names and "robosearch.cli_casp" in names


# --------------------------------------------------------------------------
# Rule: no dynamic code execution or dynamic import anywhere in casp/
# --------------------------------------------------------------------------


def _dynamic_code_uses(tree: ast.AST) -> list[str]:
    """Calls of exec/eval/compile/__import__ (bare or ``builtins.``) and importlib imports."""
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALLS:
                found.append(f"call {func.id} (line {node.lineno})")
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in FORBIDDEN_CALLS
                and isinstance(func.value, ast.Name)
                and func.value.id == "builtins"
            ):
                found.append(f"call builtins.{func.attr} (line {node.lineno})")
        elif isinstance(node, ast.Import):
            found.extend(
                f"import {a.name} (line {node.lineno})"
                for a in node.names
                if a.name.split(".")[0] == "importlib"
            )
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and (node.module or "").split(".")[0] == "importlib":
                found.append(f"from {node.module} import ... (line {node.lineno})")
            elif node.level == 0 and node.module == "builtins":
                found.extend(
                    f"from builtins import {a.name} (line {node.lineno})"
                    for a in node.names
                    if a.name in FORBIDDEN_CALLS
                )
    return found


def test_dynamic_code_scan_detects_the_forbidden_forms() -> None:
    source = (
        "import importlib\n"
        "import importlib.util\n"
        "from importlib import import_module\n"
        "from builtins import exec\n"
        "import builtins\n"
        "exec('x')\neval('x')\ncompile('x', 'f', 'exec')\n__import__('os')\n"
        "builtins.eval('x')\n"
        "import re\nre.compile('x')\n"  # an attribute named compile on another module is fine
    )
    found = _dynamic_code_uses(ast.parse(source))
    assert len(found) == 9, found
    assert not _dynamic_code_uses(ast.parse("import re\nre.compile('x')\nx = 1\n"))


def test_casp_has_no_exec_eval_compile_dunder_import_or_importlib() -> None:
    paths = sorted(CASP_ROOT.rglob("*.py"))
    assert paths, "casp/ is empty: broken checkout?"
    bad = {
        str(p.relative_to(SRC_ROOT)): uses for p in paths if (uses := _dynamic_code_uses(_parse(p)))
    }
    assert not bad, f"dynamic code execution or import in casp/: {bad}"


# --------------------------------------------------------------------------
# Rule: the PolicyPy interpreter imports only an allow-list (C16 is the coarse net)
# --------------------------------------------------------------------------


def _inside_lang(name: str) -> bool:
    return name == LANG_PACKAGE or name.startswith(LANG_PACKAGE + ".")


def _is_allowed(name: str) -> bool:
    return name in LANG_ALLOWED_IMPORTS or _inside_lang(name)


def _resolve_imports(tree: ast.AST, module: str, *, is_package: bool) -> list[tuple[str, int]]:
    """Absolute names an import statement of ``tree`` brings in, relative ones resolved.

    ``from pkg import name`` yields ``pkg.name`` when that is an allowed module (so
    ``from collections import abc`` is accepted) and otherwise ``pkg`` when ``pkg`` is allowed
    (``from typing import Any``); a disallowed import yields its most specific name.
    """
    package = module if is_package else module.rpartition(".")[0]
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((a.name, node.lineno) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ""
            else:
                parts = package.split(".")
                keep = len(parts) - (node.level - 1)
                if keep < 1:
                    out.append(("<beyond the top-level package>", node.lineno))
                    continue
                prefix = ".".join(parts[:keep])
                base = f"{prefix}.{node.module}" if node.module else prefix
            for alias in node.names:
                child = f"{base}.{alias.name}"
                if _is_allowed(child) or not _is_allowed(base):
                    out.append((child, node.lineno))
                else:
                    out.append((base, node.lineno))
    return out


def _disallowed_lang_imports(tree: ast.AST, module: str, *, is_package: bool) -> list[str]:
    return [
        f"{name} (line {line})"
        for name, line in _resolve_imports(tree, module, is_package=is_package)
        if not _is_allowed(name)
    ]


def _lang_calls(tree: ast.AST) -> list[str]:
    return [
        f"{node.func.id} (line {node.lineno})"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in LANG_FORBIDDEN_CALLS
    ]


def _lang_closure() -> dict[Path, str]:
    """Every module of ``casp/lang`` plus the ``casp.lang`` modules they import (one level down)."""
    modules = {p: _module_name(p) for p in sorted(LANG_ROOT.rglob("*.py"))}
    for path, name in list(modules.items()):
        tree = _parse(path)
        for imported, _ in _resolve_imports(tree, name, is_package=_is_package(path)):
            if _inside_lang(imported):
                candidate = SRC_ROOT.parent / (imported.replace(".", "/") + ".py")
                package = SRC_ROOT.parent / imported.replace(".", "/") / "__init__.py"
                for found in (candidate, package):
                    if found.exists():
                        modules.setdefault(found, imported)
    return modules


def test_lang_scan_helpers_detect_violations() -> None:
    ok = ast.parse(
        "from __future__ import annotations\n"
        "import ast, math\n"
        "from collections.abc import Callable\n"
        "from collections import abc\n"
        "from dataclasses import dataclass\n"
        "from enum import Enum\n"
        "from typing import Any\n"
        "from . import nodes\n"
        "from .nodes import Node\n"
        "from robosearch.casp.lang.nodes import Node as N2\n"
    )
    assert _disallowed_lang_imports(ok, "robosearch.casp.lang.interp", is_package=False) == []
    bad = ast.parse(
        "import os\nimport collections\nfrom pathlib import Path\n"
        "from robosearch.casp import sdk\nfrom robosearch.casp.sdk import x\n"
        "from .. import runtime\nfrom ..sdk import y\nimport robosearch.search\n"
        "from robosearch import casp\n"
    )
    found = _disallowed_lang_imports(bad, "robosearch.casp.lang.interp", is_package=False)
    joined = " ".join(found)
    for needle in (
        "os ",
        "collections ",
        "pathlib.Path",
        "robosearch.casp.sdk",
        "robosearch.casp.runtime",
        "robosearch.search",
        "robosearch.casp ",
    ):
        assert needle in joined, (needle, found)
    calls = _lang_calls(ast.parse("getattr(a, 'b')\nsetattr(a, 'b', 1)\nopen('f')\nvars(a)\n"))
    assert len(calls) == 4
    assert _lang_calls(ast.parse("x.getattr('a')\nlen(a)\n")) == []


def test_lang_imports_are_a_subset_of_the_allow_list() -> None:
    assert LANG_ROOT.joinpath("__init__.py").exists()
    bad = {
        name: found
        for path, name in _lang_closure().items()
        if (found := _disallowed_lang_imports(_parse(path), name, is_package=_is_package(path)))
    }
    assert not bad, f"casp/lang imports outside the allow-list: {bad}"


def test_lang_uses_no_reflection_or_file_access_builtins() -> None:
    bad = {
        name: found
        for path, name in _lang_closure().items()
        if (found := _lang_calls(_parse(path)))
    }
    assert not bad, f"reflection or file access in casp/lang: {bad}"


# --------------------------------------------------------------------------
# Rule: one recall call site in casp/, the StructureReader (D-4, invariant 7)
# --------------------------------------------------------------------------


def _recall_call_lines(tree: ast.AST) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "recall"
    ]


def test_recall_scan_detects_call_sites() -> None:
    assert _recall_call_lines(ast.parse("self._backend.recall(req)\nbackend.recall(x)\n")) == [1, 2]
    assert _recall_call_lines(ast.parse("def recall(self): ...\nx = obj.recall\n")) == []


def test_only_the_structure_reader_calls_recall() -> None:
    assert STRUCTURE_MODULE.exists()
    paths = sorted(CASP_ROOT.rglob("*.py"))
    assert len(paths) >= 1
    bad = {
        str(p.relative_to(SRC_ROOT)): lines
        for p in paths
        if p != STRUCTURE_MODULE and (lines := _recall_call_lines(_parse(p)))
    }
    assert not bad, f".recall( outside casp/structure.py: {bad}"
