"""Prove the import-linter contracts (P0-10) pass on the real tree and catch violations.

The violation matrix runs on a SCRATCH COPY of ``src/`` + ``pyproject.toml`` (never the repo):
one probe module is added to a chosen package and ``lint-imports`` must fail naming the expected
contract.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
LINT_IMPORTS = Path(sys.executable).parent / "lint-imports"

C1 = "C1 strict layers"
C2 = "C2 sim never imports providers or index"
C3 = "C3 L1 (schemas, settings)"
C4 = "C4 search never imports ltr or api"
C5 = "C5 mujoco/glfw only in sim"
C6 = "C6 model SDKs only in providers"
C7 = "C7 Vespa client only in index"
C8 = "C8 S3 clients only in storage"
C9 = "C9 ClickHouse client only in ltr"
C10 = "C10 Dagster only in orchestration"
C11 = "C11 JAX only in sim"
C12 = "C12 agentic keeps its loop process light"
C13 = "C13 agentic reaches models only via provider Protocols"
C14 = "C14 casp keeps its process light and off the renderer"
C15 = "C15 casp reaches models and indexes only via Protocols"
C16 = "C16 the PolicyPy interpreter is self-contained"

MISSING_MSG = (
    f"import-linter console script not found at {LINT_IMPORTS}: the G0 layering proof cannot run. "
    "Install the dev dependencies (`uv sync`); this must never be skipped silently."
)


def _run(cwd: Path, pythonpath: Path | None = None) -> subprocess.CompletedProcess[str]:
    assert LINT_IMPORTS.exists(), MISSING_MSG
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    return subprocess.run(
        [str(LINT_IMPORTS), "--no-cache"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    """A throwaway copy of the source tree + pyproject; returns its root."""
    shutil.copytree(
        REPO_ROOT / "src",
        tmp_path / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
    )
    shutil.copy(REPO_ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    return tmp_path


def _write_probe(root: Path, package: str, body: str) -> None:
    pkg_dir = root / "src" / "robosearch" / package
    pkg_dir.mkdir(parents=True, exist_ok=True)
    init = pkg_dir / "__init__.py"
    if not init.exists():
        init.write_text("", encoding="utf-8")
    (pkg_dir / "_probe.py").write_text(body + "\n", encoding="utf-8")


def _write_top_level(root: Path, module: str, body: str) -> None:
    (root / "src" / "robosearch" / f"{module}.py").write_text(body + "\n", encoding="utf-8")


_BROKEN_SUFFIX = re.compile(r"BROKEN(?: \(\d+ ignored imports?\))?$")


def _is_broken(output: str, contract: str) -> bool:
    """True if the report line for ``contract`` says BROKEN (the name also shows on KEPT lines).

    A contract with ``ignore_imports`` (C15) prints ``BROKEN (N ignored imports)``, so the status
    word may be followed by that suffix; a bare ``BROKEN`` ending is still accepted.
    """
    return any(
        line.startswith(contract) and _BROKEN_SUFFIX.search(line.rstrip()) is not None
        for line in output.splitlines()
    )


def _check(root: Path) -> subprocess.CompletedProcess[str]:
    return _run(root, pythonpath=root / "src")


def test_lint_imports_is_installed() -> None:
    """Hard failure (never a skip) when the layer-proof tool is missing."""
    assert LINT_IMPORTS.exists(), MISSING_MSG


def test_real_tree_satisfies_all_contracts() -> None:
    proc = _run(REPO_ROOT)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "0 broken" in proc.stdout


# (case id, package holding the probe, probe source, contract that must be reported broken)
VIOLATIONS: list[tuple[str, str, str, str]] = [
    ("schemas->settings", "schemas", "import robosearch.settings", C1),
    ("settings->providers", "settings", "import robosearch.providers", C1),
    ("settings->index", "settings", "import robosearch.index", C1),
    ("search->ltr", "search", "import robosearch.ltr", C4),
    ("search->api", "search", "import robosearch.api", C4),
    ("providers->index", "providers", "import robosearch.index", C1),
    ("index->providers", "index", "import robosearch.providers", C1),
    ("storage->sim", "storage", "import robosearch.sim", C1),
    ("pipeline->search", "pipeline", "import robosearch.search", C1),
    ("sim->providers", "sim", "import robosearch.providers", C2),
    ("sim->index", "sim", "import robosearch.index", C2),
    ("schemas->torch", "schemas", "import torch", C3),
    ("schemas->duckdb", "schemas", "import duckdb", C3),
    ("ltr->mujoco", "ltr", "import mujoco", C5),
    ("api->mujoco", "api", "import mujoco", C5),
    ("search->openai", "search", "import openai", C6),
    ("pipeline->transformers", "pipeline", "import transformers", C6),
    ("lazy schemas->ltr", "schemas", "def f() -> None:\n    import robosearch.ltr", C1),
    ("pipeline->httpx", "pipeline", "import httpx", C6),
    ("search->requests", "search", "import requests", C6),
    ("ltr->huggingface_hub", "ltr", "import huggingface_hub", C6),
    ("api->ollama", "api", "import ollama", C6),
    ("schemas->ray", "schemas", "import ray", C3),
    ("api->cli", "api", "import robosearch.cli", C1),
    ("api->orchestration", "api", "import robosearch.orchestration", C1),
    ("search->vespa", "search", "import vespa", C7),
    ("index._local->vespa", "index/_local", "import vespa", C7),
    ("ltr->vespa", "ltr", "from vespa.application import Vespa", C7),
    ("schemas->vespa", "schemas", "import vespa", C3),
    ("pipeline->httpr", "pipeline", "import httpr", C6),
    ("index->httpr", "index", "import httpr", C6),
    ("sim->s3fs", "sim", "import s3fs", C8),
    ("index->botocore", "index", "import botocore", C8),
    ("api->clickhouse", "api", "import clickhouse_connect", C9),
    ("index->clickhouse", "index", "import clickhouse_connect", C9),
    ("cli->dagster", "search", "import dagster", C10),
    ("api->jax", "api", "import jax", C11),
    ("pipeline->jax", "pipeline", "def f() -> None:\n    import jax.numpy", C11),
    ("orchestration->httpx", "orchestration", "import httpx", C6),
    ("orchestration->httpr", "orchestration", "import httpr", C6),
    ("orchestration->vespa", "orchestration", "import vespa", C7),
    ("orchestration->s3fs", "orchestration", "import s3fs", C8),
    ("orchestration->clickhouse", "orchestration", "import clickhouse_connect", C9),
    ("orchestration->jax", "orchestration", "import jax", C11),
    # Phase 7 (ADR-0023 addendum P7-E0): `agentic` is an independent sibling of `api`
    ("agentic->api", "agentic", "import robosearch.api", C1),
    ("api->agentic", "api", "import robosearch.agentic", C1),
    ("agentic->mujoco", "agentic", "import mujoco", C5),
    ("agentic->httpx", "agentic", "import httpx", C6),
    ("agentic->ltr", "agentic", "import robosearch.ltr", C12),
    ("agentic->pipeline", "agentic", "import robosearch.pipeline", C12),
    ("agentic->api_guard", "agentic", "import robosearch.providers.api_guard", C13),
    ("agentic->gemini_robotics", "agentic", "import robosearch.providers.gemini_robotics", C13),
    # Phase 8 (ADR-0024 D-3): `casp` is a third independent sibling of `api` and `agentic`
    ("casp->api", "casp", "import robosearch.api", C1),
    ("api->casp", "api", "import robosearch.casp", C1),
    ("casp->agentic", "casp", "import robosearch.agentic", C1),
    ("agentic->casp", "agentic", "import robosearch.casp", C1),
    ("casp->mujoco", "casp", "import mujoco", C5),
    ("casp->httpx", "casp", "import httpx", C6),
    ("casp->openai", "casp", "import openai", C6),
    ("casp->vespa", "casp", "import vespa", C7),
    ("casp->s3fs", "casp", "import s3fs", C8),
    ("casp->clickhouse_connect", "casp", "import clickhouse_connect", C9),
    ("casp->dagster", "casp", "import dagster", C10),
    ("casp->jax", "casp", "import jax", C11),
    ("casp->ltr", "casp", "import robosearch.ltr", C14),
    ("casp->pipeline", "casp", "import robosearch.pipeline", C14),
    ("casp->sim", "casp", "import robosearch.sim", C14),
    ("casp->api_guard", "casp", "import robosearch.providers.api_guard", C15),
    ("casp->mlx_local", "casp", "import robosearch.providers.mlx_local", C15),
    ("casp->local_backend", "casp", "import robosearch.index.local_backend", C15),
    ("casp->vespa_backend", "casp", "import robosearch.index.vespa_backend", C15),
    ("casp.lang->search", "casp/lang", "import robosearch.search", C16),
    ("casp.lang->storage", "casp/lang", "import robosearch.storage", C16),
    ("casp.lang->casp.sdk", "casp/lang", "import robosearch.casp.sdk", C16),
    ("casp.lang->os", "casp/lang", "import os", C16),
    ("casp.lang->subprocess", "casp/lang", "import subprocess", C16),
    ("casp.lang->importlib", "casp/lang", "import importlib", C16),
]


@pytest.mark.parametrize(
    ("package", "body", "contract"),
    [pytest.param(p, b, c, id=case) for case, p, b, c in VIOLATIONS],
)
def test_violation_is_caught(scratch: Path, package: str, body: str, contract: str) -> None:
    if package == "settings":  # a plain module, not a package: append to the scratch copy
        with (scratch / "src" / "robosearch" / "settings.py").open("a", encoding="utf-8") as fh:
            fh.write("\n" + body + "\n")
    else:
        _write_probe(scratch, package, body)
    if "robosearch.orchestration" in body:
        _write_probe(scratch, "orchestration", "X = 1")
    if "robosearch.cli" in body:
        _write_top_level(scratch, "cli", "import robosearch.api")
    proc = _check(scratch)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    assert _is_broken(out, contract), out


def test_unlisted_top_level_package_is_a_violation(scratch: Path) -> None:
    _write_probe(scratch, "newpkg", "X = 1")
    proc = _check(scratch)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    assert _is_broken(out, C1) and "newpkg" in out, out


ALLOWED: list[tuple[str, str, str]] = [
    ("sim->storage", "sim", "import robosearch.storage"),
    ("ltr->search", "ltr", "import robosearch.search"),
    ("pipeline->sim", "pipeline", "import robosearch.sim"),
    ("providers->openai", "providers", "import openai"),
    ("api->providers", "api", "import robosearch.providers"),
    ("sim->mujoco", "sim", "import mujoco"),
    ("providers->httpx", "providers", "import httpx"),
    ("providers->ollama", "providers", "import ollama"),
    ("providers->schemas", "providers", "import robosearch.schemas"),
    ("index->vespa", "index", "import vespa"),
    ("storage->s3fs", "storage", "import s3fs"),
    ("ltr->clickhouse", "ltr", "import clickhouse_connect"),
    ("orchestration->dagster", "orchestration", "import dagster"),
    ("orchestration->storage", "orchestration", "import robosearch.storage"),
    ("sim->jax", "sim", "import jax"),
    ("agentic->search", "agentic", "import robosearch.search"),
    ("agentic->sim", "agentic", "import robosearch.sim"),
    ("agentic->providers.base", "agentic", "import robosearch.providers.base"),
    ("agentic->providers.factory", "agentic", "import robosearch.providers.factory"),
    ("casp->search", "casp", "import robosearch.search"),
    ("casp->storage", "casp", "import robosearch.storage"),
    ("casp->index.base", "casp", "import robosearch.index.base"),
    ("casp->schemas", "casp", "import robosearch.schemas"),
    ("casp->providers.base", "casp", "import robosearch.providers.base"),
    ("casp->providers.factory", "casp", "import robosearch.providers.factory"),
    ("casp.lang->ast", "casp/lang", "import ast"),
    ("casp.lang->math", "casp/lang", "import math"),
]


@pytest.mark.parametrize(
    ("package", "body"),
    [pytest.param(p, b, id=case) for case, p, b in ALLOWED],
)
def test_allowed_import_stays_green(scratch: Path, package: str, body: str) -> None:
    _write_probe(scratch, package, body)
    proc = _check(scratch)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "0 broken" in out


# (case id, top-level module that receives the probe line, probe line, contract that must break)
TOP_LEVEL_VIOLATIONS: list[tuple[str, str, str, str]] = [
    ("cli_er->cli_casp", "cli_er", "import robosearch.cli_casp", C1),
    ("cli_casp->cli_er", "cli_casp", "import robosearch.cli_er", C1),
]


def _append_top_level(root: Path, module: str, body: str) -> None:
    """Add ``body`` to an existing top-level module of the scratch copy (keeps its own imports)."""
    path = root / "src" / "robosearch" / f"{module}.py"
    assert path.exists(), f"{module}.py is missing from the scratch copy"
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n" + body + "\n")


@pytest.mark.parametrize(
    ("module", "body", "contract"),
    [pytest.param(m, b, c, id=case) for case, m, b, c in TOP_LEVEL_VIOLATIONS],
)
def test_top_level_module_violation_is_caught(
    scratch: Path, module: str, body: str, contract: str
) -> None:
    _append_top_level(scratch, module, body)
    proc = _check(scratch)
    out = proc.stdout + proc.stderr
    assert proc.returncode != 0, out
    assert _is_broken(out, contract), out


def test_cli_casp_may_import_casp(scratch: Path) -> None:
    """`robosearch.cli_casp` sits above `casp` and builds and injects its parts (ADR-0024 D-3)."""
    _append_top_level(scratch, "cli_casp", "import robosearch.casp")
    proc = _check(scratch)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "0 broken" in out


def test_cli_above_api_is_allowed(scratch: Path) -> None:
    """`robosearch.cli` is an optional top layer; it may import the app (`serve` command)."""
    _write_top_level(scratch, "cli", "import robosearch.api")
    proc = _check(scratch)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "0 broken" in out


# --------------------------------------------------------------------------
# Source scan: model SDKs and raw clients live only in providers/ (invariants 10, 11)
# --------------------------------------------------------------------------

SRC_ROOT = REPO_ROOT / "src" / "robosearch"
SDK_ROOTS = frozenset(
    {"openai", "google", "ollama", "huggingface_hub", "transformers", "sentence_transformers"}
)
PAID_API_ROOTS = frozenset({"openai", "google"})  # google.genai; must go through the ApiGuard
GUARD_MODULE = "robosearch.providers.api_guard"


def _is_sdk(top: str) -> bool:
    return top in SDK_ROOTS or top == "mlx" or top.startswith("mlx_")


def _scan_imports(source: str) -> tuple[set[str], bool]:
    """Return (top-level external packages imported anywhere, whether the api_guard is imported)."""
    tops: set[str] = set()
    guarded = False
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tops.add(alias.name.split(".")[0])
                guarded = guarded or alias.name == GUARD_MODULE
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0 and mod:
                tops.add(mod.split(".")[0])
            names = {a.name for a in node.names}
            absolute = node.level == 0
            relative = node.level >= 1 and (
                mod == "api_guard" or (not mod and "api_guard" in names)
            )
            is_guard_abs = absolute and (
                mod == GUARD_MODULE or (mod == "robosearch.providers" and "api_guard" in names)
            )
            if is_guard_abs or relative:  # `relative`: import inside providers/
                guarded = True
    return tops, guarded


def test_scan_helper_detects_sdk_and_guard() -> None:
    tops, guarded = _scan_imports("def f():\n    import openai\n    from google import genai\n")
    assert {"openai", "google"} <= tops and not guarded
    _, guarded = _scan_imports("from robosearch.providers.api_guard import ApiGuard\n")
    assert guarded
    _, guarded = _scan_imports("from .api_guard import ApiGuard\n")
    assert guarded
    assert _is_sdk("mlx_lm") and _is_sdk("mlx") and not _is_sdk("mlxfoo")


def test_sdk_imports_live_only_in_providers_and_paid_ones_use_the_guard() -> None:
    modules = sorted(SRC_ROOT.rglob("*.py"))
    assert len(modules) >= 20, f"scan walked only {len(modules)} modules: broken checkout?"
    outside: list[str] = []
    unguarded: list[str] = []
    for path in modules:
        rel = path.relative_to(SRC_ROOT)
        in_providers = rel.parts[0] == "providers"
        tops, guarded = _scan_imports(path.read_text(encoding="utf-8"))
        if any(_is_sdk(t) for t in tops) and not in_providers:
            outside.append(str(rel))
        if tops & PAID_API_ROOTS and not guarded:
            unguarded.append(str(rel))
    assert not outside, f"model SDK imported outside robosearch/providers/: {outside}"
    assert not unguarded, f"paid-API SDK imported without {GUARD_MODULE}: {unguarded}"


# --------------------------------------------------------------------------
# Orchestration drives the stages only through the CLI as subprocesses (ADR-0017). import-linter
# cannot name a module that does not exist yet, so the rule is a source scan.
# --------------------------------------------------------------------------

ORCHESTRATION_MAY_IMPORT = frozenset({"orchestration", "schemas", "settings", "storage"})


def _internal_imports(source: str) -> set[str]:
    """Second-level ``robosearch`` names imported anywhere (relative imports stay inside)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = (
                [f"robosearch.{a.name}" for a in node.names]
                if node.module == "robosearch"
                else [node.module]
            )
        else:
            continue
        for name in names:
            parts = name.split(".")
            if parts[0] == "robosearch" and len(parts) > 1:
                found.add(parts[1])
    return found


def test_internal_import_scan_helper() -> None:
    source = "import robosearch.sim.x\nfrom robosearch import cli\nfrom robosearch.api import a\n"
    assert _internal_imports(source) == {"sim", "cli", "api"}


def test_orchestration_drives_only_the_cli() -> None:
    """Vacuous until ``orchestration/`` exists (P5-E1); binding from then on."""
    package = SRC_ROOT / "orchestration"
    bad = {
        str(path.relative_to(SRC_ROOT)): sorted(extra)
        for path in sorted(package.rglob("*.py"))
        if (extra := _internal_imports(path.read_text(encoding="utf-8")) - ORCHESTRATION_MAY_IMPORT)
    }
    assert not bad, f"orchestration must start stages as CLI subprocesses: {bad}"


def test_cli_may_import_agentic(scratch: Path) -> None:
    """`robosearch.cli` sits above both application siblings (`robosearch agent ...` commands)."""
    _write_top_level(scratch, "cli", "import robosearch.agentic")
    proc = _check(scratch)
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, out
    assert "0 broken" in out
