"""The process rules of ADR-0023 A-18 that the import linter cannot see."""

from __future__ import annotations

import ast
import inspect
import subprocess
import sys
from pathlib import Path

import pytest

import robosearch.agentic.loop as loop_module
import robosearch.agentic.tools as tools_module
from robosearch.agentic.base import AgentToolbox, AttemptRunner, OutcomeVault
from robosearch.agentic.tools import EmptyToolbox

pytestmark = pytest.mark.unit

SUBMODULES = (
    "robosearch.agentic",
    "robosearch.agentic.base",
    "robosearch.agentic.config",
    "robosearch.agentic.journal",
    "robosearch.agentic.tools",
    "robosearch.agentic.loop",
    "robosearch.agentic.audit",
    "robosearch.agentic.stats",
    "robosearch.agentic.adapter",
    "robosearch.agentic.harness",
    "robosearch.agentic.report",
    "robosearch.agentic.estimate",
    "robosearch.agentic.fakes",
    "robosearch.agentic.wiring",
)
FORBIDDEN_LOADED = ("mujoco", "glfw", "google.genai", "openai", "torch", "lightgbm")


@pytest.mark.parametrize("module", SUBMODULES)
def test_importing_a_module_leaves_the_renderer_and_the_sdk_out(module: str) -> None:
    """Rule 1: no ``mujoco`` (or GL, SDK, ML) in the loop process."""
    code = (
        "import sys\n"
        f"import {module}\n"
        f"bad = [m for m in sys.modules if m.split('.')[0] in {FORBIDDEN_LOADED!r}"
        " or m.startswith('google.genai')]\n"
        "assert not bad, bad\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert result.returncode == 0, result.stderr[-800:]


def _imports(module: object) -> set[str]:
    tree = ast.parse(inspect.getsource(module))  # type: ignore[arg-type]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    return names


@pytest.mark.parametrize("module", [loop_module, tools_module])
def test_the_loop_and_the_tools_cannot_open_a_sealed_outcome(module: object) -> None:
    """Rule 2: they import neither the store that opens a sealed file nor the sim."""
    imported = _imports(module)
    assert not any("agent_store" in name for name in imported), imported
    assert not any(name.startswith("robosearch.sim") for name in imported), imported
    assert not any(name.startswith("robosearch.storage") for name in imported), imported
    tree = ast.parse(inspect.getsource(module))  # type: ignore[arg-type]
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    used |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    for token in ("OutcomeVault", "SealedOutcomeVault", "reveal", "AttemptOutcome", "agent_sealed"):
        assert token not in used, token


def test_the_vault_is_constructed_by_the_harness_only() -> None:
    src = Path(inspect.getfile(loop_module)).parent
    holders = sorted(
        p.name
        for p in src.glob("*.py")
        if "OutcomeVault" in p.read_text() or "SealedOutcomeVault" in p.read_text()
    )
    assert holders == ["base.py", "harness.py"]
    harness_source = (src / "harness.py").read_text()
    assert "SealedOutcomeVault(" not in harness_source  # injected, never built from a path here


def test_the_toolbox_and_the_runner_have_no_outcome_method() -> None:
    assert not any("reveal" in name for name in dir(EmptyToolbox))
    assert isinstance(EmptyToolbox(), AgentToolbox)
    assert "reveal" in dir(OutcomeVault) and "reveal" not in dir(AttemptRunner)


def test_agentic_uses_only_the_allowed_provider_modules() -> None:
    src = Path(inspect.getfile(loop_module)).parent
    allowed = {"robosearch.providers.base", "robosearch.providers.factory"}
    for path in sorted(src.glob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "robosearch.providers"
            ):
                assert node.module in allowed, (path.name, node.module)
