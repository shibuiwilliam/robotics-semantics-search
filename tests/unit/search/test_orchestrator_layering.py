"""Layer and hygiene checks of the L4 orchestrator (CLAUDE.md 3.1; invariants 8, 9, 11).

``lint-imports`` is the authoritative layer check (``uv run lint-imports``); these grep/AST based
tests keep working without it and add the checks import-linter cannot express.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

SEARCH = Path(__file__).resolve().parents[3] / "src" / "robosearch" / "search"
ORCHESTRATOR_FILES = [SEARCH / "orchestrator.py", *sorted((SEARCH / "_orchestrator").glob("*.py"))]
ALL_SEARCH_FILES = sorted(SEARCH.rglob("*.py"))

UPWARD = re.compile(r"^\s*(?:from|import)\s+robosearch(?:\.|\s+import\s+)(?:ltr|api|cli)\b", re.M)


def test_the_files_exist() -> None:
    assert all(p.is_file() for p in ORCHESTRATOR_FILES) and len(ORCHESTRATOR_FILES) >= 7


@pytest.mark.parametrize("path", ALL_SEARCH_FILES, ids=lambda p: str(p.relative_to(SEARCH)))
def test_l4_never_imports_ltr_api_or_cli(path: Path) -> None:
    """grep: no ``import robosearch.ltr`` / ``from robosearch.api ...`` in any L4 file."""
    text = path.read_text(encoding="utf-8")
    assert UPWARD.search(text) is None, f"{path.name} imports an upper layer"


@pytest.mark.parametrize("path", ALL_SEARCH_FILES, ids=lambda p: str(p.relative_to(SEARCH)))
def test_l4_import_nodes_reach_no_upper_layer(path: Path) -> None:
    """AST: also catches relative and aliased imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden = {"ltr", "api", "cli"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                assert not (parts[0] == "robosearch" and len(parts) > 1 and parts[1] in forbidden)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = module.split(".")
            if node.level == 0 and parts[0] == "robosearch":
                assert not (len(parts) > 1 and parts[1] in forbidden), module
                if len(parts) == 1:
                    assert not {a.name for a in node.names} & forbidden
            if node.level >= 2:  # relative import climbing out of search/
                assert parts[0] not in forbidden, module


def test_the_reranker_is_injected_not_imported() -> None:
    text = (SEARCH / "orchestrator.py").read_text(encoding="utf-8")
    assert "from robosearch.search.ranker import" in text  # the Protocol and the identity default
    assert not re.search(r"robosearch\.ltr", text)


@pytest.mark.parametrize("path", ORCHESTRATOR_FILES, ids=lambda p: p.name)
def test_no_global_randomness_and_no_api_tier(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert not re.search(r"\bnp\.random\.(?!default_rng|Generator)", text)
    assert not re.search(r"^\s*(?:import|from)\s+random\b", text, re.M)
    for forbidden in ("ROBOSEARCH_ALLOW_API", "openai_api", "gemini_api", "allow_api"):
        assert forbidden not in text, f"{path.name} mentions {forbidden}"
