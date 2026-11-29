"""Error scrubbing, the bind-address default and the layer / invariant hygiene of ``api/``."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from robosearch.api.config import DEFAULT_HOST
from robosearch.api.errors import scrub

pytestmark = pytest.mark.unit

API = Path(__file__).resolve().parents[3] / "src" / "robosearch" / "api"
API_FILES = sorted(API.glob("*.py"))
SEARCH = API.parent / "search"


@pytest.mark.parametrize(
    "text",
    [
        "open /Users/me/data/lake/episodes/x/telemetry.zarr failed",
        "file:///Users/me/data/lake/x.mp4 is gone",
        "C:\\Users\\me\\lake\\x.mp4 is gone",
        "see ~/data/lake/x",
        "s3://bucket/key/x.mp4 unreachable",
        "[Errno 2] No such file or directory: '/var/folders/ab/cd/index/seg.tantivy'",
    ],
)
def test_scrub_removes_absolute_paths_and_uris(text: str) -> None:
    out = scrub(text)
    assert "<path>" in out
    for leak in ("/Users", "me/data", "/var/folders", "bucket", "C:\\", "~/data", "file://"):
        assert leak not in out


def test_scrub_keeps_ordinary_text_and_limits_length() -> None:
    assert scrub("dims 16 (index) != 12 (text embedder)") == "dims 16 (index) != 12 (text embedder)"
    assert scrub("a/b is a ratio 3/4") == "a/b is a ratio 3/4"
    assert len(scrub("x" * 5000, limit=100)) == 100
    cut = scrub("y" * 50, limit=10)
    assert cut == "y" * 7 + "..." and len(cut) == 10  # the cut is marked and stays within limit
    assert scrub("y" * 10, limit=10) == "y" * 10  # at the limit: untouched


_SPACED = "/private/var/John Doe/My Repo/configs/ltr/ship.yaml"
_LEAKS = ("John", "Doe", "My Repo", "configs/ltr", "/private")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # quoted, as OSError / repr / YAML marks write them
        (
            f"[Errno 2] No such file or directory: '{_SPACED}'",
            "[Errno 2] No such file or directory: '<path>'",
        ),
        (f'in "{_SPACED}", line 1, column 10', 'in "<path>", line 1, column 10'),
        (f"PosixPath('{_SPACED}') and `{_SPACED}`", "PosixPath('<path>') and `<path>`"),
        ('"/Users/John O\'Brien/My Repo" is gone', '"<path>" is gone'),
        ("'/Users/John O'Brien/My Repo' is gone", "'<path>' is gone"),
        ("'/Volumes/My Disk' -> '/Volumes/Other Disk'", "'<path>' -> '<path>'"),
        ("b'/Volumes/My Disk' failed", "b'<path>' failed"),
        ("'~/My Documents' and 'C:\\Users\\John Doe'", "'<path>' and '<path>'"),
        ("'file:///Users/John Doe/a b.mp4' is gone", "'<path>' is gone"),
        # unquoted
        (f"cannot open {_SPACED}", "cannot open <path>"),
        (f"cannot open {_SPACED}: permission denied", "cannot open <path>: permission denied"),
        ("open /Volumes/My Disk/data failed", "open <path> failed"),
        ("open /My Disk/data", "open <path>"),
        ("open /Users/me/my projects/data: gone", "open <path>: gone"),
        ("(see /Users/me/my projects/data)", "(see <path>)"),
        ("/Users/me/Mobile Documents/com~apple/My Big Robot Repo/data/x now", "<path> now"),
        ("open /Users/me/My Final File.txt failed", "open <path> failed"),
        ("open /Users/me/Screen Shot 2026-01-01.png", "open <path>"),
        ("/Users/me/Project (old)/configs/x.yaml missing", "<path> missing"),
        ("cannot read /Users/John O'Brien/x/y", "cannot read <path>"),
        ("see ~/My Documents/robo data/x.yaml", "see <path>"),
        ("C:\\Users\\John Doe\\My Repo\\ship.yaml is gone", "<path> is gone"),
        ("file:///Users/John Doe/My Repo/x.yaml unreachable", "<path> unreachable"),
        ("cannot open /Users/me/a,b/c;d/e:f/x.yaml: gone", "cannot open <path>: gone"),
        ("~/runs/2026-11-29T12:00/x, then retry", "<path>, then retry"),
        ("/Users/me/x.yaml, /Users/me/My Repo/y.yaml", "<path>, <path>"),
    ],
)
def test_scrub_removes_paths_with_spaces_entirely(text: str, expected: str) -> None:
    assert scrub(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        f"ShipConfigError: cannot read ship.yaml: [Errno 2] No such file: '{_SPACED}'",
        f"FileNotFoundError: {_SPACED}",
    ],
)
def test_no_fragment_of_a_spaced_path_survives(text: str) -> None:
    out = scrub(text)
    for leak in _LEAKS:
        assert leak not in out, (leak, out)


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("cannot open /a/b/c and/or the cache", " and/or the cache"),
        ("/a/b/c has 3/4 files", " has 3/4 files"),
        ("wrote /tmp/x/y in 1.0s", " in 1.0s"),
        ("loaded /a/b/c; read/write ratio 1/2", "; read/write ratio 1/2"),
        ("no config at /a/b/c. Run scripts/x/y.py instead", " Run scripts/x/y.py instead"),
        ("/a/b/c was copied to data/lake/x.mp4", " was copied to data/lake/x.mp4"),
        ("copy /a/b/c I/O error", " I/O error"),
        ("see /a/b/c then retry the input/output step", " then retry the input/output step"),
        ("/a/b/c scored 3/4", " scored 3/4"),
        ("/a/b/c N/A", " N/A"),
        ("/a/b/c uses the train/test split", " uses the train/test split"),
        ("(see /a/b/c) for details", ") for details"),
        ("cannot open /a/b/c --rebuild a/b", " --rebuild a/b"),
        ("compare /a/b/c vs data/x.yaml", " vs data/x.yaml"),
    ],
)
def test_scrub_keeps_the_prose_after_a_path(text: str, kept: str) -> None:
    out = scrub(text)
    assert "<path>" in out and out.endswith(kept) and "/a/b" not in out, out


@pytest.mark.parametrize(
    "text",
    [
        "rrf fallback: scene_discovery (Tier 1 MRR delta +0.047 [-0.037, +0.128] (CI includes "
        "0, not T1_strict)); Tier 2 MRR delta -0.014",
        "the model/version pair and the ndcg@10/mrr metrics",
        "the users' and the 'data' dir",
        "expected '/' or 'a/b', got 3 / 4",
        "friction 0.3 and/or slip; m / s",
    ],
)
def test_scrub_leaves_prose_without_paths_alone(text: str) -> None:
    assert scrub(text) == text


def test_the_documented_bind_address_is_loopback() -> None:
    assert DEFAULT_HOST == "127.0.0.1"
    for path in API_FILES:  # no code literal binds the wildcard address (docstrings may name it)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
        assert "0.0.0.0" not in literals, path.name


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
    return found


@pytest.mark.parametrize("path", API_FILES, ids=lambda p: p.name)
def test_api_imports_no_renderer_simulator_or_model_sdk(path: Path) -> None:
    """Invariants 4, 10, 11: no mujoco / glfw / sim / raw HTTP or model SDKs in the API process."""
    banned = ("mujoco", "glfw", "robosearch.sim", "torch", "transformers", "httpx", "openai")
    for module in _imports(path):
        assert not module.startswith(banned), (path.name, module)


LTR_WIRING_MODULES = {"serving.py"}
"""The ONLY ``api`` module that may import L5 (``robosearch.ltr``): the wiring of ADR-0001."""


@pytest.mark.parametrize("path", API_FILES, ids=lambda p: p.name)
def test_api_does_not_import_the_cli_and_confines_ltr_to_the_wiring_module(path: Path) -> None:
    """ADR-0001: L6 wires the L5 reranker into the L4 orchestrator, in ``serving.py`` only;
    ``cli`` is the layer above."""
    for module in _imports(path):
        assert not module.startswith("robosearch.cli"), (path.name, module)
        if path.name not in LTR_WIRING_MODULES:
            assert not module.startswith("robosearch.ltr"), (path.name, module)


def test_the_wiring_module_exists_and_is_the_one_that_imports_ltr() -> None:
    importing = {
        p.name for p in API_FILES if any(m.startswith("robosearch.ltr") for m in _imports(p))
    }
    assert importing == LTR_WIRING_MODULES


READ_SIDE_PROMOTION: frozenset[str] = frozenset(
    {
        "ArmResolution",
        "ArmStatus",
        "DemotionStatus",
        "ProfileStatus",
        "PromotionPaths",
        "ServingResolution",
        "read_serving_status",
        "resolve_serving",
    }
)
"""What the API may take of ``ltr.promotion``: what resolves and reports. No command that
promotes, demotes, shares, rolls back or registers (ADR-0013 D-12)."""


@pytest.mark.parametrize("path", API_FILES, ids=lambda p: p.name)
def test_the_api_only_reads_what_is_promoted(path: Path) -> None:
    """No HTTP route can change what is served: no write-side name of the gate is reachable."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module == "robosearch.ltr.promotion":
                names = {a.name for a in node.names}
                assert names <= READ_SIDE_PROMOTION, (path.name, names - READ_SIDE_PROMOTION)
            assert not node.module.startswith(
                ("robosearch.ltr._promotion", "robosearch.ltr.retrain")
            ), (path.name, node.module)
            if node.module == "robosearch.ltr":
                assert not {a.name for a in node.names} & {"promotion", "retrain"}, path.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(
                    ("robosearch.ltr.promotion", "robosearch.ltr._promotion")
                ), (path.name, alias.name)


def test_search_and_ltr_below_api_never_import_the_api() -> None:
    """L4 and L5 stay below L6: nothing under ``search/`` or ``ltr/`` imports ``robosearch.api``."""
    for layer in ("search", "ltr"):
        for path in sorted((API.parent / layer).rglob("*.py")):
            for module in _imports(path):
                assert not module.startswith("robosearch.api"), (str(path.name), module)


def test_search_never_imports_api() -> None:
    pattern = re.compile(r"^\s*(?:from|import)\s+robosearch\.api\b", re.M)
    for path in SEARCH.rglob("*.py"):
        assert pattern.search(path.read_text(encoding="utf-8")) is None, path


def test_api_has_no_global_random_and_no_file_writes() -> None:
    for path in API_FILES:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\bnp\.random\.(?!default_rng)|\brandom\.\w+\(", text), path.name
        assert "open_write" not in text and "write_bytes" not in text, path.name
