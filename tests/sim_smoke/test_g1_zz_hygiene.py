"""G1 bullet 9b: the suite leaves the environment, the repo tree, ~/.cache and data/ untouched.

File name sorts last among the ``test_g1_*`` modules on purpose: the snapshot is taken when this
module is imported (collection time, before any test ran) and compared after the other G1
modules ran. Run alone it still checks everything the pipeline calls it makes could leave behind.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.sim_smoke._g1_corpus import ENV_AT_IMPORT, ENV_LEAKS, REPO_ROOT, Corpus, env_diff
from tests.sim_smoke._g1_corpus import g1_corpus as g1_corpus

pytestmark = pytest.mark.sim

# Paths other concurrent work legitimately edits; anything else new in `git status` is ours.
FOREIGN_PREFIXES = ("src/", "tests/", "docs/", "configs/", "scripts/", ".claude/")
FOREIGN_FILES = {"PLAN.md", "CLAUDE.md", "README.md", "pyproject.toml", "uv.lock"}
CACHE_ROOT = Path.home() / ".cache"

# The ONLY ROBOSEARCH_* variables the autouse hermetic fixture (tests/fixture_support.py,
# ``isolate_environment``) sets per test, so they legitimately differ from collection time.
# A ROBOSEARCH_* variable that existed at collection time is stripped by that fixture
# ("removed ..."), which is tolerated; anything else added or changed is a leak.
HERMETIC_ENV_VARS = frozenset(
    {"ROBOSEARCH_DATA_DIR", "ROBOSEARCH_ENV_FILE", "ROBOSEARCH_HEAVY_LOCK"}
)


def _git_status() -> set[str]:
    out = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    return {line for line in out.splitlines() if line}


def _foreign(line: str) -> bool:
    path = line[3:].strip().strip('"')
    return path in FOREIGN_FILES or path.startswith(FOREIGN_PREFIXES)


def _root_strays() -> dict[str, tuple[int, int]]:
    """Gitignored FILES directly in the repo root (e.g. ``MUJOCO_LOG.TXT`` written by a render
    whose cwd is the repo), as ``{name: (size, mtime_ns)}``. ``git status`` does not list them."""
    out = subprocess.run(
        ["git", "status", "--porcelain", "--ignored", "--untracked-files=normal"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    strays: dict[str, tuple[int, int]] = {}
    for line in out.splitlines():
        if not line.startswith("!! "):
            continue
        name = line[3:].strip().strip('"')
        path = REPO_ROOT / name
        if "/" not in name.rstrip("/") and path.is_file():
            st = path.stat()
            strays[name] = (st.st_size, st.st_mtime_ns)
    return strays


def _tree(root: Path, skip: tuple[str, ...] = ()) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    if not root.exists():
        return out
    for p in root.rglob("*"):
        rel = str(p.relative_to(root))
        if any(rel.startswith(s) for s in skip) or not p.is_file():
            continue
        st = p.stat()
        out[rel] = (st.st_size, st.st_mtime_ns)
    return out


def _cache_snapshot() -> tuple[set[str], dict[str, tuple[int, int]]]:
    top: set[str] = {p.name for p in CACHE_ROOT.iterdir()} if CACHE_ROOT.exists() else set()
    # the heavy-lock wrapper legitimately owns ~/.cache/robosearch/heavy.lock*
    return top, _tree(CACHE_ROOT / "robosearch", skip=("heavy.lock",))


_GIT_BEFORE = _git_status()
_STRAYS_BEFORE = _root_strays()
_DATA_BEFORE = _tree(REPO_ROOT / "data")
_DATA_EXISTED = (REPO_ROOT / "data").exists()
_CACHE_BEFORE = _cache_snapshot()


def test_pipeline_calls_left_os_environ_untouched(g1_corpus: Corpus) -> None:
    assert g1_corpus.pass1.failed_shards == []
    assert ENV_LEAKS == [], f"os.environ changed by a pipeline call: {ENV_LEAKS}"


def test_environment_equals_collection_time_environment() -> None:
    now = dict(os.environ)
    # per-test hermetic fixtures set these themselves
    ignored = {"PYTEST_CURRENT_TEST"} | HERMETIC_ENV_VARS

    def tolerated(entry: str) -> bool:
        action, name = entry.split(" ", 1)
        if name in ignored:
            return True
        # stripped by the hermetic fixture (it existed at collection time)
        return name.startswith("ROBOSEARCH_") and action == "removed"

    diff = [d for d in env_diff(ENV_AT_IMPORT, now) if not tolerated(d)]
    assert diff == [], f"os.environ differs from collection time: {diff}"
    assert "ROBOSEARCH_ALLOW_API" not in now


def test_repo_tree_has_no_new_files_outside_foreign_work_areas(g1_corpus: Corpus) -> None:
    assert g1_corpus.pass1.failed_shards == []
    new = {line for line in _git_status() - _GIT_BEFORE if not _foreign(line)}
    assert not new, f"suite left files in the repo tree: {sorted(new)}"


def test_no_gitignored_strays_in_the_repo_root(g1_corpus: Corpus) -> None:
    """Renders must not drop ``MUJOCO_LOG.TXT`` & co. into the repo root (it is gitignored, so
    the ``git status`` check above cannot see it): none created, none grown or touched."""
    assert g1_corpus.pass1.failed_shards == []
    after = _root_strays()
    created = sorted(set(after) - set(_STRAYS_BEFORE))
    changed = sorted(n for n in set(after) & set(_STRAYS_BEFORE) if after[n] != _STRAYS_BEFORE[n])
    assert not created, f"suite created gitignored files in the repo root: {created}"
    assert not changed, f"suite modified gitignored files in the repo root: {changed}"


def test_repo_data_dir_untouched(g1_corpus: Corpus) -> None:
    assert g1_corpus.pass1.failed_shards == []
    data = REPO_ROOT / "data"
    assert data.exists() == _DATA_EXISTED, "repo data/ was created or removed"
    assert _tree(data) == _DATA_BEFORE, "repo data/ changed"
    # the corpus lives in the tmp dir, not under the repo
    assert REPO_ROOT not in g1_corpus.data_dir.resolve().parents


def test_user_cache_untouched(g1_corpus: Corpus) -> None:
    assert g1_corpus.pass1.failed_shards == []
    top_before, tree_before = _CACHE_BEFORE
    top_after, tree_after = _cache_snapshot()
    assert top_after - top_before == set(), f"new ~/.cache entries: {top_after - top_before}"
    assert tree_after == tree_before, "files under ~/.cache/robosearch changed"
