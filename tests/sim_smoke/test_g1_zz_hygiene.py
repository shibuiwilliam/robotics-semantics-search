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
from tests.sim_smoke._tree_snapshot import (
    Snapshot,
    diff_snapshots,
    root_findings,
    snapshot_root_entries,
    snapshot_tree,
)

pytestmark = pytest.mark.sim

# Paths other concurrent work legitimately edits; anything else new in `git status` is ours.
FOREIGN_PREFIXES = ("src/", "tests/", "docs/", "configs/", "scripts/", ".claude/")
FOREIGN_FILES = {"PLAN.md", "CLAUDE.md", "README.md", "pyproject.toml", "uv.lock"}
CACHE_ROOT = Path.home() / ".cache"

# pytest-timeout counts fixture setup, so either test below also pays for building ``g1_corpus``
# when it is selected on its own. Measured on the reference machine with ~476k files under data/:
# one data/ walk ~13 s (~33 s single-threaded, and far slower on a loaded host with
# endpoint-security file scanning); the repo-root check < 0.1 s.
DATA_CHECK_TIMEOUT_SEC = 300
ROOT_CHECK_TIMEOUT_SEC = 120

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


def _data_changes(data: Path, existed: bool, before: Snapshot) -> list[str]:
    """Differences of ``data`` from its earlier state: the directory itself and every file."""
    root: list[str] = []
    if data.exists() != existed:
        root.append(f"{'removed' if existed else 'created'} the directory itself")
    return root + diff_snapshots(before, snapshot_tree(data))


def _cache_snapshot() -> tuple[set[str], Snapshot]:
    top: set[str] = {p.name for p in CACHE_ROOT.iterdir()} if CACHE_ROOT.exists() else set()
    # the heavy-lock wrapper legitimately owns ~/.cache/robosearch/heavy.lock*
    return top, snapshot_tree(CACHE_ROOT / "robosearch", skip=("heavy.lock",))


_GIT_BEFORE = _git_status()
_ROOT_BEFORE = snapshot_root_entries(REPO_ROOT)
_DATA_EXISTED = (REPO_ROOT / "data").exists()
_DATA_BEFORE = snapshot_tree(REPO_ROOT / "data")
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


@pytest.mark.timeout(ROOT_CHECK_TIMEOUT_SEC)
def test_no_gitignored_strays_in_the_repo_root(g1_corpus: Corpus) -> None:
    """Renders must not drop ``MUJOCO_LOG.TXT`` & co. into the repo root (it is gitignored, so
    the ``git status`` check above cannot see it): no gitignored file created, grown or touched,
    and no new top-level directory (ignored or empty ones are invisible to ``git status``)."""
    assert g1_corpus.pass1.failed_shards == []
    created, changed = root_findings(_ROOT_BEFORE, snapshot_root_entries(REPO_ROOT))
    assert not created, f"suite created hidden entries in the repo root: {created}"
    assert not changed, f"suite modified gitignored files in the repo root: {changed}"


@pytest.mark.timeout(DATA_CHECK_TIMEOUT_SEC)
def test_repo_data_dir_untouched(g1_corpus: Corpus) -> None:
    assert g1_corpus.pass1.failed_shards == []
    changes = _data_changes(REPO_ROOT / "data", _DATA_EXISTED, _DATA_BEFORE)
    # report a bounded sample: a failed comparison of two ~500k-entry dicts would never print
    assert not changes, f"repo data/ changed ({len(changes)} findings): {changes[:20]}"
    # the corpus lives in the tmp dir, not under the repo
    assert REPO_ROOT not in g1_corpus.data_dir.resolve().parents


def test_user_cache_untouched(g1_corpus: Corpus) -> None:
    assert g1_corpus.pass1.failed_shards == []
    top_before, tree_before = _CACHE_BEFORE
    top_after, tree_after = _cache_snapshot()
    assert top_after - top_before == set(), f"new ~/.cache entries: {top_after - top_before}"
    changes = diff_snapshots(tree_before, tree_after)
    assert not changes, f"files under ~/.cache/robosearch changed: {changes[:20]}"


# --------------------------------------------------------- the checkers detect what they claim


def _write(path: Path, content: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _chunk(root: Path, episode: int) -> Path:
    return root / "lake" / f"ep{episode:03d}" / "telemetry.zarr" / "qpos" / "c" / "0"


def _reference_walk(root: Path) -> Snapshot:
    """The straightforward (slow) definition of a snapshot."""
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


@pytest.mark.parametrize("threads", [1, 4])
def test_tree_walker_detects_created_removed_resized_and_retimestamped_files(
    tmp_path: Path, threads: int
) -> None:
    root = tmp_path / "tree"
    # more subtrees than the walker expands breadth-first, so the thread pool does real work
    n_episodes = 300
    for i in range(n_episodes):
        _write(_chunk(root, i))
    _write(root / "top.txt")
    _write(root / ".hidden" / "f")
    (root / "empty").mkdir()
    (root / "file_link").symlink_to(root / "top.txt")
    (root / "dir_link").symlink_to(root / "lake", target_is_directory=True)  # not followed

    before = snapshot_tree(root, threads=threads)
    assert before == _reference_walk(root)
    assert len(before) == n_episodes + 3
    assert diff_snapshots(before, snapshot_tree(root, threads=threads)) == []

    _write(_chunk(root, 7), b"longer")  # resized
    touched = _chunk(root, 150)
    st = touched.stat()
    os.utime(touched, ns=(st.st_atime_ns, st.st_mtime_ns + 1))  # same size, new mtime
    _chunk(root, 299).unlink()  # removed
    _write(_chunk(root, 42).with_name("1"))  # created next to existing files
    _write(root / "empty" / "a" / "b" / "new")  # created in new nested directories

    def rel(path: Path) -> str:
        return path.relative_to(root).as_posix()

    assert diff_snapshots(before, snapshot_tree(root, threads=threads)) == [
        f"created {rel(root / 'empty' / 'a' / 'b' / 'new')}",
        f"created {rel(_chunk(root, 42).with_name('1'))}",
        f"removed {rel(_chunk(root, 299))}",
        f"changed {rel(_chunk(root, 7))}",
        f"changed {rel(touched)}",
    ]


def test_tree_walker_skips_only_the_given_prefixes(tmp_path: Path) -> None:
    for name in ("heavy.lock", "heavy.lock.json", "heavy.lock.d/owner", "kept", "sub/heavy.lock"):
        _write(tmp_path / "tree" / name)
    found = snapshot_tree(tmp_path / "tree", skip=("heavy.lock",))
    assert sorted(found) == ["kept", "sub/heavy.lock"]


def test_data_check_detects_the_directory_being_created_or_removed(tmp_path: Path) -> None:
    data = tmp_path / "tree" / "data"
    assert _data_changes(data, False, {}) == []
    data.mkdir(parents=True)  # even an empty one
    assert _data_changes(data, False, {}) == ["created the directory itself"]
    data.rmdir()
    assert _data_changes(data, True, {}) == ["removed the directory itself"]
    assert _data_changes(data, True, {"f": (1, 1)}) == [
        "removed the directory itself",
        "removed f",
    ]


def test_root_check_detects_new_and_modified_hidden_entries(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True, timeout=60)
    _write(repo / ".gitignore", b"/data/\n*.log\n/.pytest_cache/\n")
    _write(repo / "grown.log")
    _write(repo / "touched.log")
    _write(repo / "src" / "keep")
    before = snapshot_root_entries(repo)
    assert {"grown.log", "touched.log", "src/", ".git/"} == set(before)
    assert root_findings(before, snapshot_root_entries(repo)) == ([], [])

    _write(repo / "grown.log", b"longer")
    st = (repo / "touched.log").stat()
    os.utime(repo / "touched.log", ns=(st.st_atime_ns, st.st_mtime_ns + 1))
    _write(repo / "MUJOCO.log")  # new ignored file
    _write(repo / "data" / "lake" / "f")  # new ignored directory
    (repo / "mlruns").mkdir()  # new empty directory, not matched by any ignore rule
    _write(repo / ".pytest_cache" / "f")  # tolerated tool cache
    _write(repo / "notes.txt")  # visible to `git status`: that check's business
    _write(repo / "src" / "new.log")  # not directly in the root

    assert root_findings(before, snapshot_root_entries(repo)) == (
        ["MUJOCO.log", "data/", "mlruns/"],
        ["grown.log", "touched.log"],
    )
