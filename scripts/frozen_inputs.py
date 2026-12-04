#!/usr/bin/env python3
"""Frozen-input check of ADR-0019 D-1 (read-only on every frozen file).

    python scripts/frozen_inputs.py snapshot [--root DIR] [--manifest PATH] [--workers N] [--force]
    python scripts/frozen_inputs.py check    [--root DIR] [--manifest PATH] [--workers N]

``snapshot`` writes a sha256 manifest of EVERY file under the frozen paths (the bench-medium
index, the bench-medium lake corpus, the Tier 1 / Tier 2 label versions, the G3 evidence
directories, the byte-frozen configs, modules and gate test) plus a digest of the bench-medium
rows of the lake catalog (rows of that corpus only, sorted by episode id, with the column schema:
appending another corpus does not change it). ``check`` recomputes everything FROM CONTENT (no
stat shortcut: a same-size, same-mtime edit is still found), compares it with the manifest, prints
every differing path (``changed`` / ``added`` / ``removed``, ``catalog:<corpus>`` for the catalog)
and exits 1; 0 means identical, 2 means a usage or input error. Run before the first and after
every heavy job of the iteration; any difference stops it.

Nothing is ever written inside a frozen path: the manifest goes to ``--manifest`` (default
``data/reports/p4-iter2/frozen.sha256.json`` under the root), which is refused when it lies inside
a frozen path, and an existing manifest is never overwritten without ``--force``. Symbolic links
are not followed: the link target string is hashed. Files are hashed in a small thread pool
(``hashlib`` releases the GIL on large buffers); progress goes to stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

__all__ = [
    "FrozenSpec",
    "build_manifest",
    "default_spec",
    "diff_manifests",
    "main",
    "run_check",
    "run_snapshot",
]

SCHEMA: Final[str] = "robosearch-frozen-inputs-v1"
DEFAULT_MANIFEST: Final[str] = "data/reports/p4-iter2/frozen.sha256.json"
_CHUNK: Final[int] = 1 << 20
_EVAL_MODULES: Final[tuple[str, ...]] = (
    "gate", "latency_gate", "rederive", "report", "verdict", "served", "config",
    "verdict_file", "split",
)  # fmt: skip


class FrozenInputError(ValueError):
    """A frozen path is missing or the request is unsafe (exit code 2)."""


@dataclass(frozen=True, slots=True)
class FrozenSpec:
    """What is frozen: paths (files or directories, relative to the root) and the corpus whose
    catalog rows and lake episode directories are frozen too."""

    paths: tuple[str, ...]
    corpus: str = "bench-medium"
    catalog: str | None = "data/lake/catalog/episodes.parquet"
    episodes_dir: str = "data/lake/episodes"


def default_spec() -> FrozenSpec:
    """The frozen items of ADR-0019 D-1 (frozen until gate G3 is closed)."""
    paths = (
        "data/index/bench-medium",
        "data/labels/tier1/bench-medium/g2-s42-c251d80c1-fdb0bf2b0-q1000",
        "data/labels/tier2/queries/v1",
        "data/labels/tier2/qrels/v5",
        "data/reports/p3-eval/p3-eval-cf330fdf543c",
        "configs/ltr/ship.yaml",
        "configs/ltr/eval.yaml",
        "configs/ltr/labels.yaml",
        "src/robosearch/ltr/ship.py",
        *(f"src/robosearch/ltr/_eval/{m}.py" for m in _EVAL_MODULES),
        "src/robosearch/ltr/_labels/tier1_config.py",
        "src/robosearch/schemas/ltr.py",
        "tests/ranking_eval/test_ranking_gate.py",
        "data/reports/p3-24/g3_models",
        "data/reports/p3-24/g3_snapshot",
    )
    return FrozenSpec(paths=paths)


# ------------------------------------------------------------------------------------ hashing
def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _walk(root: Path, rel: str) -> list[str]:
    """Relative paths of every file and symlink under ``rel`` (symlinks are not followed)."""
    start = root / rel
    if start.is_symlink() or start.is_file():
        return [rel]
    out: list[str] = []
    stack = [rel]
    while stack:
        current = stack.pop()
        with os.scandir(root / current) as it:
            for entry in it:
                child = f"{current}/{entry.name}"
                if entry.is_symlink() or entry.is_file(follow_symlinks=False):
                    out.append(child)
                elif entry.is_dir(follow_symlinks=False):
                    stack.append(child)
    return out


def _entry(root: Path, rel: str) -> dict[str, Any]:
    path = root / rel
    if path.is_symlink():
        target = os.readlink(path)
        return {
            "sha256": hashlib.sha256(f"symlink:{target}".encode()).hexdigest(),
            "size": 0,
            "symlink": True,
        }
    sha, size = _hash_file(path)
    return {"sha256": sha, "size": size}


def _catalog_digest(root: Path, spec: FrozenSpec) -> dict[str, Any]:
    """Digest of the corpus' catalog rows (sorted by episode id) and of the column schema."""
    pc: Any = importlib.import_module("pyarrow.compute")  # no type stubs shipped
    pq: Any = importlib.import_module("pyarrow.parquet")

    assert spec.catalog is not None
    path = root / spec.catalog
    if not path.is_file():
        raise FrozenInputError(f"the catalog {spec.catalog} does not exist")
    table = pq.read_table(path)
    for column in ("run_id", "episode_id"):
        if column not in table.column_names:
            raise FrozenInputError(f"the catalog has no {column} column")
    rows = table.filter(pc.equal(table["run_id"], spec.corpus))
    rows = rows.take(pc.sort_indices(rows, sort_keys=[("episode_id", "ascending")]))
    schema = [[f.name, str(f.type)] for f in table.schema]
    digest = hashlib.sha256()
    digest.update(json.dumps(schema, separators=(",", ":")).encode())
    for name in table.column_names:
        digest.update(name.encode())
        digest.update(
            json.dumps(rows[name].to_pylist(), default=str, separators=(",", ":")).encode()
        )
    return {
        "corpus": spec.corpus,
        "n_rows": rows.num_rows,
        "schema": schema,
        "rows_sha256": digest.hexdigest(),
        "episode_ids": sorted(str(e) for e in rows["episode_id"].to_pylist()),
    }


def build_manifest(
    root: Path,
    spec: FrozenSpec,
    *,
    workers: int = 4,
    strict: bool = True,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """The manifest of the current tree. ``strict``: a missing frozen path or corpus episode
    directory is an error (snapshot); otherwise it simply contributes no file (check)."""
    rels: list[str] = []
    for rel in spec.paths:
        if not (root / rel).exists() and not (root / rel).is_symlink():
            if strict:
                raise FrozenInputError(f"frozen path {rel} does not exist")
            continue
        rels.extend(_walk(root, rel))
    catalog: dict[str, Any] | None = None
    if spec.catalog is not None and ((root / spec.catalog).is_file() or strict):
        catalog = _catalog_digest(root, spec)
        for ep in catalog["episode_ids"]:
            rel = f"{spec.episodes_dir}/{ep}"
            if not (root / rel).is_dir():
                if strict:
                    raise FrozenInputError(f"corpus episode directory {rel} does not exist")
                continue
            rels.extend(_walk(root, rel))
    unique = sorted(set(rels))
    files: dict[str, dict[str, Any]] = {}
    done = 0

    def entry_of(rel: str) -> dict[str, Any]:
        return _entry(root, rel)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rel, entry in zip(unique, pool.map(entry_of, unique), strict=True):
            files[rel] = entry
            done += 1
            if progress is not None and (done % 500 == 0 or done == len(unique)):
                progress(done, len(unique))
    return {
        "schema": SCHEMA,
        "corpus": spec.corpus,
        "paths": sorted(spec.paths),
        "n_files": len(files),
        "files": files,
        "catalog": None
        if catalog is None
        else {k: v for k, v in catalog.items() if k != "episode_ids"}
        | {"n_episode_dirs": len(catalog["episode_ids"])},
    }


def diff_manifests(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    """Human-readable differences: ``changed|added|removed: <path>`` (sorted)."""
    out: list[str] = []
    old_files, new_files = old["files"], new["files"]
    for rel in sorted(set(old_files) | set(new_files)):
        if rel not in new_files:
            out.append(f"removed: {rel}")
        elif rel not in old_files:
            out.append(f"added: {rel}")
        elif old_files[rel] != new_files[rel]:
            out.append(f"changed: {rel}")
    oc, nc = old.get("catalog"), new.get("catalog")
    if oc != nc:
        label = f"catalog:{old.get('corpus', '')}"
        if oc is None or nc is None:
            out.append(f"changed: {label} (catalog present in only one manifest)")
        else:
            what = [k for k in sorted(set(oc) | set(nc)) if oc.get(k) != nc.get(k)]
            out.append(f"changed: {label} ({', '.join(what)})")
    return out


# --------------------------------------------------------------------------------- commands
def _progress(label: str) -> Callable[[int, int], None]:
    t0 = time.perf_counter()

    def report(done: int, total: int) -> None:
        print(
            f"{label}: hashed {done}/{total} files ({time.perf_counter() - t0:.0f} s)",
            file=sys.stderr,
            flush=True,
        )

    return report


def _inside_frozen(root: Path, target: Path, spec: FrozenSpec) -> bool:
    resolved = target.resolve()
    frozen = [(root / p).resolve() for p in spec.paths]
    if spec.catalog is not None:
        frozen.append((root / spec.episodes_dir).resolve())
        frozen.append((root / spec.catalog).resolve())
    return any(resolved == f or f in resolved.parents for f in frozen)


def run_snapshot(
    root: Path, spec: FrozenSpec, manifest: Path, *, workers: int = 4, force: bool = False
) -> int:
    """Write the manifest; returns the exit code."""
    try:
        if _inside_frozen(root, manifest, spec):
            raise FrozenInputError("the manifest path lies inside a frozen path")
        if manifest.exists() and not force:
            raise FrozenInputError("the manifest exists; pass --force to replace it")
        doc = build_manifest(root, spec, workers=workers, progress=_progress("snapshot"))
    except (FrozenInputError, OSError) as exc:
        print(f"frozen_inputs: {exc}", file=sys.stderr)
        return 2
    manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest.with_name(f".{manifest.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, manifest)
    print(f"snapshot: {doc['n_files']} files; manifest {manifest.name}")
    return 0


def run_check(root: Path, spec: FrozenSpec, manifest: Path, *, workers: int = 4) -> int:
    """Compare the tree with the manifest; 0 identical, 1 differences, 2 error."""
    try:
        old = json.loads(manifest.read_text(encoding="utf-8"))
        if old.get("schema") != SCHEMA:
            raise FrozenInputError("the manifest has another schema")
        new = build_manifest(root, spec, workers=workers, strict=False, progress=_progress("check"))
    except (FrozenInputError, OSError, ValueError) as exc:
        print(f"frozen_inputs: {exc}", file=sys.stderr)
        return 2
    diffs = diff_manifests(old, new)
    if diffs:
        print("\n".join(diffs))
        print(f"frozen_inputs: {len(diffs)} difference(s): STOP the iteration", file=sys.stderr)
        return 1
    print(f"frozen_inputs: clean ({new['n_files']} files, catalog digest equal)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=("snapshot", "check"))
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--manifest", default=None, help=f"default: <root>/{DEFAULT_MANIFEST}")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--force", action="store_true", help="snapshot: replace an existing manifest"
    )
    args = parser.parse_args(argv)
    root = Path(args.root)
    manifest = Path(args.manifest) if args.manifest else root / DEFAULT_MANIFEST
    spec = default_spec()
    if args.command == "snapshot":
        return run_snapshot(root, spec, manifest, workers=args.workers, force=args.force)
    return run_check(root, spec, manifest, workers=args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
