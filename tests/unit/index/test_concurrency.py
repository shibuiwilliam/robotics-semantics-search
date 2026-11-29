"""Single-writer lock and concurrent readers against one writer (ADR-0002 decision 6)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

from tests.integration.contract_support import make_doc, make_request
from tests.unit.index.support import bm25, docs_n, ids_of, open_index

ROOT = Path(__file__).resolve().parents[3]

_OPEN_AGAIN = """
import sys
from pathlib import Path
from robosearch.index.local_backend import IndexLockedError, make_local_backend
from robosearch.schemas import uri_from_local_path
from tests.integration.contract_support import base_manifest
try:
    make_local_backend(uri_from_local_path(Path(sys.argv[1])), base_manifest(), create=False)
except IndexLockedError as exc:
    print("LOCKED", exc)
    sys.exit(3)
sys.exit(0)
"""


def test_second_writer_in_another_process_fails_fast(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    env = {"HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}

    def second() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", _OPEN_AGAIN, str(index)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
        )  # fmt: skip

    with open_index(index) as backend:
        backend.feed(docs_n(3))
        started = time.perf_counter()
        blocked = second()
        assert blocked.returncode == 3 and "single writer" in blocked.stdout, blocked
        assert time.perf_counter() - started < 30  # fails fast: no waiting on the lock
        assert backend.count() == 3
    assert second().returncode == 0  # released on close


def test_replaced_documents_never_disappear_for_concurrent_readers(tmp_path: Path) -> None:
    """Every reader sees all n documents at every instant, whatever the writer is doing."""
    n = 12
    versions = [
        [make_doc(i, overrides={"auto_caption_en": f"{w} beta gamma"}) for i in range(n)]
        for w in ("zorblax", "quuxtor")
    ]
    failures: list[str] = []
    stop = threading.Event()
    reads = [0]
    with open_index(tmp_path / "idx") as backend:
        backend.feed(versions[0])
        ids = [d.segment_id for d in versions[0]]

        def reader() -> None:
            while not stop.is_set():
                try:
                    got_param = ids_of(backend.recall(make_request("param_only")))
                    got_lex = ids_of(backend.recall(bm25("beta")))
                    fetched = backend.fetch(ids)
                    got_vec = ids_of(backend.recall(make_request("ann_text:text_to_text_emb")))
                    for name, got in (("param", got_param), ("bm25f", got_lex), ("ann", got_vec)):
                        if sorted(got) != sorted(ids):
                            failures.append(f"{name}: {len(got)} of {n} documents")
                    if len(fetched) != n:
                        failures.append(f"fetch: {len(fetched)} of {n}")
                    reads[0] += 1
                except BaseException as exc:
                    failures.append(repr(exc))
                time.sleep(0.001)

        threads = [threading.Thread(target=reader) for _ in range(4)]
        for t in threads:
            t.start()
        try:
            for i in range(60):
                backend.feed(versions[i % 2])
        finally:
            stop.set()
            for t in threads:
                t.join(timeout=60)
        assert not failures, failures[:3]
        assert reads[0] >= 20
        assert backend.count() == n


def test_deletes_and_feeds_concurrent_with_readers_stay_consistent(tmp_path: Path) -> None:
    failures: list[str] = []
    stop = threading.Event()
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs_n(40))

        def reader() -> None:
            while not stop.is_set():
                try:
                    hits = ids_of(backend.recall(make_request("param_only")))
                    if len(hits) != len(set(hits)):
                        failures.append("duplicate ids")
                    backend.fetch(hits[:20])  # unknown ids are simply omitted
                    backend.recall(bm25("beta"))
                except BaseException as exc:
                    failures.append(repr(exc))
                time.sleep(0.001)

        threads = [threading.Thread(target=reader) for _ in range(3)]
        for t in threads:
            t.start()
        try:
            for i in range(25):
                backend.delete([make_doc(j).segment_id for j in range(i, i + 3)])
                backend.feed(docs_n(3, offset=100 + 3 * i))
        finally:
            stop.set()
            for t in threads:
                t.join(timeout=60)
        assert not failures, failures[:3]
        assert backend.count() == 40 - len({j for i in range(25) for j in range(i, i + 3)}) + 75
