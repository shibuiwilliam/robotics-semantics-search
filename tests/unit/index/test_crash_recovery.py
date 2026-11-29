"""kill -9 mid-write: the reopened index is all-old or all-new for the interrupted batch.

The write protocol is DuckDB commit (the commit point) -> tantivy commit -> generation sidecar ->
in-memory publish. A real child process SIGKILLs itself at each stage (a hook between the steps),
and a second test kills a feeding child at random moments. After the kill, reopening must give a
consistent index: DuckDB, tantivy and the in-memory projection agree, no torn batch.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from robosearch.index import local_backend
from robosearch.index._local.duck_store import DuckStore
from robosearch.index._local.tantivy_store import TantivyStore
from robosearch.index.local_backend import LocalBackendConfig, LocalIndexBackend
from robosearch.schemas import SegmentDocument
from tests.integration.contract_support import ALL_LEGS, make_doc, make_request
from tests.unit.index.crash_child import BATCH
from tests.unit.index.support import bm25, ids_of, open_index

ROOT = Path(__file__).resolve().parents[3]


def _spawn(index: Path, *args: str) -> subprocess.Popen[str]:
    env = {"HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}
    return subprocess.Popen(
        [sys.executable, "-m", "tests.unit.index.crash_child", str(index), *args],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def assert_consistent(backend: LocalIndexBackend) -> int:
    """Every store agrees on the document set; returns the document count."""
    n = backend.count()
    everything = ids_of(backend.recall(make_request("param_only", k=100_000)))
    assert len(everything) == len(set(everything)) == n
    assert len(backend.fetch(everything)) == n
    assert set(ids_of(backend.recall(bm25("beta", k=100_000)))) == set(everything)  # tantivy
    vec = backend.recall(make_request("ann_text:text_to_text_emb", k=100_000))
    assert set(ids_of(vec)) == set(everything)  # in-memory vectors (loaded from DuckDB)
    assert backend.manifest().segment_count == n
    return n


@pytest.mark.parametrize(
    ("stage", "expect_new"),
    [
        ("pre_commit", False),
        ("after_duckdb", True),
        ("after_tantivy", True),
        ("after_sidecar", True),
    ],
)
def test_sigkill_at_every_protocol_stage(tmp_path: Path, stage: str, expect_new: bool) -> None:
    index = tmp_path / "idx"
    child = _spawn(index, "stage", stage)
    out, err = child.communicate(timeout=120)
    assert child.returncode == -signal.SIGKILL, (out, err)
    assert "READY" in out and "SURVIVED" not in out
    with open_index(index, create=False) as backend:
        n = assert_consistent(backend)
        zorblax = set(ids_of(backend.recall(bm25("zorblax"))))
        docs = backend.fetch(
            [f"{x}" for x in ids_of(backend.recall(make_request("param_only", k=1000)))]
        )
        versions = {d.segment_id: d.auto_caption_en.startswith("zorblax") for d in docs}
        if expect_new:
            assert n == 75 and len(zorblax) == 50 and sum(versions.values()) == 50
        else:  # untouched by the interrupted batch: not a single document of it is visible
            assert n == 50 and zorblax == set() and not any(versions.values())
        # the index stays fully writable after recovery
        assert backend.feed(docs[:3]).n_docs == 3 and backend.count() == n


@pytest.mark.parametrize("seed", range(4))
def test_sigkill_at_random_moments_never_tears_a_batch(tmp_path: Path, seed: int) -> None:
    index = tmp_path / "idx"
    rng = np.random.default_rng(seed)
    child = _spawn(index, "loop")
    assert child.stdout is not None
    assert child.stdout.readline().strip() == "STARTED"
    time.sleep(float(rng.uniform(0.2, 1.6)))
    child.kill()
    child.communicate(timeout=60)
    assert child.returncode == -signal.SIGKILL
    with open_index(index, create=False) as backend:
        n = assert_consistent(backend)
        assert n % BATCH == 0, f"torn batch: {n} documents"
        batches = n // BATCH
        for i in range(batches + 2):  # the interrupted batch is absent or complete, never partial
            found = len(backend.recall(bm25(f"batchtag{i}")))
            assert found == (BATCH if i < batches else 0), (i, found)


# ----------------------------------------------------------------- crash during compaction at open
class _Killed(BaseException):
    """Stands in for a kill between two steps of the open-time compaction."""


COMPACT_CONFIG = LocalBackendConfig(compact_min_dead_rows=1, compact_dead_fraction=0.2)


def _compactable_index(path: Path) -> list[SegmentDocument]:
    docs = [make_doc(i, overrides={"auto_caption_en": f"w{i} common"}) for i in range(10)]
    with open_index(path, config=COMPACT_CONFIG) as backend:
        backend.feed(docs)
        backend.delete([d.segment_id for d in docs[:6]])  # 6 dead rows >= both thresholds
    return docs


def _all_legs(backend: LocalIndexBackend) -> dict[str, list[tuple[str, float]]]:
    out = {
        leg: [(h.segment_id, h.score) for h in backend.recall(make_request(leg, k=100))]
        for leg in ALL_LEGS
    }
    out["common"] = [(h.segment_id, h.score) for h in backend.recall(bm25("common"))]
    return out


@pytest.mark.parametrize("crash_in", ["before_rebuild", "during_rebuild", "during_compact"])
def test_crash_after_compaction_but_before_tantivy_is_rebuilt_leaves_the_same_recall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash_in: str
) -> None:
    """``duck.compact`` renumbers the ordinals; a kill before tantivy is rebuilt must not leave a
    tantivy index of the OLD ordinals that the reopened backend trusts (generation bump)."""
    docs = _compactable_index(tmp_path / "victim")
    _compactable_index(tmp_path / "twin")
    with open_index(tmp_path / "twin", create=False, config=COMPACT_CONFIG) as twin:
        want = _all_legs(twin)
        assert len(want["common"]) == 4

    def kill(*_args: object, **_kwargs: object) -> None:
        raise _Killed

    with monkeypatch.context() as patch:
        if crash_in == "before_rebuild":
            patch.setattr(local_backend, "_rebuild_tantivy", kill)
        elif crash_in == "during_rebuild":
            patch.setattr(TantivyStore, "add_batch", kill)
        else:
            patch.setattr(DuckStore, "compact", kill)
        with pytest.raises(_Killed):
            open_index(tmp_path / "victim", create=False, config=COMPACT_CONFIG)
    with open_index(tmp_path / "victim", create=False, config=COMPACT_CONFIG) as victim:
        assert _all_legs(victim) == want
        assert {d.segment_id for d in victim.fetch([d.segment_id for d in docs])} == {
            d.segment_id for d in docs[6:]
        }
        assert victim.feed(docs[:2]).n_docs == 2 and victim.count() == 6  # still writable
