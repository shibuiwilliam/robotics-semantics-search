"""Tier 2 judgment cache: schema, partitioning, crash safety, torn lines, concurrency."""

from __future__ import annotations

import json
import multiprocessing
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.ltr._labels import judge_cache
from robosearch.ltr._labels.judge_cache import (
    JudgeIdentity,
    Judgment,
    JudgmentCache,
)
from robosearch.schemas.feature_log import query_hash_of
from tests.unit.ltr.test_judge_support import judgments_file

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
QH = query_hash_of("some query")


def identity(
    *,
    model: str = "m",
    revision: str | None = "r1",
    prompt_version: str = "pv1",
    options_hash: str = "00000000",
) -> JudgeIdentity:
    return JudgeIdentity(
        provider="mock",
        model=model,
        revision=revision,
        prompt_version=prompt_version,
        options_hash=options_hash,
    )


def ok(
    seg: str,
    grade: int = 2,
    *,
    ident: JudgeIdentity | None = None,
    qh: str = QH,
    rationale: str = "because",
) -> Judgment:
    return Judgment.ok(
        query_hash=qh,
        segment_id=seg,
        grade=grade,
        rationale=rationale,
        identity=ident or identity(),
        timestamp=NOW,
        stratum="top",
    )


def failed(seg: str, *, ident: JudgeIdentity | None = None) -> Judgment:
    return Judgment.failed(
        query_hash=QH,
        segment_id=seg,
        error="StructuredOutputError: bad json",
        attempts=3,
        identity=ident or identity(),
        timestamp=NOW,
    )


# ----------------------------------------------------------------------------- schema
def test_judgment_grade_bounds_are_enforced_not_clamped() -> None:
    for grade in (-1, 5, 99):
        with pytest.raises(ValidationError):
            ok("s", grade)
    for grade in range(5):
        assert ok("s", grade).grade == grade
    with pytest.raises(ValidationError):
        Judgment.model_validate({**ok("s").model_dump(mode="json"), "grade": 2.5})
    with pytest.raises(ValidationError):
        Judgment.model_validate({**ok("s").model_dump(mode="json"), "grade": True})


def test_failed_judgment_has_no_grade_and_ok_requires_one() -> None:
    f = failed("s")
    assert f.status == "failed" and f.grade is None and f.error
    base = ok("s").model_dump(mode="json")
    with pytest.raises(ValidationError):
        Judgment.model_validate({**base, "grade": None})  # ok without grade
    with pytest.raises(ValidationError):
        Judgment.model_validate({**f.model_dump(mode="json"), "grade": 3})  # failed with grade
    with pytest.raises(ValidationError):
        Judgment.model_validate({**base, "extra_field": 1})
    with pytest.raises(ValidationError):
        Judgment.model_validate({**base, "query_hash": "not-a-hash"})


def test_judgment_carries_identity_and_strata() -> None:
    j = ok("seg-1", 3, ident=identity(model="mm", revision="rr", prompt_version="pp"))
    assert (j.judge_model, j.judge_revision, j.prompt_version) == ("mm", "rr", "pp")
    assert j.stratum == "top" and j.timestamp == NOW


# ----------------------------------------------------------------------------- partitions
def test_partition_names_differ_for_model_revision_prompt_and_options(tmp_path: Path) -> None:
    names = {
        identity().partition_name(),
        identity(model="other").partition_name(),
        identity(revision="r2").partition_name(),
        identity(revision=None).partition_name(),
        identity(prompt_version="pv2").partition_name(),
        identity(options_hash="deadbeef").partition_name(),
    }
    assert len(names) == 6
    for name in names:
        assert "/" not in name and ".." not in name and len(name) < 200
    weird = identity(model="org/model:with spaces/../x").partition_name()
    assert "/" not in weird and ".." not in weird


def test_partition_isolation_on_disk(tmp_path: Path) -> None:
    a = JudgmentCache(tmp_path, identity())
    b = JudgmentCache(tmp_path, identity(prompt_version="pv2"))
    c = JudgmentCache(tmp_path, identity(model="other"))
    a.append([ok("s1", 1)])
    for other in (b, c):
        other.refresh()
        assert other.get(QH, "s1") is None
    assert a.partition_dir != b.partition_dir != c.partition_dir
    assert a.get(QH, "s1") is not None
    assert a.path.parent == tmp_path / identity().partition_name()


def test_foreign_partition_lines_are_ignored_and_reported(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1", 1)])
    foreign = ok("s2", 4, ident=identity(prompt_version="pv-other"))
    with cache.path.open("ab") as fh:
        fh.write((foreign.model_dump_json() + "\n").encode())
    report = cache.refresh()
    assert cache.get(QH, "s2") is None
    assert report.n_foreign == 1 and report.n_valid == 1


# ----------------------------------------------------------------------------- append / read
def test_roundtrip_and_reopen(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1", 1), ok("s2", 4)])
    again = JudgmentCache(tmp_path, identity())
    report = again.refresh()
    assert report.n_valid == 2 and report.n_corrupt == 0 and not report.torn_tail
    assert again.get(QH, "s2") is not None and again.get(QH, "s2").grade == 4  # type: ignore[union-attr]
    assert len(again) == 2
    assert (QH, "s1") in again


def test_failed_never_replaces_ok_but_ok_replaces_failed(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([failed("s1")])
    assert cache.get(QH, "s1").status == "failed"  # type: ignore[union-attr]
    cache.append([ok("s1", 3)])
    assert cache.get(QH, "s1").grade == 3  # type: ignore[union-attr]
    cache.append([failed("s1")])
    assert cache.get(QH, "s1").grade == 3  # type: ignore[union-attr]
    fresh = JudgmentCache(tmp_path, identity())
    fresh.refresh()
    assert fresh.get(QH, "s1").grade == 3  # type: ignore[union-attr]


def test_last_ok_wins(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1", 1)])
    cache.append([ok("s1", 4)])
    assert cache.get(QH, "s1").grade == 4  # type: ignore[union-attr]


def test_append_rejects_judgment_of_another_partition(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    with pytest.raises(ValueError, match="partition"):
        cache.append([ok("s1", ident=identity(prompt_version="pv-other"))])
    assert not cache.path.exists()


def test_torn_final_line_is_skipped_and_reported(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1", 1), ok("s2", 2)])
    with cache.path.open("ab") as fh:
        fh.write(b'{"query_hash": "' + QH.encode()[:10])  # crash mid-write, no newline
    fresh = JudgmentCache(tmp_path, identity())
    report = fresh.refresh()
    assert report.torn_tail is True
    assert report.n_valid == 2 and report.n_corrupt == 0
    assert fresh.get(QH, "s1") is not None and fresh.get(QH, "s2") is not None


def test_append_after_torn_tail_does_not_corrupt_the_new_record(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1", 1)])
    with cache.path.open("ab") as fh:
        fh.write(b'{"query_hash": "abc')
    cache.append([ok("s2", 3)])
    fresh = JudgmentCache(tmp_path, identity())
    report = fresh.refresh()
    assert fresh.get(QH, "s2").grade == 3  # type: ignore[union-attr]
    assert fresh.get(QH, "s1") is not None
    assert report.n_corrupt == 1  # the torn fragment now sits in the middle and is only counted
    assert report.torn_tail is False


def test_corrupt_middle_lines_skipped(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1", 1)])
    with cache.path.open("ab") as fh:
        fh.write(b"not json at all\n")
        fh.write(b'{"query_hash": "x"}\n')  # valid JSON, invalid schema
        fh.write(b"\n")  # blank lines are ignored silently
    cache.append([ok("s2", 2)])
    fresh = JudgmentCache(tmp_path, identity())
    report = fresh.refresh()
    assert report.n_valid == 2 and report.n_corrupt == 2


def test_complete_last_line_without_newline_is_accepted(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.path.parent.mkdir(parents=True)
    cache.path.write_bytes(ok("s1", 2).model_dump_json().encode())
    report = cache.refresh()
    assert report.n_valid == 1 and report.torn_tail is False
    assert cache.get(QH, "s1") is not None


def test_file_format_is_one_json_object_per_line(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1", 1), ok("s2", 2)])
    raw = judgments_file(tmp_path).read_bytes()
    assert raw.endswith(b"\n")
    lines = raw.splitlines()
    assert len(lines) == 2
    for line in lines:
        obj = json.loads(line)
        assert obj["prompt_version"] == "pv1" and "grade" in obj and "query_hash" in obj


# ----------------------------------------------------------------------------- durability
def test_append_fsyncs_each_batch_and_takes_the_file_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        synced.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(judge_cache.os, "fsync", spy_fsync)

    acquired: list[str] = []
    real_lock = judge_cache.FileLock

    class SpyLock(real_lock):  # type: ignore[misc, valid-type]
        def acquire(self, *args: Any, **kwargs: Any) -> Any:
            acquired.append(str(self.lock_file))
            return super().acquire(*args, **kwargs)

    monkeypatch.setattr(judge_cache, "FileLock", SpyLock)
    cache = JudgmentCache(tmp_path, identity())
    cache.append([ok("s1"), ok("s2")])
    assert len(synced) >= 1, "the batch must be fsynced before append() returns"
    assert len(acquired) == 1
    before = len(synced)
    cache.append([ok("s3")])
    assert len(synced) > before and len(acquired) == 2


def test_empty_append_is_a_noop(tmp_path: Path) -> None:
    cache = JudgmentCache(tmp_path, identity())
    cache.append([])
    assert not cache.path.exists()


# ----------------------------------------------------------------------------- concurrency
def test_concurrent_thread_writers_do_not_corrupt_the_file(tmp_path: Path) -> None:
    n_threads, per_thread = 4, 25
    big = "x" * 20_000  # larger than any stdio buffer: interleaving would show immediately
    caches = [JudgmentCache(tmp_path, identity()) for _ in range(n_threads)]  # separate objects
    barrier = threading.Barrier(n_threads)

    def work(t: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            caches[t].append([ok(f"t{t}-s{i}", (t + i) % 5, rationale=big)])

    threads = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    fresh = JudgmentCache(tmp_path, identity())
    report = fresh.refresh()
    assert report.n_corrupt == 0 and not report.torn_tail
    assert report.n_valid == n_threads * per_thread
    for t in range(n_threads):
        for i in range(per_thread):
            got = fresh.get(QH, f"t{t}-s{i}")
            assert got is not None and got.grade == (t + i) % 5 and got.rationale == big


def _proc_writer(root: str, tag: int, n: int) -> None:
    cache = JudgmentCache(Path(root), identity())
    for i in range(n):
        cache.append([ok(f"p{tag}-s{i}", tag % 5, rationale="y" * 5000)])


def test_two_processes_append_safely(tmp_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_proc_writer, args=(str(tmp_path), tag, 15)) for tag in (1, 2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=120)
        assert p.exitcode == 0
    fresh = JudgmentCache(tmp_path, identity())
    report = fresh.refresh()
    assert report.n_corrupt == 0 and report.n_valid == 30 and not report.torn_tail


def test_refresh_sees_appends_of_other_cache_objects(tmp_path: Path) -> None:
    a = JudgmentCache(tmp_path, identity())
    b = JudgmentCache(tmp_path, identity())
    a.append([ok("s1", 1)])
    assert b.get(QH, "s1") is None
    b.refresh()
    assert b.get(QH, "s1") is not None
