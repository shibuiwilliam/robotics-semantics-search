"""The collection loop with the REAL reranker + logger: logging, resume, crashes, errors (P3-16)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._collect.frames import build_training_sets
from robosearch.ltr._collect.journal import (
    JOURNAL_FILE,
    RUN_FILE,
    Journal,
    JournalEntry,
    RunDescriptor,
    RunMismatchError,
    check_or_write_descriptor,
)
from robosearch.ltr._collect.run import (
    CollectError,
    CollectReport,
    collect,
    finished_queries,
    logged_row_counts,
)
from robosearch.ltr._collect.tier1 import Tier1Dir
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr.feature_logger import ReadStats, iter_training_frames, read_feature_logs
from robosearch.schemas import RankingProfile

from .test_collect_support import (
    Crash,
    FakeStack,
    FlakyJournal,
    descriptor,
    make_stack,
    make_tier1,
    planner,
)

P = RankingProfile


def _run(
    stack: FakeStack, tier1: Tier1Dir, queries: Sequence[LabeledQuery], **kw: Any
) -> CollectReport:
    return collect(
        queries,
        orchestrator=stack.orchestrator,
        reranker=stack.reranker,
        logger=stack.logger,
        plan_of=planner(stack),
        root=stack.log_root,
        descriptor=descriptor(tier1),
        **kw,
    )


def test_every_query_is_logged_with_all_fused_candidates_in_rrf_order(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    stack = make_stack(tier1, table, tmp_path / "logs", n_candidates=30)
    queries = list(tier1.qrels.queries)
    report = _run(stack, tier1, queries)
    stack.close_logging()
    assert (report.n_selected, report.n_run, report.n_ok, report.n_error) == (
        len(queries), len(queries), len(queries), 0,
    )  # fmt: skip
    frames = {f.query_id: f for f in iter_training_frames(stack.log_root)}
    assert set(frames) == {q.query_id for q in queries}
    for q in queries:
        f = frames[q.query_id]
        assert len(f.candidate_ids) == 30  # ALL fused candidates, nothing widened or cut
        assert f.ranking_profile == q.profile.value  # the profile was forced
        assert f.model_version is None  # log-only: the RRF order is served
        assert f.rank_pre_postprocess.tolist() == list(range(1, 31))
        assert int((f.rank_displayed > 0).sum()) == 5  # finalize wrote the displayed ranks
    assert stack.logger.stats.dropped == 0 and stack.logger.stats.errors == 0
    assert logged_row_counts(stack.log_root) == {q.query_id: 30 for q in queries}


def test_journal_records_route_and_counts(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    stack = make_stack(tier1, table, tmp_path / "logs")
    _run(stack, tier1, list(tier1.qrels.queries))
    stack.close_logging()
    entries = Journal(stack.log_root).read()
    assert len(entries) == len(tier1.qrels.queries)
    assert {e.status for e in entries.values()} == {"ok"}
    assert {e.route for e in entries.values()} == {"text", "waveform", "structured"}
    assert all(e.n_candidates == 30 for e in entries.values())


def test_resume_skips_finished_queries_and_writes_no_duplicate_rows(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)
    root = tmp_path / "logs"
    crashing = make_stack(tier1, table, root, crash_at=6)
    with pytest.raises(Crash):
        _run(crashing, tier1, queries)
    # the process "died": nothing was closed gracefully
    done = finished_queries(root, Journal(root))
    assert done == {q.query_id for q in queries[:5]}  # all before the crash, nothing else

    resumed = make_stack(tier1, table, root)
    report = _run(resumed, tier1, queries)
    resumed.close_logging()
    ran = [c["query_id"] for c in resumed.orchestrator.calls]
    assert ran == [q.query_id for q in queries[5:]]  # only the unfinished ones ran again
    assert (report.n_resumed, report.n_run, report.n_ok) == (5, len(queries) - 5, len(queries) - 5)
    assert report.resumed_log_root
    stats = ReadStats()
    rows = read_feature_logs(root, stats=stats)
    assert stats.duplicates == 0 and len(rows) == 30 * len(queries)
    assert len({(r.query_id, r.candidate_id) for r in rows}) == len(rows)


def test_crash_between_flush_and_journal_reruns_that_query_without_duplicates(
    tmp_path: Path,
) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)[:6]
    root = tmp_path / "logs"
    first = make_stack(tier1, table, root)
    with pytest.raises(Crash):  # query 4's rows are flushed, its journal line is not
        _run(first, tier1, queries, journal=FlakyJournal(root, crash_on_append=4))
    assert finished_queries(root, Journal(root)) == {q.query_id for q in queries[:3]}

    second = make_stack(tier1, table, root)
    _run(second, tier1, queries)
    second.close_logging()
    assert [c["query_id"] for c in second.orchestrator.calls] == [q.query_id for q in queries[3:]]
    frames = list(iter_training_frames(root, stats=(stats := ReadStats())))
    assert stats.duplicates == 30  # the re-logged query is collapsed by the readers ...
    assert sorted(f.query_id for f in frames) == sorted(q.query_id for q in queries)
    built = build_training_sets(frames, tier1.qrels)  # ... so the training rows are unique
    n_rows = sum(ts.n_rows for ts in built.sets.values())
    assert n_rows == sum(len(j.kept) for j in built.joined.values())


def test_a_rerun_of_a_finished_run_executes_nothing(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)
    root = tmp_path / "logs"
    a = make_stack(tier1, table, root)
    _run(a, tier1, queries)
    a.close_logging()
    b = make_stack(tier1, table, root)
    report = _run(b, tier1, queries)
    b.close_logging()
    assert b.orchestrator.calls == [] and report.n_run == 0 and report.n_resumed == len(queries)
    assert len(read_feature_logs(root)) == 30 * len(queries)


def test_a_failing_query_is_journaled_as_error_and_retried_on_resume(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)[:5]
    root = tmp_path / "logs"
    bad = queries[2].query_id
    a = make_stack(tier1, table, root, fail_ids={bad})
    report = _run(a, tier1, queries)
    a.close_logging()
    assert report.n_error == 1 and report.n_ok == 4 and bad in report.errors
    assert "boom" in report.errors[bad]
    assert bad not in finished_queries(root, Journal(root))
    b = make_stack(tier1, table, root)
    report2 = _run(b, tier1, queries)
    b.close_logging()
    assert [c["query_id"] for c in b.orchestrator.calls] == [bad]
    assert report2.n_ok == 1 and report2.n_error == 0
    assert Journal(root).read()[bad].status == "ok"


def test_error_messages_never_leak_foreign_paths_or_secrets_into_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)[:2]
    root = tmp_path / "logs"
    stack = make_stack(tier1, table, root)

    def leaky(*_a: Any, **_k: Any) -> Any:
        raise ValueError(
            "cannot open /srv/data/lake/secret_dir/x.zarr and /Volumes/disk2/idx/y with "
            "api_key=sk-LEAK123 token: abcdef"
        )

    monkeypatch.setattr(stack.orchestrator, "search", leaky)
    report = _run(stack, tier1, queries)
    stack.close_logging()
    assert report.n_error == 2
    blob = (root / JOURNAL_FILE).read_text(encoding="utf-8") + repr(report.errors)
    for leak in ("/srv/data", "/Volumes/disk2", "sk-LEAK123", "abcdef", "secret_dir"):
        assert leak not in blob, leak
    assert "<path>" in blob and "<redacted>" in blob


def test_a_corrupt_or_empty_run_descriptor_is_a_run_mismatch_with_a_clear_message(
    tmp_path: Path,
) -> None:
    tier1, _ = make_tier1(tmp_path / "labels")
    desc = descriptor(tier1)
    root = tmp_path / "logs"
    assert check_or_write_descriptor(root, desc) is False
    assert check_or_write_descriptor(root, desc) is True
    path = root / RUN_FILE
    assert path.is_file()
    assert not [p for p in root.iterdir() if p.name.endswith((".tmp", ".logtmp"))]
    for bad in ("", "{not json", "[1, 2]", "null"):
        path.write_text(bad, encoding="utf-8")
        with pytest.raises(RunMismatchError, match="corrupt or empty"):
            check_or_write_descriptor(root, desc)
    path.write_bytes(b"\xff\xfe\x00")  # not UTF-8
    with pytest.raises(RunMismatchError, match="corrupt or empty"):
        check_or_write_descriptor(root, desc)


def test_the_descriptor_is_written_through_the_fsynced_atomic_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.ltr._collect import journal as journal_mod

    tier1, _ = make_tier1(tmp_path / "labels")
    seen: list[Path] = []
    real = journal_mod.atomic_write

    def spy(final: Path, write: Any) -> None:
        seen.append(final)
        real(final, write)

    monkeypatch.setattr(journal_mod, "atomic_write", spy)
    root = tmp_path / "logs"
    check_or_write_descriptor(root, descriptor(tier1))
    assert seen == [root / journal_mod.RUN_FILE]


def test_a_query_without_candidates_is_empty_and_not_retried(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)[:4]
    root = tmp_path / "logs"
    nothing = queries[1].query_id
    a = make_stack(tier1, table, root, empty_ids={nothing})
    report = _run(a, tier1, queries)
    a.close_logging()
    assert report.n_empty == 1 and report.n_ok == 3
    b = make_stack(tier1, table, root)
    _run(b, tier1, queries)
    b.close_logging()
    assert b.orchestrator.calls == []


def test_checkpointing_batches_the_journal(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)[:7]
    root = tmp_path / "logs"
    stack = make_stack(tier1, table, root, crash_at=7)
    with pytest.raises(Crash):
        _run(stack, tier1, queries, checkpoint_every=3)
    # queries 1-6 were run before the crash; two full batches of 3 are durable
    assert len(finished_queries(root, Journal(root))) == 6


def test_resume_refuses_a_log_root_of_another_run(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    root = tmp_path / "logs"
    stack = make_stack(tier1, table, root)
    _run(stack, tier1, list(tier1.qrels.queries)[:2])
    stack.close_logging()
    other = RunDescriptor("t", "synthetic", "other-version", "0" * 64, "x", "y")
    with pytest.raises(RunMismatchError):
        check_or_write_descriptor(root, other)
    with pytest.raises(RunMismatchError):
        collect(
            list(tier1.qrels.queries)[:2],
            orchestrator=stack.orchestrator,
            reranker=stack.reranker,
            logger=stack.logger,
            plan_of=planner(stack),
            root=root,
            descriptor=other,
        )


def test_a_torn_journal_line_is_ignored_and_does_not_corrupt_the_next_batch(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)[:4]
    root = tmp_path / "logs"
    a = make_stack(tier1, table, root)
    _run(a, tier1, queries[:2])
    a.close_logging()
    with (root / JOURNAL_FILE).open("ab") as handle:
        handle.write(b'{"query_id":"torn","stat')  # crash mid-write
    b = make_stack(tier1, table, root)
    _run(b, tier1, queries)
    b.close_logging()
    entries = Journal(root).read()
    assert set(entries) == {q.query_id for q in queries}  # torn line skipped, later lines intact
    assert [c["query_id"] for c in b.orchestrator.calls] == [q.query_id for q in queries[2:]]


def test_duplicate_query_ids_are_rejected(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    stack = make_stack(tier1, table, tmp_path / "logs")
    q = next(iter(tier1.qrels.queries))
    with pytest.raises(ValueError, match="duplicate"):
        _run(stack, tier1, [q, q])
    stack.close()


def test_a_dead_logger_never_produces_ok_journal_entries(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    stack = make_stack(tier1, table, tmp_path / "logs")
    stack.logger.close()  # a closed logger drops every row
    report = _run(stack, tier1, list(tier1.qrels.queries)[:2])
    assert (report.n_ok, report.n_error) == (0, 2)
    assert {e.status for e in Journal(stack.log_root).read().values()} == {"error"}
    assert finished_queries(stack.log_root, Journal(stack.log_root)) == set()
    stack.reranker.close()


def test_collect_error_is_raised_when_the_flush_times_out(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    stack = make_stack(tier1, table, tmp_path / "logs")

    class Stuck:
        """Delegates to the real logger but never confirms a flush."""

        def __init__(self, inner: object) -> None:
            self.inner = inner

        def flush(self, timeout: float | None = None) -> bool:
            return False

        def __getattr__(self, name: str) -> object:
            return getattr(self.inner, name)

    with pytest.raises(CollectError):
        collect(
            list(tier1.qrels.queries)[:1],
            orchestrator=stack.orchestrator,
            reranker=stack.reranker,
            logger=Stuck(stack.logger),  # type: ignore[arg-type]
            plan_of=planner(stack),
            root=stack.log_root,
            descriptor=descriptor(tier1),
        )
    assert Journal(stack.log_root).read() == {}  # nothing was journaled as done
    stack.close()


def test_an_ok_journal_line_without_its_rows_is_not_finished(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)[:4]
    root = tmp_path / "logs"
    a = make_stack(tier1, table, root)
    _run(a, tier1, queries)
    a.close_logging()
    liar = queries[1]
    Journal(root).append(
        [JournalEntry(liar.query_id, "ok", liar.profile.value, "text", n_candidates=31)]
    )  # claims one more row than the log holds (a partition was lost)
    assert finished_queries(root, Journal(root)) == {q.query_id for q in queries} - {liar.query_id}


def test_an_unsearchable_query_is_skipped_deterministically_and_never_retried(
    tmp_path: Path,
) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    queries = list(tier1.qrels.queries)
    wave_only = [q for q in queries if q.kind == "waveform"]
    assert wave_only
    root = tmp_path / "logs"
    a = make_stack(tier1, table, root)
    a.wave_rows = 5  # below the DTW minimum: a waveform-only query has nothing to search with
    report = _run(a, tier1, queries)
    a.close_logging()
    assert report.n_skipped == len(wave_only) and report.n_error == 0
    assert report.n_ok == len(queries) - len(wave_only)
    entry = Journal(root).read()[wave_only[0].query_id]
    assert entry.status == "skipped" and "neither text nor" in (entry.error or "")
    b = make_stack(tier1, table, root)
    again = _run(b, tier1, queries)
    b.close_logging()
    assert b.orchestrator.calls == [] and again.n_run == 0
