"""The dev ledger: append-only JSONL, a record before every val evaluation, one ja-confirm."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from robosearch.ltr._dev.guards import DevInputError
from robosearch.ltr._dev.ledger import LEDGER_FILE, DevLedger

pytestmark = pytest.mark.unit
DETAILS = {"version": "v", "index_name": "bench-medium-i2", "candidates": {"J1": "ab" * 32}}


def _lines(directory: Path) -> list[dict[str, object]]:
    text = (directory / LEDGER_FILE).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_an_empty_ledger_counts_zero(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    assert ledger.val_evaluations() == 0
    assert ledger.summary()["val_evaluations"] == 0
    assert not (tmp_path / LEDGER_FILE).exists()  # reading creates nothing


def test_begin_appends_a_start_record_with_the_inputs_and_a_timestamp(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    ticket = ledger.begin("criteria", DETAILS)
    (rec,) = _lines(tmp_path)
    assert rec["event"] == "start" and rec["kind"] == "criteria" and rec["fold"] == "val"
    assert rec["seq"] == 1 and ticket.seq == 1
    assert rec["details"] == DETAILS
    assert isinstance(rec["at"], str) and rec["at"].endswith("Z")
    assert ledger.val_evaluations() == 1


def test_finish_and_defect_records_are_appended_never_rewritten(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    t1 = ledger.begin("criteria", DETAILS)
    before = (tmp_path / LEDGER_FILE).read_bytes()
    ledger.finish(t1, status="ok", digest="d" * 64)
    after = (tmp_path / LEDGER_FILE).read_bytes()
    assert after.startswith(before) and len(after) > len(before)  # a pure append
    t2 = ledger.begin("breakdown", DETAILS)
    ledger.finish(t2, status="failed", digest=None)
    assert after == (tmp_path / LEDGER_FILE).read_bytes()[: len(after)]
    recs = _lines(tmp_path)
    assert [r["seq"] for r in recs] == [1, 2, 3, 4]
    assert ledger.val_evaluations() == 2  # a failed evaluation still counts
    assert ledger.summary()["failed"] == 1
    assert ledger.summary()["by_kind"] == {"breakdown": 1, "criteria": 1}


def test_a_second_ja_confirm_is_refused_even_after_a_failed_first(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    t = ledger.begin("ja-confirm", DETAILS)
    ledger.finish(t, status="failed", digest=None)
    size = (tmp_path / LEDGER_FILE).stat().st_size
    with pytest.raises(DevInputError, match="ja-confirm"):
        ledger.begin("ja-confirm", DETAILS)
    assert (tmp_path / LEDGER_FILE).stat().st_size == size  # the refusal wrote nothing
    # a fresh DevLedger object over the same directory sees the same history
    with pytest.raises(DevInputError, match="ja-confirm"):
        DevLedger(tmp_path).begin("ja-confirm", DETAILS)


def test_a_recorded_defect_releases_exactly_one_further_ja_confirm(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    ledger.finish(ledger.begin("ja-confirm", DETAILS), status="failed", digest=None)
    with pytest.raises(DevInputError):
        ledger.begin("ja-confirm", DETAILS)
    ledger.record_defect("ja-confirm", "the report writer crashed before the digest")
    ledger.begin("ja-confirm", DETAILS)
    with pytest.raises(DevInputError):
        ledger.begin("ja-confirm", DETAILS)
    assert ledger.summary()["defects"] == 1


def test_other_kinds_may_repeat_and_all_are_counted(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    for _ in range(3):
        ledger.finish(ledger.begin("criteria", DETAILS), status="ok", digest="a" * 64)
    assert ledger.val_evaluations() == 3


def test_an_unknown_kind_is_refused_and_a_corrupt_ledger_fails_closed(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    with pytest.raises(DevInputError, match="kind"):
        ledger.begin("ja-select", DETAILS)  # train fold: never a val evaluation
    (tmp_path / LEDGER_FILE).write_text("{not json\n", encoding="utf-8")
    with pytest.raises(DevInputError, match="ledger"):
        DevLedger(tmp_path).val_evaluations()
    with pytest.raises(DevInputError, match="ledger"):
        DevLedger(tmp_path).begin("criteria", DETAILS)


def test_augment_adopt_is_decided_once_and_a_rerun_needs_a_recorded_defect(tmp_path: Path) -> None:
    ledger = DevLedger(tmp_path)
    ledger.finish(ledger.begin("augment-adopt", DETAILS), status="ok", digest="a" * 64)
    size = (tmp_path / LEDGER_FILE).stat().st_size
    with pytest.raises(DevInputError, match="augment-adopt"):
        ledger.begin("augment-adopt", DETAILS)
    assert (tmp_path / LEDGER_FILE).stat().st_size == size
    ledger.record_defect("augment-adopt", "the report writer crashed")
    ledger.begin("augment-adopt", DETAILS)
    with pytest.raises(DevInputError, match="augment-adopt"):
        ledger.begin("augment-adopt", DETAILS)


# ------------------------------------------------- RV-5 F2 finding 2: the count cannot be reset
def _reports_with_ledger(data_dir: Path, name: str = "p4-iter2", n: int = 2) -> Path:
    directory = data_dir / "reports" / name
    ledger = DevLedger(directory)
    for _ in range(n):
        ledger.finish(ledger.begin("criteria", DETAILS), status="ok", digest="a" * 64)
    return directory


def test_a_fresh_report_dir_is_refused_while_another_ledger_holds_evaluations(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "store"
    _reports_with_ledger(data_dir)
    roots = [data_dir / "reports"]
    for fresh in (data_dir / "reports" / "p4-iter2-b", tmp_path / "elsewhere"):
        with pytest.raises(DevInputError, match="2 val evaluations"):
            DevLedger(fresh, peer_roots=roots).begin("augment-adopt", DETAILS)
        with pytest.raises(DevInputError, match="dev ledger"):
            DevLedger(fresh, peer_roots=roots).check_continuity()
        with pytest.raises(DevInputError, match="dev ledger"):
            DevLedger(fresh, peer_roots=roots).record_defect("augment-adopt", "reset attempt")
        assert not fresh.exists()  # a refused fresh directory is not even created


def test_the_active_ledger_itself_continues_also_through_a_symlink(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    own = _reports_with_ledger(data_dir)
    roots = [data_dir / "reports"]
    DevLedger(own, peer_roots=roots).begin("criteria", DETAILS)
    alias = tmp_path / "alias"
    alias.symlink_to(own, target_is_directory=True)
    DevLedger(alias, peer_roots=roots).begin("criteria", DETAILS)
    assert DevLedger(own).val_evaluations() == 4


def test_the_first_ledger_may_start_and_defect_only_ledgers_do_not_count(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    roots = [data_dir / "reports"]
    other = data_dir / "reports" / "other"
    DevLedger(other).record_defect("ja-confirm", "a defect, no evaluation")
    first = data_dir / "reports" / "p4-iter2"
    DevLedger(first, peer_roots=roots).begin("criteria", DETAILS)  # no ledger had evaluations
    with pytest.raises(DevInputError, match="1 val evaluations"):
        DevLedger(other, peer_roots=roots).begin("criteria", DETAILS)


def test_the_scan_skips_the_protected_evidence_directories(tmp_path: Path) -> None:
    data_dir = tmp_path / "store"
    # a ledger inside a protected directory is never opened (D-1: evidence is not read)
    for name in ("p3-eval", "p4-gate", "p4-12", "p3-06"):
        hidden = data_dir / "reports" / name / "x" / LEDGER_FILE
        hidden.parent.mkdir(parents=True)
        hidden.write_text("{not json\n", encoding="utf-8")  # would fail closed if read
    DevLedger(data_dir / "reports" / "p4-iter2", peer_roots=[data_dir / "reports"]).begin(
        "criteria", DETAILS
    )


def test_a_ledger_that_cannot_be_written_fails_closed(tmp_path: Path) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("a file where the directory should be", encoding="utf-8")
    with pytest.raises((DevInputError, OSError)):
        DevLedger(blocker).begin("criteria", DETAILS)
