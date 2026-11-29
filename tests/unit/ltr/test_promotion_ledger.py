"""The append-only ledger: fail-closed reading, torn tails and the derived questions (D-9)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._promotion.errors import LedgerUnreadableError
from robosearch.ltr._promotion.ledger import (
    Ledger,
    LedgerModel,
    LookEndBody,
    LookResumeBody,
    LookStartBody,
    RegistrationBody,
    RunRejectedBody,
    VerdictOfRecord,
)
from robosearch.schemas import RankingProfile

pytestmark = pytest.mark.unit

P = RankingProfile.sensor_anomaly_debug
SET = "0" * 16


def registration(n: int = 0) -> RegistrationBody:
    return RegistrationBody(
        eval_set_id=f"{n:016x}", record_sha256="a" * 64, corpus_name="c", run_seed=n
    )


def start(run: str, key: str = "k1", no: int = 1, resume: bool = False) -> Any:
    body = LookResumeBody if resume else LookStartBody
    return body(
        profile=P,
        eval_set_id=SET,
        run_id=run,
        look_no=no,
        look_key=key,
        rules_sha256="r",
        candidate=LedgerModel(
            role="candidate", version="v", model_sha256="c" * 64, masked_model_sha256=None
        ),
        served=(),
        pointer_sha256_before=None,
        ab_share_bp=10_000,
    )


def end(
    run: str, key: str = "k1", *, verdicts: dict[str, str] | None = None, closes: bool = False
) -> LookEndBody:
    return LookEndBody(
        profile=P,
        eval_set_id=SET,
        run_id=run,
        look_no=1,
        look_key=key,
        report_sha256="a" * 64,
        quality_digest="q",
        qrels_sha256="s",
        candidate_decision="refuse",
        action="none",
        verdicts=(),
        verdicts_of_record=tuple(
            VerdictOfRecord(model_sha256=k, verdict=v)  # type: ignore[arg-type]
            for k, v in (verdicts or {}).items()
        ),
        demotions=(),
        closes_set=closes,
        pointer_sha256_before=None,
        pointer_sha256_after=None,
        reasons=(),
    )


def test_an_absent_ledger_is_empty_and_appends_are_numbered(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "p4-gate" / "ledger.jsonl")
    assert ledger.read().records == ()
    assert [ledger.append(registration(n)).seq for n in range(3)] == [1, 2, 3]
    view = ledger.read()
    assert [r.body for r in view.records] == [registration(n) for n in range(3)]
    assert view.next_seq == 4 and set(view.registrations()) == {f"{n:016x}" for n in range(3)}


def test_a_torn_final_fragment_was_never_committed(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(registration(0))
    with ledger.path.open("ab") as handle:
        handle.write(b'{"schema": "robosearch-gate-led')
    assert len(ledger.read().records) == 1
    assert ledger.append(registration(1)).seq == 2
    assert ledger.path.read_bytes().count(b"\n") == 2
    assert b"gate-led{" not in ledger.path.read_bytes()
    assert len(ledger.read().records) == 2


Lines = list[bytes]


def _swap_kind(lines: Lines) -> Lines:
    return [lines[0].replace(b'"registration"', b'"unknown_kind"'), *lines[1:]]


def _other_schema(lines: Lines) -> Lines:
    return [lines[0].replace(b"ledger-v1", b"ledger-v9"), *lines[1:]]


def _bad_body(lines: Lines) -> Lines:
    return [lines[0].replace(b'"run_seed"', b'"seed"'), *lines[1:]]


DAMAGE: dict[str, Callable[[Lines], Lines]] = {
    "garbage": lambda lines: [b"garbage", *lines[1:]],
    "removed line (sequence gap)": lambda lines: lines[1:],
    "reordered": lambda lines: [lines[1], lines[0]],
    "unknown kind": _swap_kind,
    "unknown schema": _other_schema,
    "bad body": _bad_body,
    "empty line": lambda lines: [*lines, b""],
}


@pytest.mark.parametrize("damage", sorted(DAMAGE))
def test_any_other_damage_fails_closed(tmp_path: Path, damage: str) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(registration(0))
    ledger.append(registration(1))
    lines = ledger.path.read_bytes().split(b"\n")[:-1]
    ledger.path.write_bytes(b"\n".join(DAMAGE[damage](lines)) + b"\n")
    with pytest.raises(LedgerUnreadableError):
        ledger.read()
    before = ledger.path.read_bytes()
    with pytest.raises(LedgerUnreadableError):
        ledger.append(registration(2))
    assert ledger.path.read_bytes() == before


def test_a_directory_or_dangling_link_in_its_place_is_unreadable(tmp_path: Path) -> None:
    (tmp_path / "ledger.jsonl").mkdir()
    with pytest.raises(LedgerUnreadableError) as info:
        Ledger(tmp_path / "ledger.jsonl").read()
    assert str(tmp_path) not in str(info.value)
    (tmp_path / "link.jsonl").symlink_to(tmp_path / "nowhere")
    with pytest.raises(LedgerUnreadableError):
        Ledger(tmp_path / "link.jsonl").read()


def test_looks_verdicts_of_record_and_closed_sets(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    model = "m" * 64
    ledger.append(start("run-1"))
    view = ledger.read()
    (look,) = view.looks(SET, P)
    assert not look.complete and view.verdict_of_record(SET, P, model) is None
    assert [b.run_id for b in view.unfinished_runs()] == ["run-1"]
    ledger.append(start("run-2", resume=True))
    ledger.append(end("run-2", verdicts={model: "PASS"}))
    view = ledger.read()
    (look,) = view.looks(SET, P)
    assert look.complete and look.look_no == 1 and len(look.starts) == 2
    assert view.end_of_run("run-2") is not None and view.end_of_run("run-1") is None
    ledger.append(start("run-3", key="k2", no=2))
    ledger.append(end("run-3", key="k2", verdicts={model: "FAIL"}, closes=True))
    view = ledger.read()
    # the FIRST verdict is the verdict of record of the set; the latest one is the newest
    assert view.verdict_of_record(SET, P, model) == "PASS"
    latest = view.latest_verdict_of_record(P, model)
    assert latest is not None and latest[0] == "FAIL" and latest[2] == "run-3"
    assert view.is_closed(SET, P)
    assert not view.is_closed(SET, RankingProfile.scene_discovery)
    assert len(view.looks(SET, P)) == 2
    ledger.append(
        RunRejectedBody(
            profile=P,
            eval_set_id=SET,
            run_id="run-4",
            candidate_version="v",
            candidate_sha256=None,
            negative_control=False,
            reasons=("x",),
        )
    )
    record = ledger.read().last_gate_record(P)
    assert record is not None and isinstance(record.body, RunRejectedBody)


def test_entries_hold_no_path_and_are_one_line_each(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(registration(0))
    line = ledger.path.read_text().strip()
    assert "\n" not in line and str(tmp_path) not in line
    assert set(json.loads(line)) == {"schema", "seq", "at", "kind", "body"}


def test_a_look_end_without_its_start_is_inconsistent_and_never_written(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(LedgerUnreadableError, match="without"):
        ledger.append(end("run-1"))
    ledger.append(start("run-1"))
    with pytest.raises(LedgerUnreadableError):
        ledger.append(end("run-1", key="other"))
    ledger.append(end("run-1"))
    with pytest.raises(LedgerUnreadableError):
        ledger.append(end("run-1"))  # a second end of the same run
    assert [r.body.kind for r in ledger.read().records] == ["look_start", "look_end"]
    lines = ledger.path.read_bytes().split(b"\n")
    ledger.path.write_bytes(lines[1].replace(b'"seq":2', b'"seq":1') + b"\n")
    with pytest.raises(LedgerUnreadableError, match="without"):
        ledger.read()
