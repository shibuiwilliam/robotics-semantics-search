"""SIGKILL on both sides of the pointer write and the ledger reconciliation (D-13.6, D-10.6)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from robosearch.ltr._promotion.commands import rollback, set_share
from robosearch.ltr._promotion.errors import PromotionRefusedError
from robosearch.ltr._promotion.ledger import LookEndBody
from robosearch.ltr._promotion.resolve import read_serving_status, resolve_serving

from .test_promotion_support import ANOMALY, GateWorld

pytestmark = pytest.mark.unit
REPO = Path(__file__).resolve().parents[3]


def _crash(root: Path, version: str, eval_set: str, point: str) -> None:
    code = (
        "from tests.unit.ltr.test_promotion_support import crash_promotion; "
        f"crash_promotion({str(root)!r}, {version!r}, {eval_set!r}, {point!r})"
    )
    env = {**os.environ, "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )
    assert done.returncode == -signal.SIGKILL, done.stderr[-2000:]


def _failing_world(tmp_path: Path) -> tuple[GateWorld, str, str]:
    world = GateWorld(tmp_path)
    world.bootstrap("bad")
    eval_set = world.register(1)
    return world, eval_set, world.candidate("noise")


@pytest.mark.parametrize("point", ["report_written", "before_pointer_write"])
def test_a_crash_before_the_pointer_write_leaves_serving_unchanged_and_resumes(
    tmp_path: Path, point: str
) -> None:
    world, eval_set, candidate = _failing_world(tmp_path)
    before = world.pointer_bytes()
    _crash(tmp_path, candidate, eval_set, point)
    assert world.pointer_bytes() == before
    assert world.kinds() == ["registration", "look_start"]
    status = read_serving_status(
        resolve_serving(world.paths.models, ship=world.ship), ledger_path=world.paths.ledger
    )[ANOMALY]
    assert status.served.version is not None and status.served.unverified_reason == "incomplete"
    stored = (world.paths.sets_dir / eval_set / "grades.jsonl").read_bytes()

    out = world.promote(candidate, eval_set)

    assert (out.kind, out.action, out.exit_code, out.look_no) == ("completed", "demotion", 3, 1), (
        out.reasons
    )
    assert world.judge.asked == []  # the same decision from the stored judgments
    assert (world.paths.sets_dir / eval_set / "grades.jsonl").read_bytes() == stored
    assert world.kinds() == ["registration", "look_start", "look_resume", "look_end"]
    assert world.pointer().action == "demotion"


@pytest.mark.parametrize("point", ["after_pointer_write", "before_look_end"])
def test_a_crash_after_the_pointer_write_is_reconciled_by_the_next_command(
    tmp_path: Path, point: str
) -> None:
    world, eval_set, candidate = _failing_world(tmp_path)
    _crash(tmp_path, candidate, eval_set, point)
    written = world.pointer()
    assert written.action == "demotion" and written.version is None
    assert world.kinds() == ["registration", "look_start"]

    # the next promote command first appends the missing entries from the verified report
    out = world.promote(world.candidate("strong"), eval_set)

    assert out.kind == "rejected" and any("closed" in r for r in out.reasons), out.reasons
    assert any("reconciled" in n for n in out.notices)
    assert world.kinds() == ["registration", "look_start", "look_end", "run_rejected"]
    end = world.ledger().records[2].body
    assert isinstance(end, LookEndBody) and end.recovered
    assert end.run_id == written.demotions[0].run_id
    assert end.report_sha256 == written.demotions[0].report_sha256
    assert end.demotions == written.demotions
    assert end.pointer_sha256_after == written.pointer_sha256
    view = world.ledger()
    assert view.is_closed(eval_set, ANOMALY)
    assert view.verdict_of_record(eval_set, ANOMALY, written.demotions[0].model_sha256) == "FAIL"
    assert len(view.looks(eval_set, ANOMALY)) == 1
    assert world.pointer() == written  # the same evidence demotes at most once


def test_rollback_also_reconciles_before_it_changes_the_pointer(tmp_path: Path) -> None:
    world = GateWorld(tmp_path)
    world.bootstrap("weak")
    eval_set = world.register(1)
    candidate = world.candidate("strong")
    _crash(tmp_path, candidate, eval_set, "after_pointer_write")
    promoted = world.pointer()
    assert promoted.version == candidate
    outcome = rollback(world.settings, ANOMALY, config=world.config)
    assert any("reconciled" in n for n in outcome.notices)
    assert world.kinds() == ["registration", "look_start", "look_end", "rollback"]
    assert world.pointer().version != candidate


def test_if_reconciliation_is_impossible_only_rollback_to_rrf_works(tmp_path: Path) -> None:
    world, eval_set, candidate = _failing_world(tmp_path)
    _crash(tmp_path, candidate, eval_set, "after_pointer_write")
    run_id = world.pointer().demotions[0].run_id
    report = world.paths.run_dir(run_id) / "report.json"
    report.write_bytes(report.read_bytes() + b" ")
    before = world.pointer_bytes()

    out = world.promote(world.candidate("strong"), eval_set)
    assert (out.kind, out.exit_code, out.run_id) == ("rejected", 4, None)
    assert any("altered" in r for r in out.reasons), out.reasons
    with pytest.raises(PromotionRefusedError, match="altered"):
        rollback(world.settings, ANOMALY, restore_demoted=True, config=world.config)
    with pytest.raises(PromotionRefusedError, match="altered"):
        set_share(world.settings, ANOMALY, 5000, ship=world.ship, config=world.config)
    assert world.pointer_bytes() == before
    # nothing is served (demoted), so there is nothing to take out of service either
    with pytest.raises(PromotionRefusedError, match="nothing to do"):
        rollback(world.settings, ANOMALY, to_rrf=True, config=world.config)
    assert world.kinds() == ["registration", "look_start"]
