"""Replay by result digest: no model call, pins checked first, determinism across processes."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from robosearch.casp.runtime_dir import (
    ReplayEnv,
    ReplayRefusedError,
    RunDirectory,
    replay_run,
)
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.schemas import ManifestPins
from tests.unit.casp.sdk._fakes import build_family_corpus, make_episode

from ._support import (
    DETERMINISM_POLICY,
    REPO_ROOT,
    default_budget,
    demo_pins,
    make_world,
    new_run_dir,
    replay_factory,
    run_policy,
    run_task,
    standard_digest,
    task_record,
)

pytestmark = pytest.mark.unit

T2 = """
def policy(ctx, objective):
    eps = ctx.episodes(robot_model="franka_panda")
    groups = ctx.group_by(eps, keys=["task_type"])
    t = ctx.table(groups, n=ctx.count(), rate=ctx.rate("task_success"))
    return ctx.result(table=t, stop="objective_satisfied")
"""


def _filled_run(tmp_path: Path) -> RunDirectory:
    directory = new_run_dir(tmp_path)
    tasks = [task_record("task-1"), task_record("task-2"), task_record("task-3")]
    directory.write_tasks(tasks)
    run_task(directory, tasks[0], T2)
    run_task(directory, tasks[1], DETERMINISM_POLICY)
    run_task(directory, tasks[2], "def policy(ctx, objective):\n    return ctx.result(items=[])\n")
    return directory


# ------------------------------------------------------------------------------- equality
def test_replay_reproduces_every_stored_result_digest(tmp_path: Path) -> None:
    directory = _filled_run(tmp_path)
    report = replay_run(directory, env_factory=replay_factory())
    assert report.ok and report.matches == 3 and not report.mismatches and not report.skipped
    for outcome in report.outcomes:
        stored = directory.read_result(outcome.task_id)
        assert stored is not None
        assert outcome.stored_digest == outcome.replay_digest == stored.result_digest()


def test_replay_makes_no_model_call_it_only_reads_the_stored_cells(tmp_path: Path) -> None:
    directory = _filled_run(tmp_path)
    before = {p: p.read_bytes() for p in directory.files() if "traces" not in p.parts}
    replay_run(directory.path, env_factory=replay_factory())  # by path as well
    after = {p: p.read_bytes() for p in directory.files() if "traces" not in p.parts}
    assert before == after  # a replay writes nothing


def test_a_changed_stored_result_is_a_mismatch(tmp_path: Path) -> None:
    directory = _filled_run(tmp_path)
    path = directory.path / "results" / "task-1.json"
    path.write_bytes(path.read_bytes().replace(b'"push_slide"', b'"push_slidf"'))
    report = replay_run(directory, env_factory=replay_factory())
    assert not report.ok and [o.task_id for o in report.mismatches] == ["task-1"]
    assert report.matches == 2
    assert report.mismatches[0].stored_digest != report.mismatches[0].replay_digest


def test_a_changed_stored_policy_is_not_replayed_as_another(tmp_path: Path) -> None:
    directory = _filled_run(tmp_path)
    cell = directory.path / "cells" / "task-1__c0.policy"
    cell.write_text(cell.read_text().replace("franka_panda", "ur5e_2f85"))
    report = replay_run(directory, env_factory=replay_factory())
    skipped = {o.task_id: o.reason for o in report.skipped}
    assert "task-1" in skipped and "missing" in (skipped["task-1"] or "")  # sha no longer matches


# ----------------------------------------------------------------------------------- pins
@pytest.mark.parametrize(
    ("pin", "value"),
    [
        ("index_manifest_hash", "d" * 64),
        ("registry_sha256", "f" * 64),
        ("interpreter_version", "policypy-1+ffffffffffffffff"),
        ("episode_snapshot_sha256", "e" * 64),
        ("episode_snapshot_count", 71),
        ("corpus_fingerprint", "another-corpus"),
        ("seed", 8),
    ],
)
def test_a_differing_pin_refuses_the_replay_and_names_it(
    tmp_path: Path, pin: str, value: object
) -> None:
    directory = _filled_run(tmp_path)

    def mutate(pins: ManifestPins) -> ManifestPins:
        return pins.model_copy(update={pin: value})

    with pytest.raises(ReplayRefusedError) as info:
        replay_run(directory, env_factory=replay_factory(mutate=mutate))
    assert info.value.pin == pin and pin in str(info.value)


def test_a_rebuilt_corpus_changes_the_snapshot_pin(tmp_path: Path) -> None:
    directory = _filled_run(tmp_path)

    def factory(stored: ManifestPins, meter: BudgetMeter) -> ReplayEnv:
        records = build_family_corpus()
        records[5] = make_episode(5, duration_sec=99.0)  # one episode differs, count unchanged
        world = make_world(records=records, meter=meter)
        actual = demo_pins(world.env)
        return ReplayEnv(
            world.env,
            stored.model_copy(
                update={
                    "episode_snapshot_count": actual.episode_snapshot_count,
                    "episode_snapshot_sha256": actual.episode_snapshot_sha256,
                }
            ),
        )

    with pytest.raises(ReplayRefusedError) as info:
        replay_run(directory, env_factory=factory)
    assert info.value.pin == "episode_snapshot_sha256"


def test_nothing_runs_before_the_pin_check(tmp_path: Path) -> None:
    directory = _filled_run(tmp_path)
    runs: list[str] = []
    base = replay_factory(mutate=lambda p: p.model_copy(update={"registry_sha256": "9" * 64}))

    def factory(stored: ManifestPins, meter: BudgetMeter) -> ReplayEnv:
        env = base(stored, meter)
        runs.append("factory")
        return env

    with pytest.raises(ReplayRefusedError):
        replay_run(directory, env_factory=factory)
    assert runs == ["factory"]  # one environment was opened and nothing was executed


# ----------------------------------------------------------------------------- skipped
def test_clock_dependent_results_are_skipped_with_a_reason(tmp_path: Path) -> None:
    directory = new_run_dir(tmp_path)
    task = task_record("task-1")
    directory.write_tasks([task])
    directory.request_stop()
    run_task(directory, task, T2)  # stopped before it ran
    report = replay_run(directory, env_factory=replay_factory())
    assert report.matches == 0 and len(report.skipped) == 1 and not report.ok
    assert "STOP" in (report.skipped[0].reason or "")


# ------------------------------------------------------------------------------ determinism
def test_two_runs_of_the_same_policy_on_the_fake_environment_give_identical_digests() -> None:
    digests = {
        run_policy(make_world(), DETERMINISM_POLICY).result.result_digest() for _ in range(3)
    }
    assert len(digests) == 1
    assert next(iter(digests)) == standard_digest()


def test_the_result_digest_ignores_trace_ids_and_timings() -> None:
    a = run_policy(make_world(), DETERMINISM_POLICY).result
    b = run_policy(make_world(), DETERMINISM_POLICY).result
    assert a.result_digest() == b.result_digest()
    assert a.model_copy(update={"trace_id": "other-trace"}).result_digest() == a.result_digest()
    assert a.items and a.table is not None


def test_the_digest_is_the_same_under_different_hash_seeds() -> None:
    code = "from tests.unit.casp.runtime._support import standard_digest; print(standard_digest())"
    digests: set[str] = set()
    for seed in ("0", "1", "12345", "random"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "HF_HUB_OFFLINE": "1"}
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert out.returncode == 0, out.stderr[-500:]
        digests.add(out.stdout.strip().splitlines()[-1])
    assert digests == {standard_digest()}


def test_default_budget_is_a_budget() -> None:
    assert default_budget().output_rows == 200
