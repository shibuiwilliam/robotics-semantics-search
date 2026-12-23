"""Scoring a run directory: the per-task table, the summary, the accounting and the digests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.casp.bench.accounting import account_run
from robosearch.casp.bench.gold import GoldError, GoldReader
from robosearch.casp.bench.scoring import ScoreRunError, score_run
from robosearch.casp.bench.tasks import LoadedTaskSet, load_task_set
from robosearch.casp.runtime_dir import RunDirectory
from robosearch.schemas import Caveat, PolicyResult, ResultItem, ResultTable
from tests.unit.casp.bench._support import budgets, task_line, write_p8
from tests.unit.casp.runtime._support import new_run_dir

pytestmark = pytest.mark.unit

GOLD_T1: dict[str, Any] = {"items": ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10"]}
GOLD_T2: dict[str, Any] = {
    "cell": ["stack", "cylinder"],
    "success_rate": 0.162,
    "success_rate_exact": 0.161764705882,
    "n": 68,
}
GOLD_T8: dict[str, Any] = {"items": [], "must_state_unresolved_or_no_results": True}


def result(
    *,
    items: list[str] = (),  # type: ignore[assignment]
    table: ResultTable | None = None,
    termination: str = "objective_satisfied",
    unresolved: tuple[str, ...] = (),
    caveats: tuple[Caveat, ...] = (),
    policy_id: str | None = "a" * 64,
    fell_back: bool = False,
) -> PolicyResult:
    return PolicyResult(
        items=tuple(ResultItem(kind="episode", episode_id=i) for i in items),
        table=table,
        satisfied=termination == "objective_satisfied",
        unresolved=unresolved,
        termination_reason=termination,  # type: ignore[arg-type]
        policy_id=policy_id,
        trace_id="t",
        caveats=caveats,
        fell_back=fell_back,
    )


T2_TABLE = ResultTable(
    columns=("task_type", "target_object", "success_rate", "n"),
    rows=(("stack", "cylinder", 0.1618, 68),),
)


def build(tmp_path: Path) -> tuple[RunDirectory, LoadedTaskSet, GoldReader]:
    lines = [
        task_line(
            "casp-dev-01",
            "T1",
            request={"exec_wall_sec": 30, "llm_calls_max": 8, "primitive_calls": 3},
        ),
        task_line("casp-dev-02", "T2"),
        task_line("casp-dev-03", "T8"),
    ]
    p8 = write_p8(
        tmp_path / "p8world",
        lines,
        gold_lines={"casp-dev-01": GOLD_T1, "casp-dev-02": GOLD_T2, "casp-dev-03": GOLD_T8},
    )
    loaded = load_task_set("casp-dev", p8, budgets())
    directory = new_run_dir(tmp_path / "runs", "r1")
    directory.write_tasks(loaded.records)
    return directory, loaded, GoldReader(p8 / "gold")


def store(directory: RunDirectory, task_id: str, res: PolicyResult, **cost: Any) -> None:
    directory.write_result(task_id, res)
    directory.append_cost(task_id, {"wall_sec": 1.5, "primitive_calls": 2, **cost})


def trace(directory: RunDirectory, task_id: str, *, generated: int, shown: int) -> None:
    recorder = directory.recorder(task_id, trace_id=f"{task_id}-t")
    sink = directory.trace_sink(task_id)
    try:
        recorder.emit(
            "generate",
            {"attempt": 0, "prompt_tokens": 100, "generated_tokens": generated, "seconds": 2.0},
            cell=0,
        )
        recorder.emit("observe", {"estimated_tokens": shown, "n_handles": 1}, cell=0)
        recorder.emit(
            "execute", {"phase": "end", "ok": True, "error_class": None, "steps": 3}, cell=0
        )
        recorder.emit("repair", {"round": 1}, cell=1)
        recorder.emit("generate", {"attempt": 1, "ok": False, "error": "x", "seconds": 0.5}, cell=1)
    finally:
        sink.close()


def fill(directory: RunDirectory) -> None:
    store(directory, "casp-dev-01", result(items=GOLD_T1["items"]), primitive_calls=5)
    store(
        directory,
        "casp-dev-02",
        result(table=T2_TABLE),
        generation_attempts=1,
        generated_tokens=77,
    )
    store(directory, "casp-dev-03", result(items=["x"]))  # invented item: fails T8
    trace(directory, "casp-dev-01", generated=40, shown=120)


def test_the_table_has_a_verdict_per_task_and_the_summary_counts_them(tmp_path: Path) -> None:
    directory, loaded, gold = build(tmp_path)
    fill(directory)
    report = score_run(directory, loaded, gold, system="O")
    verdicts = {r.task_id: r.passed for r in report.rows}
    assert verdicts == {"casp-dev-01": True, "casp-dev-02": True, "casp-dev-03": False}
    record = report.to_record()
    summary = record["summary"]
    assert isinstance(summary, dict)
    assert summary["overall"] == {
        "n": 3,
        "passed": 2,
        "pass_rate": 0.666667,
        "mean_score": 0.666667,
    }
    by_class = summary["by_class"]
    assert isinstance(by_class, dict) and set(by_class) == {"T1", "T2", "T8"}
    assert summary["no_result"] == 0
    assert summary["h1_pool_t3_to_t7"] == {"n": 0, "passed": 0, "pass_rate": 0.0, "mean_score": 0.0}
    assert report.system == "O" and report.tasks_set == "casp-dev"


def test_the_accounting_reads_calls_tokens_and_seconds_from_the_run_directory(
    tmp_path: Path,
) -> None:
    directory, loaded, gold = build(tmp_path)
    fill(directory)
    accounts = account_run(directory)
    first = accounts["casp-dev-01"]
    assert (first.primitive_calls, first.wall_sec) == (5, 1.5)
    assert (first.generation_calls, first.generation_errors) == (1, 1)
    assert (first.prompt_tokens, first.generated_tokens, first.tokens_shown) == (100, 40, 120)
    assert first.repair_rounds == 1 and first.generation_sec == 2.0
    assert first.error_class is None and first.termination_reason == "objective_satisfied"
    assert accounts["casp-dev-02"].generated_tokens == 0  # a trace is the source, not the cost file
    report = score_run(directory, loaded, gold)
    totals = report.summary["totals"]
    assert isinstance(totals, dict)
    assert totals["primitive_calls"] == 5 + 2 + 2 and totals["tokens_shown"] == 120
    assert totals["primitive_calls_over_request"] == 1  # casp-dev-01: 5 charged > 3 requested


def test_a_task_without_a_result_scores_zero_and_is_listed(tmp_path: Path) -> None:
    directory, loaded, gold = build(tmp_path)
    store(directory, "casp-dev-01", result(items=GOLD_T1["items"]))
    report = score_run(directory, loaded, gold)
    missing = {r.task_id: r for r in report.rows if not r.account.has_result}
    assert set(missing) == {"casp-dev-02", "casp-dev-03"}
    assert all(r.score == 0.0 and not r.passed for r in missing.values())
    assert report.summary["no_result"] == 2


def test_the_report_and_its_digest_are_deterministic_and_ignore_seconds(tmp_path: Path) -> None:
    directory, loaded, gold = build(tmp_path)
    fill(directory)
    first = score_run(directory, loaded, gold)
    again = score_run(directory, loaded, gold)
    assert json.dumps(first.to_record(), sort_keys=True) == json.dumps(
        again.to_record(), sort_keys=True
    )
    assert first.digest == again.digest and len(first.digest) == 64
    # same run, different seconds: another cost file with other wall seconds, same digest
    other, _, _ = build(tmp_path / "other")
    store(other, "casp-dev-01", result(items=GOLD_T1["items"]), primitive_calls=5, wall_sec=99.0)
    store(other, "casp-dev-02", result(table=T2_TABLE), generation_attempts=1, generated_tokens=77)
    store(other, "casp-dev-03", result(items=["x"]))
    trace(other, "casp-dev-01", generated=40, shown=120)
    moved = score_run(other, loaded, gold)
    assert moved.digest == first.digest
    assert moved.rows[0].account.wall_sec != first.rows[0].account.wall_sec
    # a different answer changes the digest
    wrong, _, _ = build(tmp_path / "wrong")
    store(wrong, "casp-dev-01", result(items=GOLD_T1["items"][:5]), primitive_calls=5)
    store(wrong, "casp-dev-02", result(table=T2_TABLE))
    store(wrong, "casp-dev-03", result(items=["x"]))
    assert score_run(wrong, loaded, gold).digest != first.digest


def test_the_t5_duplicate_switch_changes_only_the_t5_verdict_path(tmp_path: Path) -> None:
    directory, loaded, gold = build(tmp_path)
    fill(directory)
    default = score_run(directory, loaded, gold)
    sets = score_run(directory, loaded, gold, duplicates_violate_unique=False)
    assert default.digest == sets.digest  # no T5 task here: the switch is inert elsewhere


def test_a_run_of_another_task_set_or_a_changed_record_is_refused(tmp_path: Path) -> None:
    directory, loaded, gold = build(tmp_path)
    fill(directory)
    smaller = LoadedTaskSet(
        name=loaded.name,
        tasks=loaded.tasks[:2],
        file_sha256=loaded.file_sha256,
        manifest_sha256=loaded.manifest_sha256,
        gold_manifest_sha256=loaded.gold_manifest_sha256,
    )
    with pytest.raises(ScoreRunError, match="is not in casp-dev"):
        score_run(directory, smaller, gold)
    edited = LoadedTaskSet(
        name=loaded.name,
        tasks=(
            *loaded.tasks[:2],
            type(loaded.tasks[2])(
                record=loaded.tasks[2].record.model_copy(update={"text_en": "changed"}),
                set_name="casp-dev",
                scorer_options=loaded.tasks[2].scorer_options,
                answer_shape=loaded.tasks[2].answer_shape,
                request=loaded.tasks[2].request,
                seen_template=None,
                labels_as_stored=None,
            ),
        ),
        file_sha256=loaded.file_sha256,
        manifest_sha256=loaded.manifest_sha256,
        gold_manifest_sha256=loaded.gold_manifest_sha256,
    )
    with pytest.raises(ScoreRunError, match="differs from the frozen task"):
        score_run(directory, edited, gold)


def test_a_gold_that_does_not_match_the_task_pins_stops_the_scoring(tmp_path: Path) -> None:
    directory, loaded, _ = build(tmp_path)
    fill(directory)
    stranger = tmp_path / "other-gold"
    stranger.mkdir()
    (stranger / "manifest.json").write_text('{"gold_by_task": {}}', encoding="utf-8")
    with pytest.raises(GoldError, match="no gold pin"):
        score_run(directory, loaded, GoldReader(stranger))
