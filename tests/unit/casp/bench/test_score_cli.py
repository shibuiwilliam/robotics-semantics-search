"""``casp score`` and ``report --score``: a finished run against a gold directory named on the
command line (synthetic gold; the real gold is read only by ``test_scorers_real_gold``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.cli_casp import EXIT_ERROR, EXIT_REFUSED
from tests.unit.casp.bench._support import task_line, write_p8
from tests.unit.casp.test_cli_casp import World, build_world, invoke, run_args, run_dir

pytestmark = pytest.mark.unit

TABLE_POLICY = """def policy(ctx, objective):
    cells = ctx.table(ctx.group_by(ctx.episodes(), keys=["task_type"]), n=ctx.count())
    return ctx.result(table=cells)
"""
EMPTY_POLICY = """def policy(ctx, objective):
    return ctx.result(unresolved=["no such entity in the corpus"], stop="no_results")
"""
# the synthetic corpus has six episodes: two per scenario (see tests/unit/casp/sdk/_fakes.py)
GOLD_T3: dict[str, Any] = {
    "key_columns": ["task_type"],
    "columns": ["n"],
    "rows": [
        {"key": [name], "values": {"n": 2}, "values_exact": {"n": 2}}
        for name in ("pick_and_place", "push_slide", "stack")
    ],
}
GOLD_T8: dict[str, Any] = {"items": [], "must_state_unresolved_or_no_results": True}


@pytest.fixture
def scored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[World, Path]:
    world = build_world(tmp_path, monkeypatch)
    lines = [
        task_line("casp-dev-01", "T3", params={"keys": ["task_type"], "columns": ["n"]}),
        task_line("casp-dev-02", "T8"),
    ]
    p8 = write_p8(
        tmp_path / "scored",
        lines,
        gold_lines={"casp-dev-01": GOLD_T3, "casp-dev-02": GOLD_T8},
    )
    (world.policies_dir / "casp-dev-01.policy").write_text(TABLE_POLICY, encoding="utf-8")
    (world.policies_dir / "casp-dev-02.policy").write_text(EMPTY_POLICY, encoding="utf-8")
    return world, p8


def run_oracle(world: World, p8: Path, run_id: str) -> None:
    result = invoke(run_args(world, "casp-dev", run_id, "--p8-dir", str(p8)))
    assert result.exit_code == 0, result.output + result.stderr


def score_args(world: World, p8: Path, run_id: str, *extra: str) -> list[str]:
    return [
        "score",
        "--run-id",
        run_id,
        "--gold-dir",
        str(p8 / "gold"),
        "--p8-dir",
        str(p8),
        *extra,
    ]


def test_score_prints_a_per_task_table_and_a_summary(scored: tuple[World, Path]) -> None:
    world, p8 = scored
    run_oracle(world, p8, "s1")
    out = invoke(score_args(world, p8, "s1"))
    assert out.exit_code == 0, out.output + out.stderr
    assert "casp-dev-01" in out.stdout and "casp-dev-02" in out.stdout
    assert "overall: 2/2 passed" in out.stdout and "T3: 1/1" in out.stdout
    assert "score digest:" in out.stdout and "yes" in out.stdout
    assert not any(
        word in out.stdout for word in ("pick_and_place", "push_slide")
    )  # no gold values


def test_score_json_is_deterministic_and_carries_the_accounting(scored: tuple[World, Path]) -> None:
    world, p8 = scored
    run_oracle(world, p8, "s2")
    first = invoke(score_args(world, p8, "s2", "--json"))
    second = invoke(score_args(world, p8, "s2", "--json"))
    assert first.exit_code == 0 and first.stdout == second.stdout
    record = json.loads(first.stdout)
    assert record["format"] == "casp-score-v1" and len(record["digest"]) == 64
    rows = {r["task_id"]: r for r in record["rows"]}
    assert rows["casp-dev-01"]["passed"] and rows["casp-dev-01"]["account"]["primitive_calls"] >= 3
    assert (
        rows["casp-dev-02"]["passed"] and rows["casp-dev-02"]["diagnostics"]["invented_items"] == 0
    )
    assert record["summary"]["overall"] == {
        "n": 2,
        "passed": 2,
        "pass_rate": 1.0,
        "mean_score": 1.0,
    }
    assert str(world.settings.data_dir) not in first.stdout  # no absolute path


def test_score_write_stores_score_json_and_never_replaces_other_bytes(
    scored: tuple[World, Path],
) -> None:
    world, p8 = scored
    run_oracle(world, p8, "s3")
    assert invoke(score_args(world, p8, "s3", "--write")).exit_code == 0
    target = run_dir(world, "s3") / "score.json"
    assert json.loads(target.read_text())["format"] == "casp-score-v1"
    assert invoke(score_args(world, p8, "s3", "--write")).exit_code == 0  # same bytes: fine
    target.write_text("{}", encoding="utf-8")
    refused = invoke(score_args(world, p8, "s3", "--write"))
    assert refused.exit_code == EXIT_ERROR and "never replaced" in refused.stderr


def test_a_seeded_wrong_answer_scores_zero_and_the_t5_switch_is_accepted(
    scored: tuple[World, Path],
) -> None:
    world, p8 = scored
    (world.policies_dir / "casp-dev-01.policy").write_text(
        TABLE_POLICY.replace("ctx.episodes()", "ctx.episodes(task_type='stack')"), encoding="utf-8"
    )
    run_oracle(world, p8, "s4")
    out = invoke(score_args(world, p8, "s4", "--json", "--t5-duplicates", "ignore"))
    record = json.loads(out.stdout)
    rows = {r["task_id"]: r for r in record["rows"]}
    assert not rows["casp-dev-01"]["passed"] and rows["casp-dev-01"]["score"] < 1.0
    assert record["summary"]["overall"]["passed"] == 1


def test_a_missing_or_foreign_gold_directory_fails_closed(
    scored: tuple[World, Path], tmp_path: Path
) -> None:
    world, p8 = scored
    run_oracle(world, p8, "s5")
    gone = invoke(
        ["score", "--run-id", "s5", "--gold-dir", str(tmp_path / "nowhere"), "--p8-dir", str(p8)]
    )
    assert gone.exit_code == EXIT_ERROR and "cannot score" in gone.stderr
    assert str(tmp_path) not in gone.stderr  # the path is scrubbed from the error line
    unknown = invoke(["score", "--run-id", "nope", "--gold-dir", str(p8 / "gold")])
    assert unknown.exit_code == EXIT_ERROR


def test_a_changed_gold_line_is_refused_not_scored(scored: tuple[World, Path]) -> None:
    world, p8 = scored
    run_oracle(world, p8, "s6")
    path = p8 / "gold" / "gold-dev.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"n":2', '"n":3'), encoding="utf-8")
    out = invoke(score_args(world, p8, "s6"))
    assert out.exit_code == EXIT_ERROR and "cannot score" in out.stderr


def test_report_score_reads_the_gold_dir_of_the_p8_dir(scored: tuple[World, Path]) -> None:
    world, p8 = scored
    run_oracle(world, p8, "s7")
    out = invoke(["report", "--run-id", "s7", "--score", "--p8-dir", str(p8), "--json"])
    assert out.exit_code == 0, out.output + out.stderr
    scores = json.loads(out.stdout)["scores"]
    assert scores["summary"]["overall"]["passed"] == 2


def test_score_on_casp_v1_is_refused_until_every_system_is_complete(world_v1: World) -> None:
    done = invoke(run_args(world_v1, "casp-v1", "v1a"))
    assert done.exit_code == 0, done.output + done.stderr
    refused = invoke(["score", "--run-id", "v1a", "--gold-dir", str(world_v1.p8_dir / "gold")])
    assert refused.exit_code == EXIT_REFUSED and "gold stays unread" in refused.stderr


@pytest.fixture
def world_v1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return build_world(tmp_path, monkeypatch)
