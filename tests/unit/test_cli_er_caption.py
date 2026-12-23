# ruff: noqa: F811
"""``robosearch er caption``: the ER caption overlay commands of ``cli_er.py`` (ADR-0023 A-23, A-25;
task P7-K1c).

Hermetic like ``test_cli_er.py``: the lake is the tiny physical lake of
``tests/unit/pipeline/test_annotator_support.py`` (real telemetry, real mp4, real annotation
records, 12 rendered event_phase segments), the paid provider is the scripted captioner of
``test_er_caption.py`` wearing the identity of ``GeminiRobotics``, the batch runner is scripted and
the price table is a file under ``tmp_path``. No network, no key, no model. The refusal tests
assert that NO captioner, batch runner or guard call happened.

Exit codes exercised: 0 (done), 1 (error), 2 (usage), 3 (no price), 4 (above $1 or 1,000 calls
without the user's confirmation), 5 (refused), 6 (``--max-usd``, batch pending, pilot ceiling).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pytest

from robosearch import cli_er
from robosearch.pipeline import er_caption as ec
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.er_caption import CaptionSelection, CaptionTarget
from robosearch.providers.api_guard import ApiGuard
from robosearch.settings import Tier, get_settings
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.er_store import iter_er_records
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake
from tests.unit.pipeline.test_er_bench import GPT
from tests.unit.pipeline.test_er_caption import CYCLE, GOOD, ScriptedCaptioner
from tests.unit.test_cli_er import (
    Calls,
    FakeBatchClient,
    FakeRunner,
    Ledger,
    api_row,
    calls,  # noqa: F401  (the fixture)  # pyright: ignore[reportUnusedImport]
    const,
    enable_rows,
    er,
    last_line,
    use_runner,
    write_manifest,
    write_prices,
)
from tests.unit.test_cli_index_overlay import use_mock_providers

pytestmark = pytest.mark.unit

TASK = "er_annotate"
N_SEGMENTS = 12
DATA = "ROBOSEARCH_DATA_DIR"


def data_dir() -> Path:
    return Path(os.environ[DATA])


def er_runs() -> list[Path]:
    """The run directories of the ER commands (``annotate`` makes ``runs/`` itself)."""
    return sorted((data_dir() / "runs").glob("er-*"))


def cheap(tmp_path: Path) -> Path:
    """A price file whose estimates stay far below $1."""
    return write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001)


def dear(tmp_path: Path) -> Path:
    """A price file whose estimates are above $1 (the user must approve them)."""
    return write_prices(tmp_path, input_usd=1000.0, output_usd=5000.0)


def api_like(texts: Sequence[str] = CYCLE, *, cost_usd: float = 0.0) -> ScriptedCaptioner:
    """The scripted captioner wearing the identity of the paid provider (a real run's partition)."""
    return ScriptedCaptioner(
        texts, provider="gemini_api", model=GPT, tier=Tier.API, task=TASK, cost_usd=cost_usd
    )


@pytest.fixture
def lake(tmp_path: Path) -> TinyLake:
    tiny = make_lake(tmp_path, 4, rendered=(0, 1, 2))
    assert tiny.settings.data_dir == get_settings().data_dir
    annotate_run(RUN_ID, settings=tiny.settings)
    return tiny


def enable_caption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: float = 40.0) -> None:
    enable_rows(tmp_path, monkeypatch, {TASK: api_row(budget=budget)})


def caption(*extra: str) -> Any:
    return er("caption", "run", "--index-name", RUN_ID, *extra)


def paid(*extra: str, prices: Path) -> Any:
    return caption("--allow-api", "--prices", str(prices), *extra)


def records(partition: str) -> list[Any]:
    lake_paths = cli_er._open_lake(get_settings())  # pyright: ignore[reportPrivateUsage]
    return list(iter_er_records(lake_paths, partition, sorted(_episode_ids())))


def _episode_ids() -> list[str]:
    from tests.unit.pipeline.test_annotator_support import episode_id

    return [episode_id(i) for i in range(4)]


def spy_reasoner(monkeypatch: pytest.MonkeyPatch, mock: ScriptedCaptioner) -> list[Any]:
    """Replace the paid-captioner seam; the list holds ``(task, row)`` of every build."""
    built: list[Any] = []

    def make(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
        del settings, guard
        built.append((task, row))
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", make)
    return built


# =================================================================================== help and docs
def test_help_lists_the_group_every_command_and_documents_the_exit_codes() -> None:
    assert "caption" in er("--help").output
    top = er("caption", "--help").output
    for name in ("dry-run", "run", "report"):
        assert name in top
    for argv in (("dry-run",), ("run",), ("report",)):
        out = er("caption", *argv, "--help").output
        assert "Exit codes" in out, argv
    run_help = " ".join(er("caption", "run", "--help").output.split())
    for flag in (
        "--pilot", "--batch", "--mock", "--max-usd", "--confirm-estimate", "--allow-api",
        "--retry-failed", "--dry-run", "--index-name", "--prices",
    ):  # fmt: skip
        assert flag in run_help
    assert "incomplete" in run_help and "the pilot is above its ceiling" in run_help
    assert "--pilot" in er("caption", "dry-run", "--help").output
    report_help = er("caption", "report", "--help").output
    assert "--partition" in report_help and "--json" in report_help
    doc = cli_er.__doc__ or ""
    for name in ("caption dry-run", "caption run", "caption report"):
        assert name in doc


# ================================================================================ the pilot sample
def _selection(per_scenario: dict[str, int]) -> tuple[CaptionSelection, dict[str, str]]:
    targets: list[CaptionTarget] = []
    scenario_of: dict[str, str] = {}
    for scenario, n in per_scenario.items():
        for k in range(n):
            eid = f"E-{scenario}-{k // 3:02d}"
            scenario_of[eid] = scenario
            targets.append(CaptionTarget(eid, f"{eid}:event_phase:{k % 3}", 0.0, 1.0))
    targets.sort(key=lambda t: (t.episode_id, t.start_sec, t.segment_id))
    return CaptionSelection(tuple(targets), len(scenario_of)), scenario_of


def test_the_pilot_takes_nine_segments_of_four_scenarios_and_eight_of_three() -> None:
    scenarios = ["a", "b", "c", "d", "e", "f", "g"]
    selection, scenario_of = _selection({s: 30 for s in scenarios})
    pilot = cli_er._caption_pilot(selection, scenario_of)  # pyright: ignore[reportPrivateUsage]
    counts = {s: 0 for s in scenarios}
    for t in pilot.targets:
        counts[scenario_of[t.episode_id]] += 1
    assert [counts[s] for s in scenarios] == [9, 9, 9, 9, 8, 8, 8]
    assert len(pilot.targets) == cli_er._CAPTION_PILOT_SIZE == 60  # pyright: ignore[reportPrivateUsage]
    again = cli_er._caption_pilot(selection, scenario_of)  # pyright: ignore[reportPrivateUsage]
    assert again.targets == pilot.targets  # a pure function of the scope (seed tag 12)
    order = [(t.episode_id, t.start_sec, t.segment_id) for t in pilot.targets]
    assert order == sorted(order)  # the order of the selection is kept
    assert pilot.n_episodes == len({t.episode_id for t in pilot.targets})


def test_a_small_scenario_gives_all_its_segments_and_the_shortfall_goes_on() -> None:
    selection, scenario_of = _selection({"a": 4, "b": 30, "c": 30})
    pilot = cli_er._caption_pilot(selection, scenario_of)  # pyright: ignore[reportPrivateUsage]
    counts: dict[str, int] = {}
    for t in pilot.targets:
        counts[scenario_of[t.episode_id]] = counts.get(scenario_of[t.episode_id], 0) + 1
    assert counts["a"] == 4 and sum(counts.values()) == 60 and counts["b"] > counts["a"]
    few, few_of = _selection({"a": 3, "b": 4})
    assert cli_er._caption_pilot(few, few_of) is few  # pyright: ignore[reportPrivateUsage]


# ======================================================================================= dry-run
def test_the_dry_run_without_a_price_entry_says_so_and_exits_3(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_caption(tmp_path, monkeypatch)
    result = er("caption", "dry-run", "--index-name", RUN_ID,
                "--prices", str(write_prices(tmp_path, input_usd=None)))  # fmt: skip
    assert result.exit_code == 3, result.output
    assert "NO PRICE ENTRY" in result.output and "configs/api_prices.yaml" in result.output
    assert f"gemini_api/{GPT}" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_the_dry_run_prints_calls_tokens_usd_and_the_confirm_values_and_writes_nothing(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_caption(tmp_path, monkeypatch)
    prices = write_prices(tmp_path, input_usd=1.0, output_usd=5.0, batch_factor=0.5)
    result = er("caption", "dry-run", "--index-name", RUN_ID, "--prices", str(prices))
    assert result.exit_code == 0, result.output
    out = result.output
    assert f"{N_SEGMENTS} segment(s)" in out and f"{N_SEGMENTS} to call" in out
    assert "tokens (estimate, tokens.yaml)" in out and "estimated cost: $" in out
    assert "batch factor 0.5" in out and hashlib.sha256(prices.read_bytes()).hexdigest()[:8] in out
    assert f"{GPT}__er-cap-v1__" in out and "full scope" in out and "scope sha256" in out
    assert "confirm value (interactive run): --confirm-estimate" in out
    assert "confirm value (--batch run, expected" in out
    assert "no request was sent and nothing was written" in out
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not er_runs() and not (data_dir() / ".cache").exists()
    assert not list((data_dir() / "lake").rglob("er/*.json"))


def test_the_dry_run_json_the_pilot_and_the_row_model(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = str(write_prices(tmp_path))
    enable_caption(tmp_path, monkeypatch)
    full = json.loads(
        er("caption", "dry-run", "--index-name", RUN_ID, "--prices", prices, "--json").output
    )
    assert full["n_to_call"] == N_SEGMENTS and full["exit_code"] == 0 and full["pilot"] is False
    assert full["partition_id"].startswith(f"{GPT}__er-cap-v1__")
    assert full["price"]["input_usd_per_mtok"] == 1.0 and full["cost_expected_usd"] > 0
    pilot = json.loads(
        er("caption", "dry-run", "--index-name", RUN_ID, "--prices", prices, "--pilot",
           "--json").output
    )  # fmt: skip
    assert pilot["pilot"] is True and pilot["partition_id"] == full["partition_id"]
    assert pilot["n_to_call"] == N_SEGMENTS  # fewer than 60 segments: all of them
    custom = "er-row-model"
    enable_rows(tmp_path, monkeypatch, {TASK: api_row(custom)}, name="row-model.yaml")
    row = er("caption", "dry-run", "--index-name", RUN_ID, "--prices",
             str(write_prices(tmp_path, model=custom, name="p2.yaml")))  # fmt: skip
    assert row.exit_code == 0 and f"gemini_api/{custom}" in row.output
    assert er("caption", "dry-run", "--index-name", RUN_ID, "--prices", prices).exit_code == 3


def test_the_dry_run_errors_and_usage(lake: TinyLake, tmp_path: Path) -> None:
    prices = str(write_prices(tmp_path))
    assert er("caption", "dry-run", "--index-name", "bad name!", "--prices", prices).exit_code == 2
    unknown = er("caption", "dry-run", "--index-name", "no-such-corpus", "--prices", prices)
    assert unknown.exit_code == 1 and "no rendered episode" in unknown.output


# ============================================================================== run: refusals
def test_a_paid_run_is_refused_without_allow_api_or_without_its_row(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices = cheap(tmp_path)
    enable_caption(tmp_path, monkeypatch)
    for extra in ([], ["--batch"], ["--dry-run"], ["--pilot"]):
        result = caption("--prices", str(prices), *extra)
        assert result.exit_code == 5, result.output
        assert "refused" in result.output and "api" in result.output.lower()
    enable_rows(
        tmp_path, monkeypatch, {"er_bench": api_row()}, name="no-annotate.yaml", drop=(TASK,)
    )  # fmt: skip
    absent = paid(prices=prices)
    assert absent.exit_code == 5
    assert "er_annotate row is not enabled in configs/providers.yaml (P7-03c)" in absent.output
    mock_row = {"tier": "mock", "provider": "mock"}
    enable_rows(tmp_path, monkeypatch, {TASK: mock_row}, name="mock-row.yaml")
    wrong_tier = paid(prices=prices)
    assert wrong_tier.exit_code == 5 and "needs tier api" in wrong_tier.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not er_runs() and not (data_dir() / ".cache").exists()


def test_a_paid_run_without_a_price_entry_exits_3_after_the_dry_run(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_caption(tmp_path, monkeypatch)
    result = paid(prices=write_prices(tmp_path, input_usd=None))
    assert result.exit_code == 3, result.output
    assert "NO PRICE ENTRY" in result.output and f"{N_SEGMENTS} to call" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not er_runs()


def test_the_paid_dry_run_stops_after_the_estimate(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_caption(tmp_path, monkeypatch)
    result = paid("--dry-run", prices=cheap(tmp_path))
    assert result.exit_code == 0, result.output
    assert f"{N_SEGMENTS} to call" in result.output
    assert "confirm value: --confirm-estimate" in result.output
    assert "dry run: no request was sent" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not er_runs()


def dear_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    enable_caption(tmp_path, monkeypatch)
    prices = dear(tmp_path)
    value = last_line(paid("--dry-run", prices=prices), "confirm value: --confirm-estimate")
    assert float(value) > 1.0
    return prices, value


def test_above_one_dollar_a_run_needs_the_matching_confirmation_and_builds_nothing(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    prices, value = dear_setup(tmp_path, monkeypatch)
    refused = paid(prices=prices)
    assert refused.exit_code == 4, refused.output
    assert "above $1 or 1,000 calls" in refused.output
    assert f"{N_SEGMENTS} to call" in refused.output
    assert refused.output.strip().rsplit("--confirm-estimate", 1)[1].strip() == value
    for wrong in ("0.5", "99999"):
        assert paid("--confirm-estimate", wrong, prices=prices).exit_code == 4
    assert paid("--pilot", prices=prices).exit_code == 4  # the pilot is no exception
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not er_runs() and not list((data_dir() / "lake").rglob("er/*.json"))


def test_above_one_thousand_calls_a_cheap_run_needs_the_confirmation_too(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    monkeypatch.setattr("robosearch.pipeline.er_caption._CONFIRM_CALLS", 5)
    enable_caption(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    estimate = last_line(paid("--dry-run", prices=prices), "confirm value: --confirm-estimate")
    assert float(estimate) < 1.0
    refused = paid(prices=prices)
    assert refused.exit_code == 4 and "above $1 or 1,000 calls" in refused.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


@pytest.mark.parametrize(
    "argv",
    [
        ["--mock", "--batch"],
        ["--max-usd", "0"],
        ["--max-usd", "nan"],
        ["--max-usd", "inf"],
        ["--max-polls", "3"],
        ["--index-name", "bad name!"],
    ],
)
def test_run_usage_errors_exit_2(lake: TinyLake, argv: list[str]) -> None:
    result = er(
        "caption", "run", *([] if "--index-name" in argv else ["--index-name", RUN_ID]), *argv
    )
    assert result.exit_code == 2, result.output


# ================================================================================ run: paid, mocked
def test_the_confirmed_run_builds_the_reasoner_with_the_request_options_then_stores(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices, value = dear_setup(tmp_path, monkeypatch)
    mock = api_like()
    built = spy_reasoner(monkeypatch, mock)
    result = paid("--confirm-estimate", value, prices=prices)
    assert result.exit_code == 0, result.output
    [(task, _row)] = built
    assert task == TASK
    assert len(mock.requests) == N_SEGMENTS
    # ADR-0023 A-28: the request itself carries the options of caption.yaml and the registered
    # answer schema (the row's own thinking level and caption cap are no longer injected)
    cfg = ec.load_caption_config()
    assert all(r.thinking_level == cfg.thinking_level for r in mock.requests)
    assert all(r.max_output_tokens == int(cfg.max_output_tokens) for r in mock.requests)
    assert {s.__name__ for s in mock.schemas} == {"ERCaptionAnswer"}
    assert "confirmed by --confirm-estimate" in result.output
    assert f"called {N_SEGMENTS} (ok {N_SEGMENTS}, failed 0)" in result.output
    assert "post-check of this run: accepted 6, rejected 6" in result.output
    partition = last_line(result, "partition:")
    assert partition.startswith(f"{GPT}__er-cap-v1__")
    scope = data_dir() / "runs" / f"er-captions-{RUN_ID}" / "scope.jsonl"
    rows = [json.loads(x) for x in scope.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == N_SEGMENTS and [r["segment_id"] for r in rows] == sorted(
        r["segment_id"] for r in rows
    )
    assert str(data_dir()) not in scope.read_text(encoding="utf-8")
    again = paid(prices=prices)  # a stored segment costs nothing: nothing is asked, nothing built
    assert again.exit_code == 0 and "nothing to ask" in again.output
    assert len(mock.requests) == N_SEGMENTS and len(built) == 1
    assert sum(len(r.items) for r in records(partition)) == N_SEGMENTS


def test_a_cheap_run_needs_no_confirmation_and_obeys_max_usd_then_resumes(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_caption(tmp_path, monkeypatch)
    mock = api_like()
    spy_reasoner(monkeypatch, mock)
    total = {"v": 0.0}

    def spent(self: ApiGuard, task: str | None = None) -> float:
        total["v"] += 1.0
        return total["v"]

    monkeypatch.setattr(ApiGuard, "spent_usd", spent)
    prices = cheap(tmp_path)
    stopped = paid("--max-usd", "3", prices=prices)
    assert stopped.exit_code == 6, stopped.output
    assert "STOPPED: max_usd" in stopped.output and 0 < len(mock.requests) < N_SEGMENTS
    done = paid("--max-usd", "1000", prices=prices)
    assert done.exit_code == 0, done.output
    assert len(mock.requests) == N_SEGMENTS  # the stored segments were not asked again


def test_a_failed_segment_is_recorded_and_retried_only_on_request(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.schemas.errors import StructuredOutputError

    enable_caption(tmp_path, monkeypatch)
    mock = ScriptedCaptioner(
        (GOOD,), provider="gemini_api", model=GPT, tier=Tier.API, task=TASK,
        raises={0: StructuredOutputError("bad json", attempts=1)},
    )  # fmt: skip
    spy_reasoner(monkeypatch, mock)
    prices = cheap(tmp_path)
    first = paid(prices=prices)
    assert first.exit_code == 0, first.output
    assert f"ok {N_SEGMENTS - 1}, failed 1" in first.output and "--retry-failed" in first.output
    assert paid(prices=prices).output.count("nothing to ask") == 1  # a failed item is done
    retried = paid("--retry-failed", prices=prices)
    assert retried.exit_code == 0 and "called 1 (ok 1, failed 0)" in retried.output


def test_the_pilot_of_a_paid_run_prints_its_rate_and_exits_6_above_the_ceiling(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_caption(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    bad = ScriptedCaptioner(
        ("The UR5e arm reaches toward the box.",), provider="gemini_api", model=GPT,
        tier=Tier.API, task=TASK,
    )  # fmt: skip
    spy_reasoner(monkeypatch, bad)
    over = paid("--pilot", prices=prices)
    assert over.exit_code == 6, over.output
    assert "pilot of 12" in over.output
    assert "accepted by the post-check 0, not accepted 12" in over.output
    assert "rejection share 1 - 0/12 = 100.0%, ceiling 50%" in over.output
    assert "PILOT CEILING EXCEEDED" in over.output and "NOT requested" in over.output
    assert (data_dir() / "runs" / f"er-captions-{RUN_ID}-pilot" / "scope.jsonl").is_file()
    # the verdict is recomputed from the stored records, so a rerun (nothing to ask) says it again
    again = paid("--pilot", prices=prices)
    assert again.exit_code == 6 and "nothing to ask" in again.output
    assert "PILOT CEILING EXCEEDED" in again.output


def test_a_pilot_within_the_ceiling_exits_0(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_caption(tmp_path, monkeypatch)
    spy_reasoner(monkeypatch, api_like((GOOD,)))
    ok = paid("--pilot", prices=cheap(tmp_path))
    assert ok.exit_code == 0, ok.output
    assert "not accepted 0" in ok.output
    assert "rejection share 1 - 12/12 = 0.0%, ceiling 50%" in ok.output
    assert "pilot within the ceiling" in ok.output


def test_a_pilot_of_exactly_the_ceiling_is_not_above_it(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_caption(tmp_path, monkeypatch)
    spy_reasoner(monkeypatch, api_like((GOOD, "The UR5e arm reaches toward the box.")))
    half = paid("--pilot", prices=cheap(tmp_path))
    assert half.exit_code == 0, half.output  # 6 of 12: 50.0 percent is not MORE than 50 percent
    assert "rejection share 1 - 6/12 = 50.0%, ceiling 50%" in half.output


def test_failed_pilot_items_count_in_the_denominator_a39(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-0023 A-39: 1 - accepted / (ok + failed); 11 failed items and 1 accepted caption is
    91.7 percent (counting only the ok items it would have been 0 percent and passed)."""
    from robosearch.schemas.errors import StructuredOutputError

    enable_caption(tmp_path, monkeypatch)
    mock = ScriptedCaptioner(
        (GOOD,), provider="gemini_api", model=GPT, tier=Tier.API, task=TASK,
        raises={i: StructuredOutputError("bad json", attempts=1) for i in range(11)},
    )  # fmt: skip
    spy_reasoner(monkeypatch, mock)
    result = paid("--pilot", prices=cheap(tmp_path))
    assert result.exit_code == 6, result.output
    assert "ok 1, failed 11" in result.output
    assert "12 item(s) sent (ok 1, failed 11) of 12 segment(s)" in result.output
    assert "rejection share 1 - 1/12 = 91.7%, ceiling 50%" in result.output
    assert "PILOT CEILING EXCEEDED" in result.output


def test_the_a39_example_55_of_60_failed_is_above_the_ceiling(
    lake: TinyLake, monkeypatch: pytest.MonkeyPatch
) -> None:
    import typer

    verdict = cli_er._PilotVerdict(60, ok=5, failed=55, accepted=5)  # pyright: ignore[reportPrivateUsage]
    assert verdict.sent == 60 and verdict.rejected == 55 and verdict.not_sent == 0
    assert round(verdict.rate, 4) == round(1 - 5 / 60, 4) and verdict.exceeded
    monkeypatch.setattr(cli_er, "_pilot_verdict", const(verdict))
    cfg = ec.load_caption_config()
    selection = ec.select_caption_segments(lake.lake, lake.ids, cfg)
    with pytest.raises(typer.Exit) as excinfo:
        cli_er._check_pilot(lake.lake, cfg, "p", selection)  # pyright: ignore[reportPrivateUsage]
    assert excinfo.value.exit_code == 6
    # a segment that was never sent is outside the denominator
    partial = cli_er._PilotVerdict(60, ok=20, failed=0, accepted=20)  # pyright: ignore[reportPrivateUsage]
    assert partial.sent == 20 and partial.not_sent == 40 and partial.rate == 0.0
    assert not partial.exceeded


# ================================================================================== run: batch
def test_the_batch_is_checked_before_the_submit_then_runs_from_the_cache(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_caption(tmp_path, monkeypatch)
    prices = cheap(tmp_path)
    fake = FakeBatchClient(cost=5.0)
    monkeypatch.setattr(cli_er, "_make_batch", const(fake))
    refused = paid("--batch", prices=prices)
    assert refused.exit_code == 4 and fake.ran == [] and "caption batch" in refused.output
    assert not calls.reasoner and not calls.guard_calls
    order: list[str] = []

    class Ordered(FakeBatchClient):
        def run(self, items: Sequence[Any], *, max_polls: int | None = None) -> Any:
            order.append("batch.run")
            return super().run(items, max_polls=max_polls)

    ok = Ordered()
    mock = api_like()

    def make(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
        order.append("reasoner")
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", make)
    monkeypatch.setattr(cli_er, "_make_batch", const(ok))
    done = paid("--batch", prices=prices)
    assert done.exit_code == 0, done.output
    assert order == ["batch.run", "reasoner"] and ok.ran == [N_SEGMENTS]
    assert len(mock.requests) == N_SEGMENTS
    events = [
        json.loads(x)
        for x in (data_dir() / "runs" / f"er-captions-{RUN_ID}" / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [e for e in events if e["event"] == "batch_context"] == [
        {"event": "batch_context", "kind": "caption", "index_name": RUN_ID, "pilot": False,
         "retry_failed": False}
    ]  # fmt: skip


def test_the_batch_estimate_above_max_usd_submits_nothing(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_caption(tmp_path, monkeypatch)
    fake = FakeBatchClient(cost=0.5)
    monkeypatch.setattr(cli_er, "_make_batch", const(fake))
    result = paid("--batch", "--max-usd", "0.1", prices=cheap(tmp_path))
    assert result.exit_code == 4 and fake.ran == [] and "above --max-usd" in result.output
    assert not calls.reasoner


def test_a_pending_batch_job_is_incomplete(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_caption(tmp_path, monkeypatch)
    left = FakeBatchClient(uncached_after_run=2)
    monkeypatch.setattr(cli_er, "_make_batch", const(left))
    after = paid("--batch", prices=cheap(tmp_path))
    assert after.exit_code == 6 and "2 request(s) are not cached after the import" in after.output
    assert not calls.reasoner


def test_the_batch_request_of_a_segment_is_the_one_the_interactive_call_builds(
    lake: TinyLake, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The interactive pass after a batch import is a $0 cache hit only if both build one key
    (ADR-0023 A-28: ``reason_json_detailed`` with the registered ``ERCaptionAnswer``)."""
    from robosearch.pipeline.vlm_captioner import LakeKeyframeMedia
    from robosearch.providers.gemini_robotics import GeminiRobotics, request_cache_key
    from robosearch.schemas.er import ERCaptionAnswer

    class Stop(Exception):
        pass

    captured: list[Any] = []

    def fake_run(self: object, request: Any, schema: object, retries: int, timeout: object) -> Any:
        captured.append((request, schema))
        raise Stop

    monkeypatch.setattr(GeminiRobotics, "_run", fake_run)
    cfg = ec.load_caption_config()
    provider = GeminiRobotics(
        task=TASK, model=GPT, guard=cast("Any", object()), settings=get_settings(),
    )  # fmt: skip
    selection = ec.select_caption_segments(lake.lake, lake.ids, cfg)
    target = selection.targets[0]
    doc = next(
        d
        for d in cast(
            "Any", AnnotationStore(lake.lake).read(target.episode_id)
        ).to_placeholder_documents(lake.lake)
        if d.segment_id == target.segment_id
    )
    stream = LakeKeyframeMedia(lake.lake).open_stream(target.episode_id, cfg.camera)
    assert stream is not None
    events = ec.LakeCaptionEvents(lake.lake).event_times_sec(target.episode_id)
    planned = ec.plan_caption_request(doc, events, stream, cfg)
    with pytest.raises(Stop):
        provider.reason_json_detailed(planned.request, ERCaptionAnswer)
    theirs, schema = captured[0]
    assert schema is ERCaptionAnswer
    key = request_cache_key(theirs)
    assert key == provider.cache_key(planned.request, ERCaptionAnswer)
    items, skipped = cli_er._caption_batch_items(  # pyright: ignore[reportPrivateUsage]
        lake.lake,
        selection,
        cfg,
        cli_er._api_info(GPT, TASK),  # pyright: ignore[reportPrivateUsage]
        retry_failed=False,
    )
    assert len(items) == N_SEGMENTS and not skipped
    assert all(i.schema is ERCaptionAnswer for i in items)
    assert key in {request_cache_key(i.request) for i in items}
    mine = next(i.request for i in items if request_cache_key(i.request) == key)
    assert mine.prompt == theirs.prompt and mine.frame_labels == theirs.frame_labels
    assert mine.frame_texts == theirs.frame_texts and mine.schema_name == "ERCaptionAnswer"


def test_collect_rebuilds_the_items_of_a_caption_job_from_its_context(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch, task=TASK)
    token = ledger.reserve("batches/jc")
    context = {"kind": "caption", "index_name": RUN_ID, "pilot": False, "retry_failed": False}
    write_manifest(f"er-captions-{RUN_ID}", token.rid, "batches/jc", context)
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    result = er("batch", "collect", "--job", token.rid, "--allow-api")
    assert result.exit_code == 0, result.output
    assert built[0][0] == TASK and runner.resumed[0][:2] == ("batches/jc", N_SEGMENTS)
    assert "wrong-kind" not in result.output
    bad = Ledger(tmp_path, monkeypatch, task="er_judge").reserve("batches/jx")
    write_manifest("er-captions-x", bad.rid, "batches/jx", context)
    mismatch = er("batch", "collect", "--job", bad.rid, "--allow-api")
    assert mismatch.exit_code == 1 and "does not belong to task" in mismatch.output


# ======================================================================== run --mock and report
def test_a_mock_run_needs_no_key_no_price_no_ledger_and_is_resumable(
    lake: TinyLake, calls: Calls
) -> None:
    result = caption("--mock")
    assert result.exit_code == 0, result.output
    assert "mock caption run (no key, no ledger, no network)" in result.output
    assert "no price needed (mock or local tier): $0" in result.output
    assert f"called {N_SEGMENTS} (ok {N_SEGMENTS}, failed 0)" in result.output
    partition = last_line(result, "partition:")
    assert partition.startswith("mock__er-cap-v1__")
    again = caption("--mock")
    assert again.exit_code == 0 and f"{N_SEGMENTS} done before, called 0" in again.output
    assert not (data_dir() / ".cache" / "api_ledger.jsonl").exists()
    assert not er_runs()  # a mock run keeps no run directory
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_a_mock_dry_run_writes_nothing(lake: TinyLake) -> None:
    result = caption("--mock", "--dry-run")
    assert result.exit_code == 0, result.output
    assert (
        f"{N_SEGMENTS} to call" in result.output and "dry run: no request was sent" in result.output
    )
    assert not list((data_dir() / "lake").rglob("er/*.json"))


def test_the_report_has_a_stable_digest_and_prints_rules_counts_and_the_identity(
    lake: TinyLake, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    monkeypatch.setattr(cli_er, "_make_mock_captioner", lambda: ScriptedCaptioner())
    run = caption("--mock")
    assert run.exit_code == 0, run.output
    partition = last_line(run, "partition:")
    first = er("caption", "report", "--partition", partition, "--index-name", RUN_ID)
    assert first.exit_code == 0, first.output
    out = first.output
    assert f"{N_SEGMENTS} segment(s) in scope" in out and "3 of 3 episode(s) with a record" in out
    assert "checked 12, accepted 6, rejected 6 (rate 50.0%)" in out
    assert "hard contradictions 6" in out and "rule R" in out
    assert "overlay identity: model scripted, prompt er-cap-v1" in out
    digest = last_line(first, "report digest:")
    assert len(digest) == 64
    again = er("caption", "report", "--partition", partition, "--index-name", RUN_ID)
    assert last_line(again, "report digest:") == digest
    as_json = json.loads(
        er("caption", "report", "--partition", partition, "--index-name", RUN_ID, "--json").output
    )
    assert as_json["digest"] == digest and as_json["n_scope"] == N_SEGMENTS
    assert as_json["overlay"]["post_check"]["accepted"] == 6
    assert as_json["overlay"]["post_check"]["rejected_by_rule"]
    assert str(data_dir()) not in json.dumps(as_json) and "file://" not in json.dumps(as_json)
    pilot = er("caption", "report", "--partition", partition, "--index-name", RUN_ID, "--pilot",
               "--json")  # fmt: skip
    assert json.loads(pilot.output)["pilot"] is True
    # the report builds no provider, no guard and writes nothing
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / "reports").exists()


def test_report_errors(lake: TinyLake) -> None:
    assert er("caption", "report").exit_code == 2  # --partition is required
    assert er("caption", "report", "--partition", "nonsense").exit_code == 2
    unknown = er("caption", "report", "--partition", f"{GPT}__er-cap-v1__deadbeef",
                 "--index-name", RUN_ID)  # fmt: skip
    assert unknown.exit_code == 1 and "no record" in unknown.output
    foreign = er("caption", "report", "--partition", f"{GPT}__erb-v1__deadbeef",
                 "--index-name", RUN_ID)  # fmt: skip
    assert foreign.exit_code == 1


# ================================================================================= the pilot, mock
def test_the_mock_pilot_above_the_ceiling_exits_6_and_prints_the_rate(lake: TinyLake) -> None:
    result = caption("--mock", "--pilot")
    assert result.exit_code == 6, result.output
    # the stock ER mock answers through reason_json: the post-check rejects 11 of the 12 captions
    assert "rejection share 1 - 1/12 = 91.7%, ceiling 50%" in result.output
    assert "PILOT CEILING EXCEEDED" in result.output
    assert "partition: mock__er-cap-v1__" in result.output


def test_the_mock_pilot_within_the_ceiling_exits_0(
    lake: TinyLake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_er, "_make_mock_captioner", lambda: ScriptedCaptioner((GOOD,)))
    result = caption("--mock", "--pilot")
    assert result.exit_code == 0, result.output
    assert "rejection share 1 - 12/12 = 0.0%, ceiling 50%" in result.output


# ================================================== mock run, report, then the overlay index
def test_a_mock_run_then_the_report_then_the_overlay_index_without_any_key(
    lake: TinyLake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    from robosearch.cli import app

    monkeypatch.setattr(cli_er, "_make_mock_captioner", lambda: ScriptedCaptioner())
    use_mock_providers(tmp_path, monkeypatch)
    run = caption("--mock")
    assert run.exit_code == 0, run.output
    partition = last_line(run, "partition:")
    report = er("caption", "report", "--partition", partition, "--index-name", RUN_ID)
    assert report.exit_code == 0 and "accepted 6" in report.output
    digest = last_line(report, "report digest:")

    from typer.testing import CliRunner

    def refuse(self: ApiGuard, *args: object, **kwargs: object) -> None:
        raise AssertionError("no guard may be built")

    monkeypatch.setattr(ApiGuard, "__init__", refuse)
    overlay = CliRunner().invoke(
        app, ["index", "--run-id", RUN_ID, "--caption-overlay", f"er:{partition}", "--json"]
    )
    assert overlay.exit_code == 0, overlay.output
    payload = json.loads(overlay.stdout)
    assert payload["index"]["index_name"] == f"{RUN_ID}-er"
    assert payload["apply"]["overlaid"] == 6 and payload["identity"]["partition_id"] == partition
    sidecar = json.loads(
        (get_settings().index_dir / f"{RUN_ID}-er" / "index_build.json").read_text(encoding="utf-8")
    )
    assert sidecar["er_caption_overlay"]["captions"] == 6
    # the report is unchanged by building the index (the records are read, never written)
    after = er("caption", "report", "--partition", partition, "--index-name", RUN_ID)
    assert last_line(after, "report digest:") == digest
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (data_dir() / ".cache" / "api_ledger.jsonl").exists()
