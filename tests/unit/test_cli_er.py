"""``robosearch er``: the ER-Sim-Bench commands of ``cli_er.py`` (ADR-0023 D-6, D-7; task P7-A4).

Hermetic: the lake, the catalog, the stored frames and the ground truth are the synthetic worlds of
``tests/unit/pipeline/test_er_bench.py`` (its ``rig`` fixture is reused); the paid provider, the
guard's price table and the batch client are replaced or pointed at files under ``tmp_path``; the
real repository price file is never read. No network, no key, no model, no ffmpeg dependency (the
decoder probe degrades to ``unavailable``).

Every exit code of the module is exercised: 0 (done), 1 (error), 2 (usage), 3 (no price), 4 (above
$1 or 1,000 calls without the user's confirmation), 5 (refused: api not allowed / row not enabled),
6 (incomplete: ``--max-usd``, batch pending or unanswered).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner, Result

from robosearch import cli_er
from robosearch.cli import app
from robosearch.pipeline._er.scoring import BENCH_CAPABILITIES
from robosearch.pipeline.er_bench import EXIT_NEEDS_CONFIRMATION, EXIT_NO_PRICE, SampleCandidate
from robosearch.providers.api_guard import ApiGuard
from robosearch.providers.base import ProviderInfo
from robosearch.providers.gemini_batch import (
    BatchDryRun,
    BatchImportError,
    BatchImportReport,
    BatchJobInfo,
    BatchRunReport,
    JobState,
)
from robosearch.providers.mock_er import MockEmbodiedReasoner
from robosearch.settings import Tier, clear_settings_cache
from tests.unit.pipeline.test_er_bench import (
    GPT,
    BatchReasoner,
    Rig,
    cfg,  # noqa: F401  (a fixture of the rig)  # pyright: ignore[reportUnusedImport]
    make_oracle,
    rig,  # noqa: F401  (the fixture)  # pyright: ignore[reportUnusedImport]
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
runner = CliRunner()
INDEX = "bench-diverse"
CALL_GUARDS = (
    "call",
    "acquire_reservation",
    "acquire_batch_reservation",
    "record",
    "charge_batch_usage",
    "settle_batch",
)


def er(*args: str) -> Result:
    return runner.invoke(app, ["er", *args])


def last_line(result: Result, prefix: str) -> str:
    lines = [ln for ln in result.output.splitlines() if ln.strip().startswith(prefix)]
    assert lines, (prefix, result.output)
    return lines[-1].strip()[len(prefix) :].strip()


def const(value: object) -> Callable[..., Any]:
    """A replacement seam that ignores its arguments and returns ``value``."""

    def seam(*args: object, **kwargs: object) -> object:
        del args, kwargs
        return value

    return seam


def dump(doc: object) -> str:
    return yaml.safe_dump(doc)  # pyright: ignore[reportUnknownMemberType]


# ================================================================================ wiring
class ApiLikeMock(MockEmbodiedReasoner):
    """The ER mock wearing the identity of the paid provider (same partition as ``GeminiRobotics``:
    ``gemini_api`` / the ER model / no revision), so that a second paid run finds its records."""

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="gemini_api", model=GPT, revision=None, tier=Tier.API, task="er_bench"
        )


class ApiLikeBatchMock(BatchReasoner):
    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="gemini_api", model=GPT, revision=None, tier=Tier.API, task="er_bench"
        )


class Calls:
    """What the patched paid pieces were asked; the refusal tests assert it stays empty."""

    def __init__(self) -> None:
        self.reasoner: list[str] = []
        self.batch: list[str] = []
        self.guard_calls: list[str] = []


@pytest.fixture
def wired(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> Rig:  # noqa: F811
    """The seams of ``cli_er`` pointed at the rig's synthetic lake (no catalog, no render)."""
    scenario_of = {e: s for s, ids in rig.sample.ranked.items() for e in ids}
    pool = [
        SampleCandidate(e, scenario_of[e], dict(rig.sample.strata[e]))
        for e in rig.sample.episode_ids
    ]
    strata = rig.sample.report_strata(rig.cfg.sample.report_dimensions)

    def strata_reader(lake: object, config: object) -> Callable[[Sequence[str]], dict[str, Any]]:
        del lake, config
        return lambda ids: {e: strata[e] for e in ids}

    monkeypatch.setattr(cli_er, "_open_lake", const(rig.lake))
    monkeypatch.setattr(cli_er, "_candidates", const(pool))
    monkeypatch.setattr(cli_er, "_pairs", const(rig.pairs))
    monkeypatch.setattr(cli_er, "_make_source", const(rig.source))
    monkeypatch.setattr(cli_er, "_make_t0", const(_fake_t0(rig)))
    monkeypatch.setattr(cli_er, "_strata_reader", strata_reader)
    return rig


def _fake_t0(rig: Rig) -> Any:  # noqa: F811
    from tests.unit.pipeline.test_er_bench import FakeT0

    return FakeT0(rig.world)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    """Record (and refuse) every paid construction and every guard call."""
    seen = Calls()

    def no_reasoner(*args: object, **kwargs: object) -> Any:
        seen.reasoner.append("built")
        raise AssertionError("a reasoner must not be built here")

    def no_batch(*args: object, **kwargs: object) -> Any:
        seen.batch.append("built")
        raise AssertionError("a batch runner must not be built here")

    monkeypatch.setattr(cli_er, "_make_reasoner", no_reasoner)
    monkeypatch.setattr(cli_er, "_make_batch", no_batch)
    for name in CALL_GUARDS:

        def refuse(*args: object, _name: str = name, **kwargs: object) -> Any:
            seen.guard_calls.append(_name)
            raise AssertionError(f"ApiGuard.{_name} must not be called here")

        monkeypatch.setattr(ApiGuard, name, refuse)
    return seen


def write_prices(
    tmp_path: Path,
    *,
    model: str = GPT,
    input_usd: float | None = 1.0,
    output_usd: float = 5.0,
    batch_factor: float | None = None,
    name: str = "prices.yaml",
) -> Path:
    """A price file under ``tmp_path`` (test numbers, never the repository file)."""
    models: dict[str, Any] = {}
    if input_usd is not None:
        entry: dict[str, float] = {
            "input_usd_per_mtok": input_usd,
            "output_usd_per_mtok": output_usd,
        }
        if batch_factor is not None:
            entry["batch_factor"] = batch_factor
        models[f"gemini_api/{model}"] = entry
    path = tmp_path / name
    path.write_text(dump({"models": models}), encoding="utf-8")
    return path


def enable_er_bench(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, model: str = GPT, budget: float = 45.0
) -> None:
    """A providers config with an ``er_bench`` row (the repository file is copied, not edited)."""
    doc = yaml.safe_load((REPO / "configs" / "providers.yaml").read_text(encoding="utf-8"))
    doc["er_bench"] = {
        "tier": "api",
        "provider": "gemini_api",
        "model": model,
        "budget_usd": budget,
    }
    path = tmp_path / "providers-er.yaml"
    path.write_text(dump(doc), encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(path))
    clear_settings_cache()


LOCAL_ROW: dict[str, Any] = {
    "tier": "local",
    "provider": "mlx_local",
    "model": "mlx-community/Qwen2-VL-2B-Instruct-4bit",
    "revision": "01af461cdb9574acc09084a0ef94e216e142b085",
    "extra": {"max_new_tokens": 1024},
}


def api_row(model: str = GPT, budget: float = 45.0) -> dict[str, Any]:
    return {"tier": "api", "provider": "gemini_api", "model": model, "budget_usd": budget}


def enable_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: dict[str, dict[str, Any]],
    *,
    name: str = "providers-rows.yaml",
    drop: Sequence[str] = (),
) -> None:
    """A providers config with the given rows (the repository file is copied, not edited).

    ``drop`` removes rows of the committed file, so that a test about an absent row does not depend
    on which Phase 7 rows the repository enables (the rows are enabled since P7-03c)."""
    doc = yaml.safe_load((REPO / "configs" / "providers.yaml").read_text(encoding="utf-8"))
    for task in drop:
        doc.pop(task, None)
    doc.update(rows)
    path = tmp_path / name
    path.write_text(dump(doc), encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(path))
    clear_settings_cache()


def expected_calls(rig: Rig, *, pilot: bool = False) -> int:  # noqa: F811
    ids = rig.sample.pilot_ids if pilot else rig.sample.episode_ids
    return rig.expected_calls(ids) + (0 if pilot else len(rig.pairs))


# ======================================================================== the module itself
def test_exit_codes_match_the_bench_module() -> None:
    assert cli_er.EXIT_NO_PRICE == EXIT_NO_PRICE == 3
    assert cli_er.EXIT_NEEDS_CONFIRMATION == EXIT_NEEDS_CONFIRMATION == 4
    codes = [
        cli_er.EXIT_OK, cli_er.EXIT_ERROR, cli_er.EXIT_USAGE, cli_er.EXIT_NO_PRICE,
        cli_er.EXIT_NEEDS_CONFIRMATION, cli_er.EXIT_REFUSED, cli_er.EXIT_INCOMPLETE,
    ]  # fmt: skip
    assert codes == [0, 1, 2, 3, 4, 5, 6]


def test_help_lists_the_group_and_every_command_documents_its_exit_codes() -> None:
    assert "er" in runner.invoke(app, ["--help"]).output
    top = er("--help").output
    for name in ("dry-run", "bench", "batch", "judge", "audit", "caption"):
        assert name in top
    for argv in (
        ("dry-run", "--help"),
        ("bench", "run", "--help"),
        ("bench", "report", "--help"),
        ("batch", "status", "--help"),
        ("batch", "collect", "--help"),
        ("batch", "release", "--help"),
        ("judge", "run", "--help"),
        ("judge", "report", "--help"),
        ("audit", "run", "--help"),
        ("audit", "report", "--help"),
        ("caption", "dry-run", "--help"),
        ("caption", "run", "--help"),
        ("caption", "report", "--help"),
    ):
        out = er(*argv).output
        assert "Exit codes" in out, argv
    run_help = er("bench", "run", "--help").output
    for flag in (
        "--pilot",
        "--batch",
        "--mock",
        "--max-usd",
        "--retry-failed",
        "--confirm-estimate",
    ):
        assert flag in run_help
    assert (
        "--ablation" in er("dry-run", "--help").output
        and "--pilot" in er("dry-run", "--help").output
    )


def test_importing_the_module_is_cheap_and_it_stays_above_the_other_layers() -> None:
    probe = (
        "import sys, robosearch.cli_er\n"
        "heavy = [m for m in ('numpy', 'mujoco', 'torch', 'zarr', 'robosearch.pipeline',\n"
        "                     'robosearch.providers', 'robosearch.storage') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False, timeout=120
    )
    assert done.returncode == 0, done.stderr
    tree = ast.parse((REPO / "src" / "robosearch" / "cli_er.py").read_text(encoding="utf-8"))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "robosearch.cli" not in imported  # the layers contract puts cli above this module
    assert not {m for m in imported if m.split(".")[0] in {"dotenv", "google", "openai", "httpx"}}
    # no command reads the environment or the key itself (only Settings and the provider do)
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"environ", "getenv", "gemini_api_key", "get_secret_value"}


# ================================================================================== dry-run
def test_dry_run_without_a_price_entry_says_so_and_exits_3(
    wired: Rig, tmp_path: Path, calls: Calls
) -> None:
    result = er("dry-run", "--task", "bench", "--index-name", INDEX,
                "--prices", str(write_prices(tmp_path, input_usd=None)))  # fmt: skip
    assert result.exit_code == 3 == EXIT_NO_PRICE
    assert "NO PRICE ENTRY" in result.output and "configs/api_prices.yaml" in result.output
    assert "no request was sent" in result.output
    assert f"gemini_api/{GPT}" in result.output
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_dry_run_with_a_price_entry_prints_calls_tokens_and_usd(
    wired: Rig, tmp_path: Path, calls: Calls
) -> None:
    prices = write_prices(tmp_path, input_usd=1.0, output_usd=5.0, batch_factor=0.5)
    result = er("dry-run", "--task", "bench", "--index-name", INDEX, "--prices", str(prices))
    assert result.exit_code == 0, result.output
    total = expected_calls(wired)
    out = result.output
    assert f"{total} request(s)" in out and f"{total} to call" in out
    assert "tokens (estimate, tokens.yaml)" in out and "estimated cost: $" in out
    assert "batch factor 0.5" in out and "prices sha256" in out
    digest = hashlib.sha256(prices.read_bytes()).hexdigest()[:8]
    assert digest in out  # the digest of the table that priced the run
    assert "confirm value (interactive run): --confirm-estimate" in out
    assert "confirm value (--batch run, expected" in out  # both figures, labelled (NIT 4)
    assert "no request was sent and nothing was written" in out
    assert "sample digest" in out and "bench-diverse" in out
    # a dry run builds no provider, no guard call, and writes nothing under the data dir
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    data = Path(os.environ["ROBOSEARCH_DATA_DIR"])
    assert not (data / "runs").exists()
    assert not list(wired.root.rglob("*.json")) or all(
        "/er/" not in str(p) for p in wired.root.rglob("*.json")
    )


def test_dry_run_takes_the_model_from_the_er_bench_row_else_from_er_model_id(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = write_prices(tmp_path)
    # the `er_bench` row is enabled in the committed file since P7-03c: drop it so that the
    # fallback to `ER_MODEL_ID` (no providers row at all) is still what this first case proves
    enable_rows(tmp_path, monkeypatch, {}, name="no-bench-row.yaml", drop=("er_bench",))
    plain = er("dry-run", "--index-name", INDEX, "--prices", str(prices))
    assert plain.exit_code == 0 and f"gemini_api/{GPT}" in plain.output  # no providers row at all
    custom = "er-row-model"
    enable_er_bench(tmp_path, monkeypatch, model=custom)
    priced = write_prices(tmp_path, model=custom, name="prices-row.yaml")
    row = er("dry-run", "--index-name", INDEX, "--prices", str(priced))
    assert row.exit_code == 0 and f"gemini_api/{custom}" in row.output
    # the row's model has no entry in the first file: the dry run reports it and exits 3
    assert er("dry-run", "--index-name", INDEX, "--prices", str(prices)).exit_code == 3


def test_dry_run_json_pilot_and_ablation(wired: Rig, tmp_path: Path) -> None:
    prices = str(write_prices(tmp_path))
    full = json.loads(er("dry-run", "--index-name", INDEX, "--prices", prices, "--json").output)
    pilot = json.loads(
        er("dry-run", "--index-name", INDEX, "--prices", prices, "--pilot", "--json").output
    )
    assert full["n_to_call"] == expected_calls(wired) and full["exit_code"] == 0
    assert pilot["n_to_call"] == expected_calls(wired, pilot=True)
    assert pilot["partition_id"] == full["partition_id"]  # the pilot reuses the base partition
    assert full["price"]["input_usd_per_mtok"] == 1.0 and full["cost_expected_usd"] > 0
    thinking = json.loads(
        er("dry-run", "--index-name", INDEX, "--prices", prices,
           "--ablation", "thinking_high", "--json").output
    )  # fmt: skip
    assert thinking["spec_name"] == "thinking_high"
    assert thinking["partition_id"] != full["partition_id"]  # an ablation is its own partition
    assert 0 < thinking["n_to_call"] < full["n_to_call"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--task", "judge"],
        ["--task", "audit"],
        ["--task", "media"],
        ["--task", "nonsense"],
        ["--pilot", "--ablation", "thinking_high"],
        ["--ablation", "no-such-ablation"],
        ["--index-name", "bad name!"],
    ],
)
def test_dry_run_usage_errors_exit_2(wired: Rig, tmp_path: Path, argv: list[str]) -> None:
    base = ["dry-run", "--index-name", INDEX, "--prices", str(write_prices(tmp_path))]
    result = er(*base, *argv)
    assert result.exit_code == 2, result.output


def test_dry_run_needs_an_index_name_and_a_readable_price_file(wired: Rig, tmp_path: Path) -> None:
    assert er("dry-run").exit_code == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("models: [not, a, mapping]", encoding="utf-8")
    result = er("dry-run", "--index-name", INDEX, "--prices", str(bad))
    assert result.exit_code == 1 and "error:" in result.output
    assert (
        er("dry-run", "--index-name", INDEX, "--prices", str(tmp_path / "missing.yaml")).exit_code
        == 1
    )


def test_dry_run_of_another_corpus_name_overrides_the_corpus(wired: Rig, tmp_path: Path) -> None:
    result = er(
        "dry-run", "--index-name", "bench-diverse-tiny", "--prices", str(write_prices(tmp_path))
    )
    assert result.exit_code == 0 and "corpus bench-diverse-tiny" in result.output


# ============================================================================== run --mock
def run_mock(*extra: str) -> Result:
    return er("bench", "run", "--mock", "--index-name", INDEX, *extra)


def test_mock_run_then_report_scores_perfectly_with_a_stable_digest(wired: Rig) -> None:
    result = run_mock()
    assert result.exit_code == 0, result.output
    total = expected_calls(wired)
    assert f"calls {total} (ok {total}, failed 0)" in result.output
    assert f"counterfactual pairs {len(wired.pairs)}/{len(wired.pairs)}" in result.output
    assert "ground-truth oracle" in result.output
    partition = last_line(result, "partition:")
    first = er("bench", "report", "--partition", partition)
    assert first.exit_code == 0, first.output
    digest = last_line(first, "report digest:")
    reports = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "reports" / "p7" / "er-bench" / partition
    raw = (reports / "report.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest and (reports / "report.md").is_file()
    data = json.loads(raw)
    assert data["inputs"]["items_failed"] == 0
    for cap in (*BENCH_CAPABILITIES, "moment_mp4"):
        cell = data["capabilities"][cap]["metrics"]["primary"]["overall"]
        assert cell["n_units"] > 0 and cell["rate"] == 1.0, (cap, cell)
    # the counterfactual truth and the sample were found in the run directory
    assert "no counterfactual truth" not in first.output and "no sample.json" not in first.output
    # a second report of the same records is the same bytes (and may rewrite its files)
    again = er("bench", "report", "--partition", partition)
    assert again.exit_code == 0 and last_line(again, "report digest:") == digest
    assert (reports / "report.json").read_bytes() == raw
    as_json = json.loads(er("bench", "report", "--partition", partition, "--json").output)
    assert as_json["digest"] == digest and as_json["counterfactual_truth"] is True
    assert as_json["files"]["json"] == f"p7/er-bench/{partition}/report.json"


def test_mock_run_resumes_and_the_run_directory_is_clean(wired: Rig) -> None:
    first = run_mock()
    again = run_mock()
    assert first.exit_code == again.exit_code == 0
    assert "calls 0 (ok 0, failed 0)" in again.output  # nothing is asked twice
    assert f"{wired.sample.episode_ids.__len__()} done before" in again.output
    run_dir = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs" / "er-bench-bench-diverse-full-mock"
    names = sorted(p.name for p in run_dir.iterdir())
    assert {"sample.json", "cf_truth.json", "manifest.jsonl", "plan-full.json"} <= set(names)
    for path in run_dir.iterdir():
        text = path.read_text(encoding="utf-8")
        assert str(wired.root) not in text and str(os.environ["ROBOSEARCH_DATA_DIR"]) not in text


def test_mock_pilot_and_run_id(wired: Rig) -> None:
    result = run_mock("--pilot", "--run-id", "smoke-1")
    assert result.exit_code == 0, result.output
    assert f"calls {expected_calls(wired, pilot=True)}" in result.output
    run_dir = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs" / "er-bench-smoke-1"
    assert (run_dir / "plan-pilot.json").is_file() and not (run_dir / "cf_truth.json").exists()
    full = run_mock()  # the full run reuses the pilot's records (same base partition)
    assert f"calls {expected_calls(wired) - expected_calls(wired, pilot=True)}" in full.output


def test_mock_blind_does_not_score_perfectly(wired: Rig) -> None:
    result = run_mock("--mock-blind")
    assert result.exit_code == 0 and "blind hash-seeded answers" in result.output
    partition = last_line(result, "partition:")
    assert er("bench", "report", "--partition", partition).exit_code == 0
    path = (
        Path(os.environ["ROBOSEARCH_DATA_DIR"])
        / "reports" / "p7" / "er-bench" / partition / "report.json"
    )  # fmt: skip
    data = json.loads(path.read_text(encoding="utf-8"))
    rates = [
        data["capabilities"][c]["metrics"]["primary"]["overall"]["rate"] for c in BENCH_CAPABILITIES
    ]
    assert any(r is not None and r < 1.0 for r in rates), rates


def test_mock_never_builds_a_provider_or_touches_the_ledger(wired: Rig, calls: Calls) -> None:
    assert run_mock().exit_code == 0
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    ledger = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / ".cache" / "api_ledger.jsonl"
    assert not ledger.exists()


def test_mock_of_another_corpus_is_allowed_but_a_paid_run_is_not(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    assert run_mock("--pilot").exit_code == 0
    other = er("bench", "run", "--mock", "--pilot", "--index-name", "bench-diverse-tiny")
    assert other.exit_code == 0 and "corpus bench-diverse-tiny" in other.output
    enable_er_bench(tmp_path, monkeypatch)
    paid = er("bench", "run", "--allow-api", "--index-name", "bench-diverse-tiny",
              "--prices", str(write_prices(tmp_path)))  # fmt: skip
    assert paid.exit_code == 2 and "paid benchmark is defined on" in paid.output
    assert not calls.reasoner and not calls.guard_calls


@pytest.mark.parametrize(
    "argv",
    [
        ["--mock", "--batch"],
        ["--mock-blind"],
        ["--interactive-fallback"],
        ["--batch", "--interactive-fallback"],  # the fallback pass needs an explicit --max-usd
        ["--mock", "--max-usd", "0"],
        ["--mock", "--max-usd", "-1"],
        ["--mock", "--max-usd", "nan"],  # nan <= 0 is False: it used to pass and never cap
        ["--mock", "--max-usd", "inf"],
        ["--mock", "--max-usd", "-inf"],
        ["--mock", "--pilot", "--ablation", "thinking_high"],
        ["--mock", "--run-id", "bad id"],
        ["--ablation", "local_baseline", "--batch"],
        ["--ablation", "local_baseline", "--max-usd", "1"],
        ["--ablation", "local_baseline", "--confirm-estimate", "1"],
    ],
)
def test_run_usage_errors_exit_2(wired: Rig, argv: list[str]) -> None:
    result = er("bench", "run", "--index-name", INDEX, *argv)
    assert result.exit_code == 2, result.output
    assert er("bench", "run", "--mock").exit_code == 2  # --index-name is required


# =============================================================================== paid refusals
def test_a_paid_run_is_refused_without_allow_api(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    prices = str(write_prices(tmp_path, input_usd=0.001, output_usd=0.001))
    for extra in ([], ["--batch"], ["--pilot"]):
        result = er("bench", "run", "--index-name", INDEX, "--prices", prices, *extra)
        assert result.exit_code == 5 == cli_er.EXIT_REFUSED, result.output
        assert "refused" in result.output and "api" in result.output.lower()
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs").exists()


def test_the_global_allow_api_option_allows_the_api_tier_too(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "0")  # monkeypatch undoes the option's export
    enable_rows(tmp_path, monkeypatch, {}, drop=("er_bench",))
    result = runner.invoke(
        app, ["--allow-api", "er", "bench", "run", "--index-name", INDEX,
              "--prices", str(write_prices(tmp_path))]
    )  # fmt: skip
    assert result.exit_code == 5 and "er_bench row is not enabled" in result.output  # past the flag
    assert not calls.reasoner and not calls.guard_calls


def test_the_environment_flag_allows_the_api_tier_too(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")
    clear_settings_cache()
    result = er(
        "bench",
        "run",
        "--index-name",
        INDEX,
        "--prices",
        str(write_prices(tmp_path, input_usd=None)),
    )
    assert result.exit_code == 3, result.output  # allowed, then stopped by the missing price
    assert not calls.reasoner and not calls.guard_calls


def test_a_paid_run_without_the_er_bench_row_prints_the_documented_message(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_rows(tmp_path, monkeypatch, {}, drop=("er_bench",))
    result = er("bench", "run", "--allow-api", "--index-name", INDEX,
                "--prices", str(write_prices(tmp_path)))  # fmt: skip
    assert result.exit_code == 5
    assert "er_bench row is not enabled in configs/providers.yaml (P7-03c)" in result.output
    assert "ROBOSEARCH_ALLOW_API" not in os.environ  # --allow-api was scoped to the command
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_with_the_committed_rows_enabled_the_paid_run_order_still_holds(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    """The real committed providers config (rows enabled) with an explicit empty price file: the
    dry run stops at the missing price (3) and a paid run without ``--allow-api`` is refused (5),
    before anything is built, reserved or sent. The shipped ``configs/api_prices.yaml`` is the
    user's file and may hold real entries, so this test never depends on its content."""
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(REPO / "configs" / "providers.yaml"))
    monkeypatch.delenv("ROBOSEARCH_ALLOW_API", raising=False)
    clear_settings_cache()
    committed = yaml.safe_load((REPO / "configs" / "providers.yaml").read_text(encoding="utf-8"))
    assert committed["er_bench"]["tier"] == "api"  # the row is enabled in the repository
    no_prices = str(write_prices(tmp_path, input_usd=None))  # an empty "models" mapping
    dry = er("dry-run", "--task", "bench", "--index-name", INDEX, "--prices", no_prices)
    assert dry.exit_code == 3 == EXIT_NO_PRICE, dry.output
    assert "NO PRICE ENTRY" in dry.output and "no request was sent" in dry.output
    refused = er("bench", "run", "--index-name", INDEX, "--prices", no_prices)
    assert refused.exit_code == 5 == cli_er.EXIT_REFUSED, refused.output
    assert "refused" in refused.output and "api" in refused.output.lower()
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs").exists()


def test_a_paid_run_of_a_mock_tier_row_is_refused(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    doc = yaml.safe_load((REPO / "configs" / "providers.yaml").read_text(encoding="utf-8"))
    doc["er_bench"] = {"tier": "mock", "provider": "mock"}
    path = tmp_path / "providers-mock-er.yaml"
    path.write_text(dump(doc), encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(path))
    clear_settings_cache()
    result = er("bench", "run", "--allow-api", "--index-name", INDEX)
    assert result.exit_code == 5 and "needs tier api" in result.output
    assert not calls.reasoner and not calls.guard_calls


def test_a_paid_run_without_a_price_entry_exits_3_and_sends_nothing(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    result = er("bench", "run", "--allow-api", "--index-name", INDEX,
                "--prices", str(write_prices(tmp_path, input_usd=None)))  # fmt: skip
    assert result.exit_code == 3 == EXIT_NO_PRICE
    assert "NO PRICE ENTRY" in result.output  # the dry run was printed first
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_above_one_dollar_a_paid_run_needs_the_matching_confirmation(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    prices = str(write_prices(tmp_path, input_usd=1000.0, output_usd=5000.0))
    refused = er("bench", "run", "--allow-api", "--index-name", INDEX, "--prices", prices)
    assert refused.exit_code == 4 == EXIT_NEEDS_CONFIRMATION, refused.output
    assert "above $1 or 1,000 calls" in refused.output and "must approve" in refused.output
    assert "estimated cost: $" in refused.output  # the dry run was printed before the refusal
    asked = refused.output.strip().rsplit("--confirm-estimate", 1)[1].strip()
    assert asked == printed_estimate(prices)  # the refusal names the figure the dry run prints
    wrong = er("bench", "run", "--allow-api", "--index-name", INDEX, "--prices", prices,
               "--confirm-estimate", "0.5")  # fmt: skip
    assert wrong.exit_code == 4
    assert not calls.reasoner and not calls.batch and not calls.guard_calls
    assert not (Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs").exists()


def printed_estimate(prices: str) -> str:
    out = er("dry-run", "--index-name", INDEX, "--prices", prices)
    return last_line(out, "confirm value (interactive run): --confirm-estimate")


def test_the_confirmation_must_equal_the_printed_estimate_then_the_run_goes_on(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    prices = str(write_prices(tmp_path, input_usd=1000.0, output_usd=5000.0))
    value = printed_estimate(prices)
    mock = ApiLikeMock(make_oracle(wired.world, wired.prompts, wired.oracle_map()))
    built: list[object] = []

    def fake_reasoner(settings: object, row: object, guard: object) -> Any:
        built.append(row)
        return mock

    monkeypatch.setattr(cli_er, "_make_reasoner", fake_reasoner)
    result = er("bench", "run", "--allow-api", "--index-name", INDEX, "--prices", prices,
                "--confirm-estimate", value)  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "confirmed by --confirm-estimate" in result.output
    assert "spend limit --max-usd" in result.output and "spent this run: $0.0000" in result.output
    total = expected_calls(wired)
    assert len(built) == 1 and mock.call_count == total
    assert f"calls {total} (ok {total}, failed 0)" in result.output
    # a second run asks nothing (the dry run counts every request as recorded: no confirmation)
    again = er("bench", "run", "--allow-api", "--index-name", INDEX, "--prices", prices)
    assert again.exit_code == 0 and "nothing to ask" in again.output
    assert mock.call_count == total


def test_a_cheap_paid_run_needs_no_confirmation_and_obeys_max_usd(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    prices = str(write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001))
    mock = ApiLikeMock(make_oracle(wired.world, wired.prompts, wired.oracle_map()))
    monkeypatch.setattr(cli_er, "_make_reasoner", const(mock))
    ledger = {"total": 0.0}

    def spent(self: ApiGuard, task: str | None = None) -> float:
        ledger["total"] += 1.0  # each probe reads one dollar more than the last
        return ledger["total"]

    monkeypatch.setattr(ApiGuard, "spent_usd", spent)
    result = er("bench", "run", "--allow-api", "--index-name", INDEX, "--prices", prices,
                "--max-usd", "3")  # fmt: skip
    assert result.exit_code == 6 == cli_er.EXIT_INCOMPLETE, result.output
    assert "STOPPED: max_usd" in result.output and "spend limit --max-usd $3.0000" in result.output
    assert 0 < mock.call_count < expected_calls(wired)
    assert "above $1" not in result.output


# =================================================================================== run --batch
class FakeBatchClient:
    """The ``BatchLike`` of ``cli_er._make_batch``: estimates and a scripted ``run``."""

    def __init__(
        self,
        *,
        cost: float = 0.01,
        report: BatchRunReport | None = None,
        uncached_after_run: int = 0,
    ) -> None:
        self.cost = cost
        self.report = BatchRunReport() if report is None else report
        self.uncached_after_run = uncached_after_run
        self.estimates: list[int] = []
        self.ran: list[int] = []

    def estimate(self, items: Sequence[Any]) -> BatchDryRun:
        self.estimates.append(len(items))
        n = self.uncached_after_run if self.ran else len(items)
        return BatchDryRun("er_bench", GPT, n, 0, 1, 1, 1, self.cost, 0.5, 2.0, 10.0, "abcd1234")

    def run(self, items: Sequence[Any], *, max_polls: int | None = None) -> BatchRunReport:
        del max_polls
        self.ran.append(len(items))
        return self.report


def batch_setup(
    wired: Rig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake: FakeBatchClient,
    *,
    price_usd: float = 0.0001,
) -> tuple[str, ApiLikeBatchMock]:
    enable_er_bench(tmp_path, monkeypatch)
    reasoner = ApiLikeBatchMock(make_oracle(wired.world, wired.prompts, wired.oracle_map()))
    monkeypatch.setattr(cli_er, "_make_reasoner", const(reasoner))
    monkeypatch.setattr(cli_er, "_make_batch", const(fake))
    return str(write_prices(tmp_path, input_usd=price_usd, output_usd=price_usd)), reasoner


CACHE_HIT_LIMIT: float = vars(cli_er)["_CACHE_HIT_LIMIT_USD"]


def spy_run_limits(monkeypatch: pytest.MonkeyPatch) -> list[float | None]:
    """The ``max_usd`` that every ``BenchRunner.run`` of the command got."""
    limits: list[float | None] = []
    real = vars(cli_er)["_make_runner"]

    def make(*args: Any, **kwargs: Any) -> Any:
        runner = real(*args, **kwargs)
        inner = runner.run

        def run(*a: Any, **kw: Any) -> Any:
            limits.append(kw.get("max_usd"))
            return inner(*a, **kw)

        object.__setattr__(runner, "run", run)
        return runner

    monkeypatch.setattr(cli_er, "_make_runner", make)
    return limits


def test_batch_submits_then_runs_the_interactive_pass_over_cached_answers(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBatchClient()
    prices, reasoner = batch_setup(wired, tmp_path, monkeypatch, fake)
    result = er("bench", "run", "--allow-api", "--batch", "--index-name", INDEX, "--prices", prices)
    assert result.exit_code == 0, result.output
    total = expected_calls(wired)
    assert reasoner.call_count == total  # the interactive pass wrote the records (cache hits)
    assert fake.estimates[0] == total and fake.ran == [total]
    assert f"{total} request(s)" in result.output  # the dry run line came first
    assert f"calls {total} (ok {total}, failed 0)" in result.output  # the records were written


def test_batch_above_one_dollar_or_max_usd_is_refused_before_the_submit(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBatchClient(cost=5.0)
    prices, _ = batch_setup(wired, tmp_path, monkeypatch, fake)
    argv = ["bench", "run", "--allow-api", "--batch", "--index-name", INDEX, "--prices", prices]
    assert er(*argv).exit_code == 4 and fake.ran == []
    assert er(*argv, "--confirm-estimate", "1.0").exit_code == 4 and fake.ran == []
    too_small = er(*argv, "--confirm-estimate", "5.0", "--max-usd", "2")
    assert too_small.exit_code == 4 and "above --max-usd" in too_small.output and fake.ran == []
    ok = er(*argv, "--confirm-estimate", "5.0")
    assert ok.exit_code == 0 and fake.ran == [expected_calls(wired)]


def test_batch_with_a_pending_job_or_unanswered_requests_is_incomplete(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending = FakeBatchClient(report=BatchRunReport(pending=SimpleNamespace(job="batches/j1")))  # type: ignore[arg-type]
    prices, _ = batch_setup(wired, tmp_path, monkeypatch, pending)
    argv = ["bench", "run", "--allow-api", "--batch", "--index-name", INDEX, "--prices", prices]
    result = er(*argv)
    assert result.exit_code == 6 and "batches/j1 is still running" in result.output
    # answers that are still not cached after the import are never asked at the standard price
    left = FakeBatchClient(uncached_after_run=3)
    batch_setup(wired, tmp_path, monkeypatch, left)
    held = er(*argv)
    assert held.exit_code == 6 and "--interactive-fallback" in held.output
    fallback = er(*argv, "--interactive-fallback", "--max-usd", "5")
    assert fallback.exit_code == 0, fallback.output


def test_the_pass_after_a_batch_import_is_capped_at_cache_hits_not_at_the_interactive_price(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the user confirmed the cheaper batch estimate: the interactive pass may not spend 1.25 x the
    # interactive estimate (or a --max-usd) unless --interactive-fallback says so
    fake = FakeBatchClient()
    prices, _ = batch_setup(wired, tmp_path, monkeypatch, fake)
    limits = spy_run_limits(monkeypatch)
    argv = ["bench", "run", "--allow-api", "--batch", "--index-name", INDEX, "--prices", prices]
    assert er(*argv).exit_code == 0
    assert limits == [CACHE_HIT_LIMIT]
    limits.clear()
    assert er(*argv, "--max-usd", "7").exit_code == 0  # a --max-usd does not raise it either
    assert limits == [CACHE_HIT_LIMIT]
    limits.clear()
    assert er(*argv, "--interactive-fallback", "--max-usd", "7").exit_code == 0
    assert limits == [7.0]  # only the fallback uses the explicit cap


def test_the_interactive_fallback_needs_max_usd_and_its_cost_is_in_the_confirmation_figure(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeBatchClient(cost=0.01)  # the batch itself is far below $1
    prices, _ = batch_setup(wired, tmp_path, monkeypatch, fake, price_usd=1000.0)
    argv = ["bench", "run", "--allow-api", "--batch", "--index-name", INDEX, "--prices", prices]
    no_cap = er(*argv, "--interactive-fallback")
    assert no_cap.exit_code == 2 and "explicit --max-usd" in no_cap.output and fake.ran == []
    # with the fallback up to $2.00 the command may spend $2.01: above $1, so it must be approved
    refused = er(*argv, "--interactive-fallback", "--max-usd", "2")
    assert refused.exit_code == 4 and fake.ran == [], refused.output
    assert "confirm value: --confirm-estimate 2.0100 (batch $0.0100 + fallback $2.0000)" in (
        " ".join(refused.output.split())
    )
    assert er(*argv, "--interactive-fallback", "--max-usd", "2", "--confirm-estimate", "0.01"
              ).exit_code == 4  # the batch figure alone is not the figure  # fmt: skip
    ok = er(*argv, "--interactive-fallback", "--max-usd", "2", "--confirm-estimate", "2.01")
    assert ok.exit_code == 0 and fake.ran == [expected_calls(wired)], ok.output


# ===================================================================================== report
def test_report_usage_and_error_exit_codes(wired: Rig) -> None:
    assert er("bench", "report").exit_code == 2
    assert er("bench", "report", "--partition", "not-a-partition").exit_code == 2
    result = er("bench", "report", "--partition", f"{GPT}__erb-v1__0123abcd")
    assert result.exit_code == 1, result.output  # no records of that partition: an error, no report
    assert "no ER records" in result.output


def test_report_refuses_to_replace_a_report_with_another_digest_and_can_skip_writing(
    wired: Rig,
) -> None:
    partition = last_line(run_mock("--pilot"), "partition:")
    assert er("bench", "report", "--partition", partition, "--no-write").exit_code == 0
    folder = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "reports" / "p7" / "er-bench" / partition
    assert not folder.exists()  # --no-write wrote nothing
    assert er("bench", "report", "--partition", partition).exit_code == 0
    (folder / "report.json").write_text('{"changed": true}\n', encoding="utf-8")
    refused = er("bench", "report", "--partition", partition)
    assert refused.exit_code == 1 and "another digest" in " ".join(refused.output.split())


def test_report_never_builds_a_provider_or_a_guard(
    wired: Rig, calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    partition = last_line(run_mock("--pilot"), "partition:")

    def no_guard(*args: object, **kwargs: object) -> Any:
        raise AssertionError("er bench report must not build a guard")

    monkeypatch.setattr(cli_er, "_make_guard", no_guard)
    assert er("bench", "report", "--partition", partition).exit_code == 0
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


# ================================================================================ batch status
def test_batch_status_with_an_empty_ledger_lists_nothing_and_exits_0(calls: Calls) -> None:
    result = er("batch", "status")
    assert result.exit_code == 0, result.output
    assert "no unsettled batch reservation" in result.output
    assert "jobs in run manifests: 0" in result.output
    assert "ledger: spent $0.0000, reserved in flight $0.0000" in result.output
    as_json = json.loads(er("batch", "status", "--json").output)
    assert as_json["reservations"] == [] and as_json["has_problems"] is False
    assert as_json["spent_usd"] == 0.0 and as_json["manifest_jobs"] == []
    assert not calls.reasoner and not calls.batch and not calls.guard_calls


def test_batch_status_reads_jobs_from_the_run_manifests(tmp_path: Path) -> None:
    runs = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs"
    for name, events in {
        "er-bench-a": [
            {"event": "batch_requested", "task": "er_bench"},
            {"event": "batch_job_created", "rid": "r1", "job": "batches/j1", "requests": 12},
            {"event": "batch_settled", "rid": "r1", "job": "batches/j1"},
            {"event": "batch_job_created", "rid": "r2", "job": "batches/j2", "requests": 3},
        ],
        "er-bench-b": [
            {"event": "batch_job_created", "rid": "r3", "job": "batches/j3", "requests": 1}
        ],
    }.items():
        (runs / name).mkdir(parents=True)
        (runs / name / "manifest.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events) + "\n{torn", encoding="utf-8"
        )
    result = er("batch", "status", "--json")
    assert result.exit_code == 0, result.output
    jobs = {j["job"]: j["state"] for j in json.loads(result.output)["manifest_jobs"]}
    assert jobs == {"batches/j1": "settled", "batches/j2": "created", "batches/j3": "created"}
    text = er("batch", "status").output
    assert "jobs in run manifests: 3" in text and "er-bench-a: rid r1 job batches/j1" in text


def test_batch_status_flags_an_unbound_reservation_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")  # the test itself reserves; status needs none
    clear_settings_cache()
    from robosearch.settings import get_settings

    settings = get_settings()
    guard = ApiGuard(settings, settings.load_providers(), prices_path=write_prices(tmp_path))
    token = guard.acquire_batch_reservation("er_bench", 0.5)
    result = er("batch", "status")
    assert result.exit_code == 1, result.output
    assert token.rid in result.output and "UNBOUND" in result.output
    assert "reserved in flight $0.5000" in result.output
    as_json = json.loads(er("batch", "status", "--json").output)
    assert as_json["has_problems"] is True and as_json["reservations"][0]["job"] is None
    guard.bind_batch(token, "batches/j9")
    bound = er("batch", "status")
    assert bound.exit_code == 0 and "batches/j9" in bound.output  # bound and active: no problem
    guard.release_reservation(token)


def test_batch_status_without_allow_api_makes_no_network_call_and_with_it_needs_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_rows(tmp_path, monkeypatch, {}, drop=("er_bench",), name="no-bench.yaml")
    refused = er("batch", "status", "--allow-api")
    assert refused.exit_code == 5 and "er_bench row is not enabled" in refused.output
    enable_er_bench(tmp_path, monkeypatch)
    seen: list[bool] = []

    class FakeRunner:
        def status(self, *, refresh: bool = False) -> Any:
            from robosearch.providers.gemini_batch import BatchStatus

            seen.append(refresh)
            return BatchStatus(reservations=())

    import robosearch.providers.gemini_batch as gb

    monkeypatch.setattr(gb, "build_batch_runner", const(FakeRunner()))
    assert er("batch", "status").exit_code == 0 and seen == []  # the ledger only
    assert er("batch", "status", "--allow-api").exit_code == 0 and seen == [True]


# ======================================================================= the mock oracle itself
def test_the_mock_run_agrees_with_the_test_oracle_of_the_bench(wired: Rig) -> None:
    """The CLI's ground-truth oracle and the bench test's oracle write identical answers."""
    assert run_mock().exit_code == 0
    from robosearch.storage.er_store import iter_er_records

    ours = {
        (r.episode_id, i.item_id): i.response_text
        for p in _partitions(wired)
        for r in iter_er_records(wired.lake, p)
        for i in r.items
    }
    reference = wired.reasoner()
    from robosearch.pipeline.er_bench import BenchRunner, full_spec

    other = BenchRunner(
        wired.lake, reference, wired.source, wired.prompts, wired.cfg,
        t0_source=_fake_t0(wired), gt_config=wired.world.gt,
    )  # fmt: skip
    other.run(full_spec(wired.sample, wired.cfg), pairs=wired.pairs)
    # the second run found every item recorded (same partition): it asked nothing and the
    # answers in the lake are those of the CLI oracle; the reference scores them as perfect
    assert reference.call_count == 0 and len(ours) == expected_calls(wired)


def _partitions(rig: Rig) -> list[str]:  # noqa: F811
    from robosearch.storage.er_store import list_er_partitions

    found: set[str] = set()
    for ep in rig.sample.episode_ids:
        found.update(list_er_partitions(rig.lake, ep))
    return sorted(found)


def test_mock_reasoner_type_is_the_er_mock(wired: Rig) -> None:
    assert isinstance(wired.reasoner(), MockEmbodiedReasoner)
    _: Callable[..., Any] = cli_er._build_oracle  # pyright: ignore[reportPrivateUsage]


# ===================================================================== ablation code_execution
def test_k1_target_pixels_come_from_the_lake_read_only(wired: Rig) -> None:
    found = cli_er._k1_target_pixels(wired.lake, wired.sample.episode_ids)  # pyright: ignore[reportPrivateUsage]
    assert sorted(found.px) == sorted(wired.sample.episode_ids) and not found.skipped
    assert found.floor == 30 and all(isinstance(v, int) and v >= 0 for v in found.px.values())
    before = {p: p.stat().st_mtime_ns for p in wired.root.rglob("*") if p.is_file()}
    cli_er._k1_target_pixels(wired.lake, wired.sample.episode_ids)  # pyright: ignore[reportPrivateUsage]
    assert before == {p: p.stat().st_mtime_ns for p in wired.root.rglob("*") if p.is_file()}


def test_code_execution_takes_the_fewest_visible_targets_above_the_floor(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = list(wired.sample.episode_ids)
    px = {eid: 500 + 10 * i for i, eid in enumerate(ids)}
    px[ids[3]], px[ids[7]], px[ids[9]] = 12, 31, 30  # 12 < floor 30: dropped; 30 and 31 are visible
    monkeypatch.setattr(
        cli_er,
        "_k1_target_pixels",
        const(cli_er._K1Pixels(px, 30, {})),  # pyright: ignore[reportPrivateUsage]
    )
    prices = str(write_prices(tmp_path))
    out = json.loads(
        er("dry-run", "--index-name", INDEX, "--prices", prices,
           "--ablation", "code_execution", "--json").output.split("\n", 1)[1]
    )  # fmt: skip
    assert out["spec_name"] == "code_execution"
    assert out["n_episodes"] == len(ids) - 1  # 12 episodes in the rig, fewer than subset 30
    assert out["by_prompt"] == {"erb-point-named-v1": len(ids) - 1}
    full = json.loads(er("dry-run", "--index-name", INDEX, "--prices", prices, "--json").output)
    assert (
        out["partition_id"] != full["partition_id"]
    )  # tools: [code_execution] is its own partition
    mock = run_mock("--ablation", "code_execution")
    assert mock.exit_code == 0 and f"{len(ids) - 1} episode(s)" in mock.output


def test_code_execution_with_no_visible_target_is_an_error(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    px = {eid: 0 for eid in wired.sample.episode_ids}
    monkeypatch.setattr(
        cli_er,
        "_k1_target_pixels",
        const(cli_er._K1Pixels(px, 30, {})),  # pyright: ignore[reportPrivateUsage]
    )
    result = er("dry-run", "--index-name", INDEX, "--prices", str(write_prices(tmp_path)),
                "--ablation", "code_execution")  # fmt: skip
    assert result.exit_code == 1 and "no sampled episode has a visible K1 target" in result.output


# ====================================================================== ablation local_baseline
class LocalLikeMock(MockEmbodiedReasoner):
    """The ER mock wearing the identity of the pinned local baseline (provider ``mlx_local``)."""

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="mlx_local",
            model=str(LOCAL_ROW["model"]),
            revision=str(LOCAL_ROW["revision"]),
            tier=Tier.LOCAL,
            task="er_baseline",
        )


def test_local_baseline_dry_run_needs_no_price_no_key_no_guard(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_rows(tmp_path, monkeypatch, {"er_baseline": LOCAL_ROW})
    result = er("dry-run", "--index-name", INDEX, "--ablation", "local_baseline", "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["spec_name"] == "local_baseline" and data["tier"] == "local"
    assert data["provider"] == "mlx_local" and data["price"] is None and not data["price_needed"]
    assert "-r01af461c" in data["partition_id"]  # a pinned local model's revision is in the slug
    assert data["n_cf_pairs"] == len(wired.pairs)
    assert "erb-mp4-v1" not in data["by_prompt"]  # excluded from the baseline (no video input)
    assert data["requires_user_confirmation"] is False
    assert not calls.reasoner and not calls.guard_calls
    text = er("dry-run", "--index-name", INDEX, "--ablation", "local_baseline").output
    assert "no price needed" in text and "confirm value" not in text


def test_local_baseline_run_is_free_without_the_allow_flag_or_a_price(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_rows(tmp_path, monkeypatch, {"er_baseline": LOCAL_ROW})
    mock = LocalLikeMock(
        make_oracle(wired.world, wired.prompts, wired.oracle_map()), task="er_baseline"
    )
    built: list[str] = []

    def fake_local(row: object) -> Any:
        built.append("local")
        return mock

    monkeypatch.setattr(cli_er, "_make_local_baseline", fake_local)
    result = er("bench", "run", "--index-name", INDEX, "--ablation", "local_baseline")
    assert result.exit_code == 0, result.output
    assert built == ["local"] and mock.call_count > 0
    assert "no key, no ledger, no network, no price" in result.output
    # the weights load without any lock: the run says (on stderr) that it belongs under heavy_lock
    assert "scripts/heavy_lock.py" in result.stderr
    assert "scripts/heavy_lock.py" not in result.stdout
    assert not calls.reasoner and not calls.batch and not calls.guard_calls  # no paid piece at all
    assert not (Path(os.environ["ROBOSEARCH_DATA_DIR"]) / ".cache" / "api_ledger.jsonl").exists()
    partition = last_line(result, "partition:")
    assert "mlx-community-qwen2-vl-2b-instruct-4bit-r01af461c" in partition
    report = er("bench", "report", "--partition", partition)
    assert report.exit_code == 0, report.output
    again = er("bench", "run", "--index-name", INDEX, "--ablation", "local_baseline")
    assert "calls 0 (ok 0, failed 0)" in again.output  # resumable: nothing is asked twice


def test_local_baseline_without_its_row_is_refused_and_the_corpus_is_fixed(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_rows(tmp_path, monkeypatch, {}, drop=("er_baseline",), name="no-baseline.yaml")
    for argv in (
        ["bench", "run", "--index-name", INDEX, "--ablation", "local_baseline"],
        ["dry-run", "--index-name", INDEX, "--ablation", "local_baseline"],
    ):
        result = er(*argv)
        assert result.exit_code == 5, result.output
        assert "er_baseline row is not enabled in configs/providers.yaml" in result.output
    enable_rows(tmp_path, monkeypatch, {"er_baseline": LOCAL_ROW})
    other = er("bench", "run", "--index-name", "bench-diverse-tiny", "--ablation", "local_baseline")
    assert other.exit_code == 2 and "local baseline benchmark is defined on" in other.output
    assert not calls.reasoner and not calls.guard_calls


def test_local_baseline_mock_run_needs_no_row(wired: Rig) -> None:
    result = run_mock("--ablation", "local_baseline")
    assert result.exit_code == 0, result.output
    assert f"{len(wired.pairs)}/{len(wired.pairs)}" in result.output  # counterfactual pairs ran


# ============================================================================== trust policy
def test_report_without_a_trust_policy_file_carries_no_policy(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.pipeline import er_bench

    # The repository ships a proposed trust_policy.yaml (P7-A9): look for it in an empty directory.
    fake_dir = tmp_path / "er-config-empty"
    fake_dir.mkdir()
    real = er_bench.DEFAULT_BENCH_CONFIG_PATH
    (fake_dir / real.name).write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(er_bench, "DEFAULT_BENCH_CONFIG_PATH", fake_dir / real.name)
    partition = last_line(run_mock("--pilot"), "partition:")
    result = er("bench", "report", "--partition", partition, "--no-write", "--json")
    data = json.loads(result.output)
    assert result.exit_code == 0 and data["trust_policy"] is False
    text = er("bench", "report", "--partition", partition, "--no-write").output
    assert "trust policy: none" in text


def test_report_loads_the_trust_policy_through_the_schema_loader(
    wired: Rig, tmp_path: Path
) -> None:
    from robosearch.schemas.er import TrustPolicy

    partition = last_line(run_mock("--pilot"), "partition:")
    policy = tmp_path / "trust.yaml"
    policy.write_text(dump(TrustPolicy.fail_closed().model_dump(mode="json")), encoding="utf-8")
    result = er("bench", "report", "--partition", partition, "--no-write",
                "--trust-policy", str(policy), "--json")  # fmt: skip
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["trust_policy"] is True
    plain = er("bench", "report", "--partition", partition, "--no-write", "--json")
    with_policy = er("bench", "report", "--partition", partition, "--no-write",
                     "--trust-policy", str(policy))  # fmt: skip
    assert "trust policy: version 0" in with_policy.output
    assert json.loads(plain.output)["digest"] != json.loads(result.output)["digest"]
    # the policy block of the report differs: conflicts are listed only with a policy
    full = er("bench", "report", "--partition", partition, "--trust-policy", str(policy))
    assert full.exit_code == 0
    reports = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "reports" / "p7" / "er-bench" / partition
    assert json.loads((reports / "report.json").read_text())["trust"]["policy_conflicts"] == []


def test_report_refuses_an_invalid_or_a_missing_explicit_trust_policy(
    wired: Rig, tmp_path: Path
) -> None:
    partition = last_line(run_mock("--pilot"), "partition:")
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: -1\nmodel: x\n", encoding="utf-8")
    refused = er("bench", "report", "--partition", partition, "--trust-policy", str(bad))
    assert refused.exit_code == 1 and "trust policy bad.yaml" in refused.output
    junk = tmp_path / "junk.yaml"
    junk.write_text("- not\n- a mapping\n", encoding="utf-8")
    assert (
        er("bench", "report", "--partition", partition, "--trust-policy", str(junk)).exit_code == 1
    )
    missing = er(
        "bench", "report", "--partition", partition, "--trust-policy", str(tmp_path / "no.yaml")
    )
    assert missing.exit_code == 2


def test_the_repository_trust_policy_is_used_when_the_file_exists(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.pipeline import er_bench
    from robosearch.schemas.er import TrustPolicy

    fake_dir = tmp_path / "er-config"
    fake_dir.mkdir()
    (fake_dir / "trust_policy.yaml").write_text(
        dump(TrustPolicy.fail_closed().model_dump(mode="json")), encoding="utf-8"
    )
    real = er_bench.DEFAULT_BENCH_CONFIG_PATH
    (fake_dir / real.name).write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(er_bench, "DEFAULT_BENCH_CONFIG_PATH", fake_dir / real.name)
    partition = last_line(run_mock("--pilot"), "partition:")
    result = er("bench", "report", "--partition", partition, "--no-write", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["trust_policy"] is True


# ===================================================== batch: no reasoner before the confirmation
def test_a_batch_run_builds_no_reasoner_before_the_confirmation(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    prices = str(write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001))
    fake = FakeBatchClient(cost=5.0)
    monkeypatch.setattr(cli_er, "_make_batch", const(fake))  # the batch runner: no reasoner either
    argv = ["bench", "run", "--allow-api", "--batch", "--index-name", INDEX, "--prices", prices]
    refused = er(*argv)
    assert refused.exit_code == 4, refused.output
    assert fake.ran == [] and not calls.reasoner and not calls.guard_calls
    wrong = er(*argv, "--confirm-estimate", "1.0")
    assert wrong.exit_code == 4 and not calls.reasoner and fake.ran == []
    above = er(*argv, "--confirm-estimate", "5.0", "--max-usd", "2")
    assert above.exit_code == 4 and not calls.reasoner and fake.ran == []


def test_a_batch_run_builds_the_reasoner_only_after_the_import(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_er_bench(tmp_path, monkeypatch)
    prices = str(write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001))
    order: list[str] = []

    class Ordered(FakeBatchClient):
        def run(self, items: Sequence[Any], *, max_polls: int | None = None) -> BatchRunReport:
            order.append("batch.run")
            return super().run(items, max_polls=max_polls)

    reasoner = ApiLikeBatchMock(make_oracle(wired.world, wired.prompts, wired.oracle_map()))

    def build(settings: object, row: object, guard: object) -> Any:
        order.append("reasoner")
        return reasoner

    monkeypatch.setattr(cli_er, "_make_reasoner", build)
    monkeypatch.setattr(cli_er, "_make_batch", const(Ordered()))
    result = er("bench", "run", "--allow-api", "--batch", "--index-name", INDEX, "--prices", prices)
    assert result.exit_code == 0, result.output
    assert order == ["batch.run", "reasoner"]
    # the manifest of the run holds the context that `er batch collect` rebuilds the items from
    run_dir = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs" / "er-bench-bench-diverse-full"
    events = [json.loads(x) for x in (run_dir / "manifest.jsonl").read_text().splitlines()]
    context = [e for e in events if e["event"] == "batch_context"]
    assert context == [
        {"event": "batch_context", "kind": "bench", "index_name": INDEX, "spec": "full",
         "retry_failed": False}
    ]  # fmt: skip


# ====================================================================== batch collect and release
class Ledger:
    """A real guard over the test ledger: the reservations that ``batch collect|release`` find."""

    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str = "er_bench"
    ) -> None:
        self.task = task
        enable_rows(tmp_path, monkeypatch, {task: api_row()})
        monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")  # the test itself reserves
        clear_settings_cache()
        from robosearch.settings import get_settings

        settings = get_settings()
        self.guard = ApiGuard(
            settings, settings.load_providers(), prices_path=write_prices(tmp_path)
        )
        monkeypatch.delenv("ROBOSEARCH_ALLOW_API")  # the commands under test must ask for it
        clear_settings_cache()

    def reserve(self, job: str | None = "batches/j1", keys_sha256: str | None = "k" * 64) -> Any:
        token = self.guard.acquire_batch_reservation(self.task, 0.5)
        if job is not None:
            self.guard.bind_batch(token, job, keys_sha256=keys_sha256)
        return token


def write_manifest(
    run: str, rid: str, job: str, context: dict[str, Any] | None, keys: str | None = "k" * 64
) -> Path:
    run_dir = Path(os.environ["ROBOSEARCH_DATA_DIR"]) / "runs" / run
    run_dir.mkdir(parents=True, exist_ok=True)
    events: list[dict[str, Any]] = []
    if context is not None:
        events.append({"event": "batch_context", **context})
    events.append({"event": "batch_job_created", "rid": rid, "job": job, "requests": 3,
                   "keys_sha256": keys})  # fmt: skip
    path = run_dir / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    return path


BENCH_CONTEXT: dict[str, Any] = {
    "kind": "bench", "index_name": INDEX, "spec": "full", "retry_failed": False,
}  # fmt: skip


class FakeRunner:
    """The ``BatchRunner`` methods that ``batch collect`` uses, scripted."""

    def __init__(
        self,
        *,
        state: JobState = JobState.SUCCEEDED,
        raw: str = "JOB_STATE_SUCCEEDED",
        requeue: tuple[str, ...] = (),
        resume_error: Exception | None = None,
        chunks: int = 1,
    ) -> None:
        self.state, self.raw, self.requeue = state, raw, requeue
        self.resume_error = resume_error
        self.n_chunks = chunks
        self.calls: list[str] = []
        self.resumed: list[tuple[str, int, str | None]] = []
        self.bound: list[tuple[str, str]] = []

    def plan(self, items: Sequence[Any]) -> Any:
        from robosearch.providers.gemini_robotics import request_cache_key

        self.calls.append("plan")
        keys = [request_cache_key(i.request) for i in items]
        size = max(1, -(-len(keys) // self.n_chunks))
        return SimpleNamespace(
            chunks=[
                SimpleNamespace(keys=tuple(keys[i : i + size])) for i in range(0, len(keys), size)
            ]
        )

    def resume(
        self, job: str, items: Sequence[Any], *, expected_keys_sha256: str | None = None
    ) -> Any:
        self.calls.append("resume")
        if self.resume_error is not None:
            raise self.resume_error
        self.resumed.append((job, len(items), expected_keys_sha256))
        return SimpleNamespace(job=job)

    def bind_recovered(self, rid: str, job: str) -> None:
        self.calls.append("bind")
        self.bound.append((rid, job))

    def wait(self, handle: Any, *, max_polls: int | None = None) -> BatchJobInfo:
        self.calls.append(f"wait:{max_polls}")
        return BatchJobInfo(job=handle.job, state=self.state, raw_state=self.raw)

    def import_job(self, handle: Any, info: BatchJobInfo) -> BatchImportReport:
        self.calls.append("import")
        return BatchImportReport(
            job=handle.job,
            state=info.state,
            answered=("a", "b"),
            charged_usd=0.0123,
            requeue=self.requeue,
            settled=not self.requeue,
        )


def use_runner(monkeypatch: pytest.MonkeyPatch, runner: FakeRunner) -> list[tuple[str, object]]:
    built: list[tuple[str, object]] = []

    def make(
        settings: object, row: object, guard: object, on_event: object, task: str = "er_bench"
    ) -> Any:
        built.append((task, on_event))
        return runner

    monkeypatch.setattr(cli_er, "_make_batch", make)
    return built


def test_collect_needs_the_allow_flag_and_never_builds_a_runner_without_it(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    ledger.reserve()
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    result = er("batch", "collect", "--job", "batches/j1")
    assert result.exit_code == 5 and "api" in result.output.lower() and not built
    assert er("batch", "collect").exit_code == 2  # --job is required


def test_collect_imports_a_finished_job_through_the_batch_runner(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve("batches/j1", "d" * 64)
    write_manifest("er-bench-r1", token.rid, "batches/j1", BENCH_CONTEXT, keys="d" * 64)
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    for ident in ("batches/j1", token.rid):  # the job id and the rid name the same reservation
        result = er("batch", "collect", "--job", ident, "--allow-api")
        assert result.exit_code == 0, result.output
        assert "2 answered, charged $0.0123" in result.output and "settled True" in result.output
        assert "run the original `er ... run` command" in result.output
    assert built[0][0] == "er_bench" and runner.calls[:4] == ["plan", "resume", "wait:1", "import"]
    job, n_items, digest = runner.resumed[0]
    assert (job, digest) == ("batches/j1", "d" * 64)
    assert n_items == expected_calls(wired)  # the items of the job were rebuilt from the lake


def test_collect_never_imports_or_settles_a_running_job(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve()
    write_manifest("er-bench-r1", token.rid, "batches/j1", BENCH_CONTEXT)
    runner = FakeRunner(state=JobState.RUNNING, raw="JOB_STATE_RUNNING")
    use_runner(monkeypatch, runner)
    result = er("batch", "collect", "--job", "batches/j1", "--allow-api")
    assert result.exit_code == 6, result.output
    assert "still running" in result.output and "nothing was imported or settled" in result.output
    assert "import" not in runner.calls and "wait:1" in runner.calls  # one read, never a loop


def test_collect_with_unanswered_requests_is_incomplete(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve()
    write_manifest("er-bench-r1", token.rid, "batches/j1", BENCH_CONTEXT)
    runner = FakeRunner(state=JobState.EXPIRED, raw="JOB_STATE_EXPIRED", requeue=("x",))
    use_runner(monkeypatch, runner)
    result = er("batch", "collect", "--job", "batches/j1", "--allow-api")
    assert result.exit_code == 6 and "1 request(s) were not answered" in result.output


def test_collect_errors_name_the_problem_and_import_nothing(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    unknown = er("batch", "collect", "--job", "batches/none", "--allow-api")
    assert unknown.exit_code == 1 and "no unsettled batch reservation" in unknown.output
    token = ledger.reserve()
    no_manifest = er("batch", "collect", "--job", "batches/j1", "--allow-api")
    assert no_manifest.exit_code == 1 and "no batch_context" in no_manifest.output
    write_manifest("er-bench-r1", token.rid, "batches/j1", None)
    no_context = er("batch", "collect", "--job", "batches/j1", "--allow-api")
    assert no_context.exit_code == 1 and "no batch_context" in no_context.output
    write_manifest("er-bench-r1", token.rid, "batches/j1", {"kind": "judge"})
    wrong = er("batch", "collect", "--job", "batches/j1", "--allow-api")
    assert wrong.exit_code == 1 and "does not belong to task" in wrong.output
    write_manifest("er-bench-r1", token.rid, "batches/j1", BENCH_CONTEXT)
    runner.resume_error = BatchImportError("keys_sha256 abc instead of def: nothing was charged")
    mismatch = er("batch", "collect", "--job", "batches/j1", "--allow-api")
    assert mismatch.exit_code == 1 and "nothing was charged" in mismatch.output
    assert "import" not in runner.calls and built


def test_collect_finds_the_chunk_of_the_job_among_several(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve()
    write_manifest("er-bench-r1", token.rid, "batches/j1", BENCH_CONTEXT)
    runner = FakeRunner(chunks=3)
    use_runner(monkeypatch, runner)
    assert er("batch", "collect", "--job", "batches/j1", "--allow-api").exit_code == 0
    assert 0 < runner.resumed[0][1] < expected_calls(wired)  # the first chunk's items only


def test_collect_binds_an_unbound_reservation_from_the_run_manifest(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve(job=None)
    runner = FakeRunner()
    use_runner(monkeypatch, runner)
    lonely = er("batch", "collect", "--job", token.rid, "--allow-api")
    assert lonely.exit_code == 1 and "not bound to a job" in lonely.output and not runner.bound
    write_manifest("er-bench-r1", token.rid, "batches/j7", BENCH_CONTEXT)
    result = er("batch", "collect", "--job", token.rid, "--allow-api")
    assert result.exit_code == 0, result.output
    assert runner.bound == [(token.rid, "batches/j7")] and "bound reservation" in result.output
    assert runner.resumed[0][0] == "batches/j7"


def test_collect_writes_its_events_to_the_manifest_of_the_job_run(
    wired: Rig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve()
    write_manifest("er-bench-r1", token.rid, "batches/j1", BENCH_CONTEXT)
    built = use_runner(monkeypatch, FakeRunner())
    assert er("batch", "collect", "--job", "batches/j1", "--allow-api").exit_code == 0
    sink = built[0][1]
    assert callable(sink)
    sink("batch_settled", {"rid": token.rid, "job": "batches/j1"})  # type: ignore[operator]
    status = json.loads(er("batch", "status", "--json").output)
    assert [(j["run"], j["state"]) for j in status["manifest_jobs"]] == [("er-bench-r1", "settled")]


class StateClient:
    """A ``BatchClient`` that only reports a job state (``release`` reads nothing else)."""

    def __init__(self, state: JobState | None, raw: str) -> None:
        self.state, self.raw = state, raw
        self.reads: list[str] = []

    def get_batch(self, job: str) -> BatchJobInfo:
        self.reads.append(job)
        return BatchJobInfo(job=job, state=self.state, raw_state=self.raw)

    def upload_file(self, *, display_name: str, data: bytes) -> str:
        raise AssertionError("release never uploads")

    def create_batch(self, *, model: str, file_name: str, display_name: str) -> str:
        raise AssertionError("release never creates a job")

    def download_file(self, file_name: str) -> bytes:
        raise AssertionError("release never downloads")


def use_real_runner(monkeypatch: pytest.MonkeyPatch, client: StateClient) -> None:
    from robosearch.providers.gemini_batch import build_batch_runner

    def make(settings: Any, row: Any, guard: Any, on_event: Any, task: str = "er_bench") -> Any:
        return build_batch_runner(
            task, row, guard, settings, client_factory=lambda: client, on_event=on_event,
            sleep=lambda _s: None,
        )  # fmt: skip

    monkeypatch.setattr(cli_er, "_make_batch", make)


def held(ledger: Ledger, rid: str) -> bool:
    return any(r.rid == rid for r in ledger.guard.list_batch_reservations())


def test_release_refuses_a_live_job_and_releases_a_failed_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve("batches/j1")
    client = StateClient(JobState.RUNNING, "JOB_STATE_RUNNING")
    use_real_runner(monkeypatch, client)
    refused = er("batch", "release", "--rid", token.rid, "--allow-api")
    assert refused.exit_code == 5 and "JOB_STATE_RUNNING" in refused.output
    assert (
        "billable" in refused.output and held(ledger, token.rid) and client.reads == ["batches/j1"]
    )
    done = StateClient(JobState.SUCCEEDED, "JOB_STATE_SUCCEEDED")
    use_real_runner(monkeypatch, done)
    holds = er("batch", "release", "--rid", token.rid, "--allow-api")
    assert holds.exit_code == 5 and "collect" in holds.output and held(ledger, token.rid)
    failed = StateClient(JobState.FAILED, "JOB_STATE_FAILED")
    use_real_runner(monkeypatch, failed)
    ok = er("batch", "release", "--rid", token.rid, "--allow-api")
    assert ok.exit_code == 0, ok.output
    assert f"released reservation {token.rid}" in ok.output and not held(ledger, token.rid)
    gone = er("batch", "release", "--rid", token.rid, "--allow-api")
    assert gone.exit_code == 1 and "nothing to release" in gone.output


def test_release_without_the_allow_flag_is_refused_before_any_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve("batches/j1")
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    result = er("batch", "release", "--rid", token.rid)
    assert result.exit_code == 5 and not built and held(ledger, token.rid)
    assert er("batch", "release").exit_code == 2  # --rid is required


def test_release_of_an_unbound_reservation_needs_force(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve(job=None)
    client = StateClient(JobState.FAILED, "JOB_STATE_FAILED")
    use_real_runner(monkeypatch, client)
    refused = er("batch", "release", "--rid", token.rid, "--allow-api")
    assert refused.exit_code == 5 and "not bound to a job" in refused.output
    assert held(ledger, token.rid) and client.reads == []
    forced = er("batch", "release", "--rid", token.rid, "--force",
                "--confirm-no-billable-job", token.rid)  # fmt: skip  # no allow flag, no network
    assert forced.exit_code == 0, forced.output
    assert "FORCED" in forced.output and not held(ledger, token.rid) and client.reads == []


def test_release_force_skips_the_state_check_of_a_running_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve("batches/j1")
    client = StateClient(JobState.RUNNING, "JOB_STATE_RUNNING")
    use_real_runner(monkeypatch, client)
    assert force_release(token.rid).exit_code == 0
    assert not held(ledger, token.rid) and client.reads == []


def force_release(rid: str, *extra: str) -> Result:
    return er("batch", "release", "--rid", rid, "--force", "--confirm-no-billable-job", rid, *extra)


def test_release_force_needs_the_typed_acknowledgement_equal_to_the_rid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --force used to settle the hold of a RUNNING billable job for any caller
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve("batches/j1")
    client = StateClient(JobState.RUNNING, "JOB_STATE_RUNNING")
    use_real_runner(monkeypatch, client)
    base = ["batch", "release", "--rid", token.rid, "--force"]
    for extra in (
        [],
        ["--confirm-no-billable-job", "other-rid"],
        ["--confirm-no-billable-job", ""],
    ):
        result = er(*base, *extra)
        assert result.exit_code == 2 and "--confirm-no-billable-job" in result.output, extra
        assert held(ledger, token.rid) and client.reads == []
    stray = er("batch", "release", "--rid", token.rid, "--confirm-no-billable-job", token.rid)
    assert stray.exit_code == 2 and "only goes with --force" in stray.output
    assert held(ledger, token.rid)
    assert er(*base, "--confirm-no-billable-job", token.rid).exit_code == 0
    assert not held(ledger, token.rid)


def test_release_force_with_allow_api_prints_the_job_state_it_can_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = Ledger(tmp_path, monkeypatch)
    token = ledger.reserve("batches/j1")
    client = StateClient(JobState.RUNNING, "JOB_STATE_RUNNING")
    use_real_runner(monkeypatch, client)
    result = force_release(token.rid, "--allow-api")
    assert result.exit_code == 0, result.output
    assert "batches/j1: JOB_STATE_RUNNING (read now)" in result.output
    assert "FORCED" in result.output and client.reads == ["batches/j1"]  # read, not decisive
    assert not held(ledger, token.rid)


def test_release_needs_the_task_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = Ledger(tmp_path, monkeypatch, task="er_judge")
    token = ledger.reserve("batches/j1")
    enable_rows(
        tmp_path, monkeypatch, {"er_bench": api_row()}, name="no-judge.yaml", drop=("er_judge",)
    )
    runner = FakeRunner()
    built = use_runner(monkeypatch, runner)
    result = force_release(token.rid)
    assert result.exit_code == 5 and "er_judge row is not enabled" in result.output and not built
