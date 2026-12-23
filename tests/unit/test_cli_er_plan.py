# ruff: noqa: F811
"""``robosearch er plan``: the E2 plan-stage commands of ``cli_er.py`` (ADR-0023 A-22, A-24, A-25;
task P7-E4c).

Hermetic like ``test_cli_er_agent.py``: the corpus is a tiny ``bin_place`` world whose Pass 0
frames are written by the REAL Pass 0 writer with MuJoCo's ``Renderer`` replaced by a ray caster
(``tests/unit/pipeline/test_er_plan.py``), the Pass 0 runner of the CLI is replaced by that same
double, the paid reasoner is the ER mock wearing the identity of the paid provider, and the price
table is a file under ``tmp_path``. No network, no key, no GL context, no model. Every refusal test
asserts that NOTHING was built (no reasoner, no guard, no Pass 0 runner).

Exit codes exercised: 0 (done), 1 (error), 2 (usage), 3 (no price), 4 (above $1 or 1,000 calls
without the user's confirmation), 5 (refused: api not allowed, ``er_agent`` row absent, trust
policy file missing or invalid), 6 (incomplete: ``--max-usd``).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch import cli_er
from robosearch.pipeline import er_plan as er_plan_module
from robosearch.pipeline.er_plan import (
    DEFAULT_PLAN_CONFIG_PATH,
    PlanPreconditionError,
    SceneOracle,
    evaluate_plans,
)
from robosearch.providers.api_guard import ApiGuard
from robosearch.providers.base import ProviderInfo
from robosearch.providers.mock_er import MockEmbodiedReasoner
from robosearch.schemas.er import ER_MODEL_ID, TrustPolicy, TrustThresholds
from robosearch.settings import Tier, get_settings
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim.pass0 import Pass0Batch, pass0_slots
from robosearch.storage.er_store import read_er_plan_record
from robosearch.storage.lake_paths import LakePaths
from tests.unit.pipeline.test_er_bench import GPT
from tests.unit.pipeline.test_er_plan import render_pass0
from tests.unit.sim._er_plan_support import er_config, lake_paths
from tests.unit.test_cli_er import (
    Calls,
    api_row,
    calls,  # noqa: F401  (the fixture)  # pyright: ignore[reportUnusedImport]
    enable_rows,
    er,
    write_prices,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[2]
TASK = "er_agent"
MISSING_ROW = "er_agent row is not enabled in configs/providers.yaml (P7-E5a)"
N_SLOTS = 4


def plan(*args: str) -> Any:
    return er("plan", *args)


def flat(text: str) -> str:
    return " ".join(text.split())


# ================================================================================== the worlds
@dataclass(frozen=True)
class World:
    config: Pass1Config
    root: Path
    lake: LakePaths


@pytest.fixture(scope="module")
def rendered(tmp_path_factory: pytest.TempPathFactory) -> World:
    """A four-slot ``bin_place`` corpus whose Pass 0 frames exist (never written to by a test)."""
    root = tmp_path_factory.mktemp("cli-plan")
    config = er_config("bin_place", N_SLOTS)
    lake = lake_paths(root)
    render_pass0(config, lake, list(range(N_SLOTS)))
    return World(config, root, lake)


@pytest.fixture
def world(rendered: World, tmp_path: Path) -> World:
    """A private copy of the rendered world (the commands write records into it)."""
    target = tmp_path / "world"
    shutil.copytree(rendered.root, target)
    return World(rendered.config, target, lake_paths(target))


@pytest.fixture
def bare(tmp_path: Path) -> World:
    """The same slots with NO Pass 0 frame (Pass 0 has to run)."""
    root = tmp_path / "bare"
    root.mkdir()
    return World(er_config("bin_place", N_SLOTS), root, lake_paths(root))


class Seams:
    """The seams of ``cli_er`` pointed at a world; every build is recorded."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, target: World) -> None:
        self.world = target
        self.built: list[str] = []
        self.pass0_calls: list[tuple[int, ...]] = []
        self.guards = 0
        self.api: _ApiLike | None = None
        self.spent = 0.0
        self.per_call_usd = 0.0
        real_guard = cli_er._make_guard  # pyright: ignore[reportPrivateUsage]

        def lake(settings: object) -> LakePaths:
            del settings
            return target.lake

        def corpus(path: object) -> Pass1Config:
            del path
            return target.config

        def pass0(settings: object, lake_: object, pass1: Pass1Config, cfg: object) -> Any:
            del settings, lake_, cfg
            self.built.append("pass0")

            def run(indices: Sequence[int]) -> Pass0Batch:
                self.pass0_calls.append(tuple(indices))
                return render_pass0(pass1, target.lake, list(indices))

            return run

        def guard(*args: Any, **kwargs: Any) -> ApiGuard:
            self.guards += 1
            return real_guard(*args, **kwargs)

        def reasoner(settings: object, row: object, guard_: object, task: str = "er_bench") -> Any:
            del settings, guard_
            assert task == TASK
            self.built.append(f"reasoner:{getattr(row, 'model', None)}")
            self.api = _ApiLike(self, SceneOracle(target.lake, pass0_slots(target.config)))
            return self.api

        monkeypatch.setattr(cli_er, "_open_lake", lake)
        monkeypatch.setattr(cli_er, "_plan_corpus", corpus)
        monkeypatch.setattr(cli_er, "_plan_pass0_runner", pass0)
        monkeypatch.setattr(cli_er, "_make_guard", guard)
        monkeypatch.setattr(cli_er, "_make_reasoner", reasoner)
        monkeypatch.setattr(ApiGuard, "spent_usd", lambda _self: self.spent)  # type: ignore[misc]


class _ApiLike:
    """The ER mock wearing the identity of the paid provider (task ``er_agent``); a call costs
    ``seams.per_call_usd`` of the (faked) ledger total."""

    def __init__(self, seams: Seams, oracle: SceneOracle) -> None:
        self._seams = seams
        self._inner = MockEmbodiedReasoner(oracle, task=TASK)
        self.info = ProviderInfo(
            provider="gemini_api", model=GPT, revision=None, tier=Tier.API, task=TASK
        )
        self.calls = 0

    def reason_json(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        self._seams.spent += self._seams.per_call_usd
        return self._inner.reason_json(*args, **kwargs)

    def close(self) -> None:
        self._inner.close()


@pytest.fixture
def seams(world: World, monkeypatch: pytest.MonkeyPatch) -> Seams:
    return Seams(monkeypatch, world)


def enable_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: float = 30.0) -> None:
    enable_rows(tmp_path, monkeypatch, {TASK: api_row(budget=budget)})


def policy_file(tmp_path: Path, *, version: int = 1) -> Path:
    policy = TrustPolicy(
        version=version,
        model=ER_MODEL_ID,
        partitions=(),
        thresholds=TrustThresholds(),
        capabilities={},
    )
    path = tmp_path / "trust_policy.yaml"
    text: str = yaml.safe_dump(policy.model_dump(mode="json"))  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    return path


def config_with_policy(tmp_path: Path, policy: Path | None) -> Path:
    """A copy of ``plan.yaml`` whose ``policy_file`` is ``policy`` (absolute; may not exist)."""
    doc = yaml.safe_load(DEFAULT_PLAN_CONFIG_PATH.read_text(encoding="utf-8"))
    doc["policy_file"] = str(policy if policy is not None else tmp_path / "no_such_policy.yaml")
    path = tmp_path / "plan_with_policy.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return path


def cheap(tmp_path: Path) -> Path:
    return write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001)


def dear(tmp_path: Path) -> Path:
    """Estimates above $1 for the four-slot world (8 calls)."""
    return write_prices(tmp_path, input_usd=1000.0, output_usd=5000.0)


def partition_of(text: str) -> str:
    match = re.search(r"^partition: (\S+)$", text, flags=re.MULTILINE)
    assert match, text
    return match.group(1)


def run_dir(name: str) -> Path:
    return get_settings().runs_dir / f"er-plan-{name}"


@pytest.fixture
def nothing_built(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Refuse the guard, the Pass 0 runner and the reasoner (``calls`` also refuses guard calls)."""
    seen: list[str] = []

    def refuse(name: str) -> Any:
        def seam(*args: object, **kwargs: object) -> Any:
            del args, kwargs
            seen.append(name)
            raise AssertionError(f"{name} must not be built here")

        return seam

    monkeypatch.setattr(cli_er, "_make_guard", refuse("guard"))
    monkeypatch.setattr(cli_er, "_plan_pass0_runner", refuse("pass0"))
    monkeypatch.setattr(cli_er, "_make_reasoner", refuse("reasoner"))
    return seen


# ============================================================================ help and docs
def test_help_lists_the_group_every_command_and_documents_the_exit_codes() -> None:
    assert "plan" in er("--help").output
    top = plan("--help").output
    for name in ("dry-run", "run", "report"):
        assert name in top
    for argv in (("dry-run",), ("run",), ("report",)):
        assert "Exit codes" in plan(*argv, "--help").output, argv
    run_help = flat(plan("run", "--help").output)
    for flag in (
        "--mock", "--target-accepted", "--max-usd", "--confirm-estimate", "--allow-api",
        "--retry-failed", "--run-id", "--plan-config", "--corpus-config", "--prices",
    ):  # fmt: skip
        assert flag in run_help
    for text in ("kill switch", "trust policy", "heavy_lock.py", "scenario round robin"):
        assert text in run_help, text
    # the staged commands, not a hand-split YAML (ADR-0023 A-30; `corpus build --stage`)
    for text in (
        "corpus build bench-erplan --stage pass1 [--target-accepted N]",
        "corpus build bench-erplan --stage pass2",
        "annotate --run-id bench-erplan",
        "index --run-id bench-erplan --backend local --index-name bench-erplan",
        "without --stage is refused",
        "Pass 1 would look incomplete",
    ):
        assert text in run_help, text
    for gone in ("<Pass 1 YAML>", "<Pass 2 YAML>", "saved as their own files", "robosearch pass1"):
        assert gone not in run_help, gone
    dry_help = flat(plan("dry-run", "--help").output)
    assert "without --stage is refused" in dry_help and "--stage pass1" in dry_help
    assert "<Pass 1 YAML>" not in dry_help
    assert "--stage pass2" in flat(cli_er._PLAN_PROCEDURE)  # pyright: ignore[reportPrivateUsage]
    doc = flat(cli_er.__doc__ or "")
    for name in (
        "plan dry-run", "plan run", "plan report", "trust_policy.yaml", "STAGES",
        "corpus build bench-erplan --stage pass1", "--stage pass2",
        "annotate --run-id bench-erplan", "WITHOUT ``--stage`` is refused",
    ):  # fmt: skip
        assert name in doc, name
    assert "<Pass 1 YAML>" not in doc and "bare Pass 1" not in doc


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--mock", "--max-usd", "nan"],
        ["run", "--mock", "--max-usd", "inf"],
        ["run", "--mock", "--max-usd", "0"],
        ["run", "--mock", "--target-accepted", "0"],
        ["dry-run", "--target-accepted", "0"],
        ["report", "--mock", "--partition", "x__er-plan-v1__abcd1234"],
        ["report", "--partition", "not-a-partition"],
        ["run", "--mock", "--run-id", "bad/name"],
    ],
)
def test_usage_errors_exit_2_and_build_nothing(
    argv: list[str], calls: Calls, nothing_built: list[str]
) -> None:
    result = plan(*argv)
    assert result.exit_code == 2, result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_built == []


# ====================================================================================== dry-run
def test_dry_run_of_the_real_corpus_is_800_calls_and_about_4_3_dollars_and_needs_approval(
    tmp_path: Path, calls: Calls, nothing_built: list[str]
) -> None:
    prices = write_prices(tmp_path, input_usd=2.0, output_usd=10.0)
    result = plan("dry-run", "--prices", str(prices))
    assert result.exit_code == 0, result.output
    out = flat(result.output)
    assert "400 slot(s)" in out and "800 to call at most" in out
    assert "$4.3200 expected" in out and "suggested --max-usd $5.40" in out
    assert "the user must approve before a paid run" in out
    assert "the paid run needs the user's approval" in out
    assert "--confirm-estimate 4.3200" in out
    assert "stops at 300 accepted plans" in out
    assert f"gemini_api/{ER_MODEL_ID}" in out and "dry run: no request was sent" in out
    assert "heavy_lock.py" in out
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_built == []
    assert not run_dir("bench-erplan").exists()
    as_json = plan("dry-run", "--prices", str(prices), "--json")
    assert as_json.exit_code == 0, as_json.output
    body = json.loads(as_json.output)
    assert (body["n_slots"], body["n_to_call"], body["exit_code"]) == (400, 800, 0)
    assert body["requires_user_confirmation"] is True
    assert body["cost_expected_usd"] == pytest.approx(4.32)
    assert body["suggested_max_usd"] == pytest.approx(5.4)
    small = plan("dry-run", "--prices", str(prices), "--target-accepted", "50")
    assert small.exit_code == 0 and "stops at 50 accepted plans" in flat(small.output)


def test_dry_run_without_a_price_entry_exits_3_and_says_so(
    tmp_path: Path, calls: Calls, nothing_built: list[str]
) -> None:
    result = plan("dry-run", "--prices", str(write_prices(tmp_path, input_usd=None)))
    assert result.exit_code == cli_er.EXIT_NO_PRICE == 3, result.output
    assert "NO PRICE ENTRY" in result.output
    assert f"no price entry for gemini_api/{ER_MODEL_ID}" in flat(result.output)
    assert "800 to call at most" in flat(result.output)
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_built == []
    assert plan("dry-run", "--prices", str(tmp_path / "missing.yaml")).exit_code == 1


def test_dry_run_takes_the_model_from_the_row_else_from_er_model_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = write_prices(tmp_path, model="other-er-model", input_usd=2.0)
    assert plan("dry-run", "--prices", str(prices)).exit_code == 3  # ER_MODEL_ID has no price
    enable_rows(tmp_path, monkeypatch, {TASK: api_row(model="other-er-model")})
    result = plan("dry-run", "--prices", str(prices))
    assert result.exit_code == 0, result.output
    assert "gemini_api/other-er-model" in result.output
    assert "other-er-model__er-plan-v1__" in result.output
    enable_rows(tmp_path, monkeypatch, {}, drop=[TASK], name="providers-none.yaml")
    assert (
        "gemini-robotics-er-2-preview__er-plan-v1__"
        in plan("dry-run", "--prices", str(write_prices(tmp_path, input_usd=2.0))).output
    )


def test_dry_run_counts_the_slots_that_are_already_planned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seams: Seams
) -> None:
    enable_plan(tmp_path, monkeypatch)
    cfg = config_with_policy(tmp_path, policy_file(tmp_path))
    prices = str(cheap(tmp_path))
    fresh = plan("dry-run", "--prices", prices)
    assert fresh.exit_code == 0 and "0 already planned: 8 request(s)" in flat(fresh.output)
    assert "not needed: below $1" in fresh.output
    done = plan(
        "run",
        "--allow-api",
        "--plan-config",
        str(cfg),
        "--prices",
        prices,
        "--target-accepted",
        "2",
    )
    assert done.exit_code == 0, done.output
    after = plan("dry-run", "--prices", prices)
    assert after.exit_code == 0, after.output
    assert "2 already planned: 4 request(s)" in flat(after.output)
    assert "4 to call at most" in flat(after.output)


# ================================================================================ the paid order
def test_a_paid_run_is_refused_without_allow_api_and_builds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls, nothing_built: list[str]
) -> None:
    enable_plan(tmp_path, monkeypatch)
    result = plan("run", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5, result.output
    assert "refused" in result.output and "ROBOSEARCH_ALLOW_API" in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_built == []
    assert not run_dir("bench-erplan").exists()


def test_a_paid_run_without_the_er_agent_row_prints_the_documented_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls, nothing_built: list[str]
) -> None:
    enable_rows(tmp_path, monkeypatch, {}, drop=[TASK])
    result = plan("run", "--allow-api", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5, result.output
    assert MISSING_ROW in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_built == []
    assert not run_dir("bench-erplan").exists()


def test_the_committed_providers_file_has_the_er_agent_row_with_the_d081_ceiling() -> None:
    """The row exists since P7-E5a (D-081); the kill switch is tested on a config without it."""
    from robosearch.settings import load_providers_config

    row = load_providers_config(REPO / "configs" / "providers.yaml").get("er_agent")
    assert row.tier is Tier.API and row.provider == "gemini_api" and row.budget_usd == 40


def test_the_environment_flag_also_allows_but_the_row_check_still_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_rows(tmp_path, monkeypatch, {}, drop=[TASK])
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")
    result = plan("run", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5 and MISSING_ROW in result.output
    assert calls.reasoner == []


def test_a_paid_run_of_a_mock_tier_row_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_rows(tmp_path, monkeypatch, {TASK: {"tier": "mock", "provider": "mock"}})
    result = plan("run", "--allow-api", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5 and "needs tier api" in result.output
    assert calls.reasoner == []


@pytest.mark.parametrize("kind", ["missing", "version0", "garbage"])
def test_without_a_valid_trust_policy_file_the_run_is_refused_cleanly_before_anything_is_built(
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    calls: Calls,
    nothing_built: list[str],
) -> None:
    """A-22: exit 5 with the ``PlanPreconditionError`` message; no guard, reasoner or Pass 0."""
    enable_plan(tmp_path, monkeypatch)
    if kind == "missing":
        policy = None
    elif kind == "version0":
        policy = policy_file(tmp_path, version=0)
    else:
        policy = tmp_path / "trust_policy.yaml"
        policy.write_text("- not\n- a mapping\n", encoding="utf-8")
    cfg = config_with_policy(tmp_path, policy)
    result = plan("run", "--allow-api", "--plan-config", str(cfg), "--prices", str(cheap(tmp_path)))
    assert result.exit_code == cli_er.EXIT_REFUSED == 5, result.output
    out = flat(result.output)
    assert "refused:" in out and "refuse to run until the P7-A9 trust policy exists" in out
    assert "trust_policy.yaml" in out or "no_such_policy.yaml" in out
    assert "Traceback" not in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_built == []
    assert not run_dir("bench-erplan").exists()
    assert "plan stage" not in result.output  # the dry run is not printed for a refused run


def test_a_setup_without_a_policy_file_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls, nothing_built: list[str]
) -> None:
    # The repository now ships a proposed trust_policy.yaml (P7-A9); the refusal is tested on a
    # config whose policy_file does not exist.
    enable_plan(tmp_path, monkeypatch)
    cfg = config_with_policy(tmp_path, None)
    result = plan("run", "--allow-api", "--prices", str(cheap(tmp_path)), "--plan-config", str(cfg))
    assert result.exit_code == 5 and "trust policy" in result.output
    assert calls.reasoner == [] and nothing_built == []


def test_a_paid_run_without_a_price_entry_exits_3_after_the_dry_run_and_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_plan(tmp_path, monkeypatch)
    cfg = config_with_policy(tmp_path, policy_file(tmp_path))
    built: list[str] = []

    def no_pass0(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        built.append("pass0")
        raise AssertionError("Pass 0 must not be built here")

    monkeypatch.setattr(cli_er, "_plan_pass0_runner", no_pass0)
    prices = write_prices(tmp_path, input_usd=None)
    result = plan("run", "--allow-api", "--plan-config", str(cfg), "--prices", str(prices))
    assert result.exit_code == cli_er.EXIT_NO_PRICE == 3, result.output
    out = flat(result.output)
    assert "ER plan dry run" in out and "NO PRICE ENTRY" in out  # the dry run came first
    assert f"no price entry for gemini_api/{ER_MODEL_ID}" in out
    assert calls.reasoner == [] and calls.guard_calls == [] and built == []
    assert not run_dir("bench-erplan").exists()


def test_above_one_dollar_the_run_needs_the_matching_confirmation_and_builds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    """Real bench-erplan.yaml: 800 calls, $4.32 at $2 / $10 per Mtok, above $1."""
    enable_plan(tmp_path, monkeypatch)
    cfg = config_with_policy(tmp_path, policy_file(tmp_path))
    prices = write_prices(tmp_path, input_usd=2.0, output_usd=10.0)
    built: list[str] = []

    def no_pass0(*args: object, **kwargs: object) -> Any:
        del args, kwargs
        built.append("pass0")
        raise AssertionError("Pass 0 must not be built here")

    monkeypatch.setattr(cli_er, "_plan_pass0_runner", no_pass0)
    base = ["run", "--allow-api", "--plan-config", str(cfg), "--prices", str(prices)]
    none = plan(*base)
    assert none.exit_code == cli_er.EXIT_NEEDS_CONFIRMATION == 4, none.output
    out = flat(none.output)
    assert "800 to call at most" in out and "$4.3200 expected" in out
    assert "estimate $4.3200 for 800 call(s)" in out and "--confirm-estimate 4.3200" in out
    assert "heavy_lock.py" in out  # the notice precedes the confirmation
    wrong = plan(*base, "--confirm-estimate", "0.01")
    assert wrong.exit_code == 4
    assert calls.reasoner == [] and calls.guard_calls == [] and built == []
    assert not run_dir("bench-erplan").exists()


def test_a_confirmed_paid_run_builds_in_order_runs_and_obeys_the_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seams: Seams
) -> None:
    enable_plan(tmp_path, monkeypatch)
    cfg = config_with_policy(tmp_path, policy_file(tmp_path))
    prices = dear(tmp_path)  # 8 calls, above $1
    base = ["run", "--allow-api", "--plan-config", str(cfg), "--prices", str(prices)]
    first = plan(*base)
    assert first.exit_code == 4, first.output
    assert seams.built == [] and seams.api is None  # nothing built; the guard only for the price
    figure = re.search(r"--confirm-estimate (\d+\.\d+)", first.output)
    assert figure, first.output
    ok = plan(*base, "--confirm-estimate", figure.group(1))
    assert ok.exit_code == 0, ok.output
    out = flat(ok.output)
    assert "confirmed by --confirm-estimate" in out
    assert out.index("ER plan dry run") < out.index("confirmed by") < out.index("spend limit")
    assert "accepted 4" in out and "spent this run: $" in out
    assert seams.built[0] == f"reasoner:{GPT}" and "pass0" in seams.built
    assert seams.api is not None and seams.api.calls == 8
    # the default --max-usd is 1.25 x the expected cost
    assert f"spend limit --max-usd ${1.25 * float(figure.group(1)):.2f}" in out
    pid = partition_of(ok.output)
    assert pid.startswith(f"{GPT}__er-plan-v1__")
    for job in pass0_slots(seams.world.config):
        assert read_er_plan_record(seams.world.lake, job.episode_id, pid) is not None
    events = (run_dir("bench-erplan") / "manifest.jsonl").read_text(encoding="utf-8")
    assert '"event":"run_start"' in events and '"event":"run_end"' in events
    assert "/" not in "".join(
        v for line in events.splitlines() for v in json.loads(line).values() if isinstance(v, str)
    )
    again = plan(*base, "--confirm-estimate", figure.group(1))  # resumed: a new reasoner, no call
    assert again.exit_code == 0 and seams.api is not None and seams.api.calls == 0
    assert "model calls 0 (ok 0, failed 0)" in flat(again.output)


def test_a_cheap_paid_run_needs_no_confirmation_and_stops_at_max_usd_then_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seams: Seams
) -> None:
    enable_plan(tmp_path, monkeypatch)
    cfg = config_with_policy(tmp_path, policy_file(tmp_path))
    seams.per_call_usd = 0.5  # the faked ledger grows by $0.5 per model call
    base = [
        "run", "--allow-api", "--plan-config", str(cfg), "--prices", str(cheap(tmp_path)),
        "--run-id", "r1",
    ]  # fmt: skip
    stopped = plan(*base, "--max-usd", "1.0")
    assert stopped.exit_code == cli_er.EXIT_INCOMPLETE == 6, stopped.output
    assert "STOPPED" in stopped.output and "stop" in stopped.output.lower()
    assert "confirmed by" not in stopped.output
    assert (run_dir("r1") / "manifest.jsonl").is_file()
    first_calls = seams.api.calls if seams.api else -1
    assert 0 < first_calls < 8
    resumed = plan(*base, "--max-usd", "50")
    assert resumed.exit_code == 0, resumed.output
    assert "accepted 4" in resumed.output
    assert seams.api is not None and seams.api.calls == 8 - first_calls  # a new reasoner: no repeat


def test_the_runner_refusal_is_a_clean_exit_5_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seams: Seams
) -> None:
    """Defence in depth: a precondition error raised by the runner itself is a refusal, not a 1."""
    enable_plan(tmp_path, monkeypatch)
    cfg = config_with_policy(tmp_path, policy_file(tmp_path))
    state = {"n": 0}
    real = er_plan_module.require_trust_policy_file

    def flaky(path: str | Path) -> None:
        state["n"] += 1
        if state["n"] > 1:  # the CLI's own check passed; the runner's check fails
            raise PlanPreconditionError("ER-planned rollouts refuse to run: the file vanished")
        real(path)

    monkeypatch.setattr(er_plan_module, "require_trust_policy_file", flaky)
    result = plan("run", "--allow-api", "--plan-config", str(cfg), "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5, result.output
    assert "the file vanished" in result.output and "Traceback" not in result.output
    assert seams.api is not None and seams.api.calls == 0


# ============================================================================== the mock run
def test_a_mock_run_needs_no_allow_flag_row_price_guard_or_policy(
    seams: Seams, calls: Calls
) -> None:
    result = plan("run", "--mock")
    assert result.exit_code == 0, result.output
    out = flat(result.output)
    assert "no price needed" in out and "ground-truth scene oracle" in out
    assert f"accepted {N_SLOTS}, rejected 0" in out
    assert "model calls 8 (ok 8, failed 0)" in out
    # A-30: accepted and rejected plans per scenario, with the visit order, and the next steps
    assert f"by scenario (scenario_round_robin): bin_place accepted {N_SLOTS} rejected 0" in out
    assert "corpus build bench-erplan --stage pass1" in out
    assert seams.guards == 0 and "reasoner" not in " ".join(seams.built)
    assert calls.reasoner == [] and calls.guard_calls == []
    pid = partition_of(result.output)
    for job in pass0_slots(seams.world.config):
        record = read_er_plan_record(seams.world.lake, job.episode_id, pid)
        assert record is not None and record.status == "accepted"
    assert (run_dir("bench-erplan-mock") / "manifest.jsonl").is_file()


def test_the_mock_run_is_resumable_and_stops_at_the_target(seams: Seams) -> None:
    first = plan("run", "--mock", "--target-accepted", "2")
    assert first.exit_code == 0, first.output
    assert "stopped: target_accepted (target 2 accepted)" in flat(first.output)
    assert "accepted 2, rejected 0" in flat(first.output)
    pid = partition_of(first.output)
    jobs = pass0_slots(seams.world.config)
    assert read_er_plan_record(seams.world.lake, jobs[2].episode_id, pid) is None
    more = plan("run", "--mock", "--target-accepted", "4")
    assert more.exit_code == 0 and "2 already planned before this run" in flat(more.output)
    assert "model calls 4 " in flat(more.output)
    again = plan("run", "--mock", "--target-accepted", "4")
    assert "model calls 0 " in flat(again.output)


def test_the_mock_run_renders_a_missing_pass0_frame_through_the_runner_and_says_so(
    bare: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    seams = Seams(monkeypatch, bare)
    result = plan("run", "--mock", "--target-accepted", "2", "--run-id", "m2")
    assert result.exit_code == 0, result.output
    out = flat(result.output)
    assert "4 slot(s) have no Pass 0 frame yet" in out
    assert "heavy_lock.py" in out and "Pass 0 renders the t=0 frames" in out
    assert seams.pass0_calls and "accepted 2" in out
    assert run_dir("m2").is_dir()


def test_a_mock_run_with_a_bad_config_is_an_error_not_a_traceback(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 7\n", encoding="utf-8")
    result = plan("run", "--mock", "--plan-config", str(bad))
    assert result.exit_code == 1 and "error:" in result.output
    assert "Traceback" not in result.output
    assert plan("dry-run", "--corpus-config", str(tmp_path / "missing.yaml")).exit_code == 1


# ===================================================================================== report
def test_report_prints_the_evaluation_with_a_stable_digest_and_builds_nothing(
    seams: Seams, calls: Calls
) -> None:
    run = plan("run", "--mock")
    assert run.exit_code == 0, run.output
    seams.built.clear()
    pid = partition_of(run.output)
    expected = evaluate_plans(seams.world.lake, seams.world.config, pid)
    first = plan("report", "--mock")
    assert first.exit_code == 0, first.output
    assert f"ER plan evaluation, partition {pid}" in first.output
    assert f"report digest: {expected.digest}" in first.output
    assert f"planned {N_SLOTS} (accepted {N_SLOTS}, rejected 0)" in flat(first.output)
    assert f"bin_place: accepted {N_SLOTS}, rejected 0" in flat(first.output)
    assert "visit order: scenario_round_robin" in first.output
    assert plan("report", "--partition", pid).output == first.output  # the same records, same text
    assert plan("report", "--mock").output == first.output
    assert calls.reasoner == [] and calls.guard_calls == [] and seams.guards == 0
    assert seams.built == []  # neither a Pass 0 runner nor a reasoner
    raw = plan("report", "--mock", "--json")
    assert raw.exit_code == 0
    assert raw.output.encode() == expected.to_bytes()
    assert hashlib.sha256(raw.output.encode()).hexdigest() == expected.digest
    assert not (get_settings().reports_dir / "p7" / "er-plan").exists()  # nothing without --write


def test_report_write_is_idempotent_and_never_replaces_different_bytes(seams: Seams) -> None:
    run = plan("run", "--mock")
    pid = partition_of(run.output)
    path = get_settings().reports_dir / "p7" / "er-plan" / pid / "report.json"
    written = plan("report", "--mock", "--write")
    assert written.exit_code == 0, written.output
    assert f"written: data/reports/p7/er-plan/{pid}/report.json" in written.output
    expected = evaluate_plans(seams.world.lake, seams.world.config, pid)
    assert path.read_bytes() == expected.to_bytes()
    assert plan("report", "--mock", "--write").exit_code == 0  # identical bytes: fine
    path.write_bytes(b'{"other": 1}\n')
    refused = plan("report", "--mock", "--write")
    assert refused.exit_code == 1, refused.output
    assert "never overwritten" in flat(refused.output)
    assert path.read_bytes() == b'{"other": 1}\n'
    assert not [p for p in path.parent.iterdir() if p.name != "report.json"]  # no temp left over


def test_report_without_any_record_is_an_error_and_writes_nothing(seams: Seams) -> None:
    result = plan("report", "--mock", "--write")
    assert result.exit_code == 1, result.output
    assert "no plan record of partition" in flat(result.output)
    assert not (get_settings().reports_dir / "p7" / "er-plan").exists()
    del seams
