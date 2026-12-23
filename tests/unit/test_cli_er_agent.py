# ruff: noqa: F811
"""``robosearch er agent``: the E1 agent experiment commands of ``cli_er.py`` (ADR-0023 A-18 to
A-25; task P7-E2c).

Hermetic like ``test_cli_er.py``: the reasoner is the ER mock (wearing the identity of the paid
provider where the paid path is exercised), the simulator, the sealed-outcome reader and the corpus
tools are the in-memory fakes of ``robosearch.agentic.fakes``, the price table is a file under
``tmp_path``. No network, no key, no renderer, no model. Every refusal test asserts that NOTHING was
built (no reasoner, no simulator, no vault, no tools).

Exit codes exercised: 0 (done), 1 (error), 2 (usage), 3 (no price), 4 (above $1 or 1,000 calls
without the user's confirmation), 5 (refused: api not allowed, ``er_agent`` row absent), 6
(incomplete: STOP file, ``--max-usd``, ``--max-total-calls``, a pre-registered stop).
"""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from robosearch import cli_er
from robosearch.agentic.config import load_agent_config, prompt_set_sha256
from robosearch.agentic.estimate import run_estimate
from robosearch.agentic.fakes import FakePhysics, FakeSim, FakeToolbox, FakeVault
from robosearch.agentic.harness import RunSummary
from robosearch.agentic.tools import EmptyToolbox
from robosearch.providers.base import ERAgentRequest, ERAgentTurn, ProviderInfo, Usage
from robosearch.providers.mock_er import MockERAgent
from robosearch.settings import Tier, get_settings
from tests.unit.pipeline.test_er_bench import GPT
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


# ================================================================================== helpers
def agent(*args: str) -> Any:
    return er("agent", *args)


def write_config(tmp_path: Path, **overrides: Any) -> Path:
    """A copy of ``er_agent.yaml`` with a small task set (and any ``section.key`` override)."""
    doc = yaml.safe_load((REPO / "configs" / "agentic" / "er_agent.yaml").read_text("utf-8"))
    doc["experiment"].update(n_tasks=6, pilot_pairs=3)
    doc["stops"].update(check_after_pairs=2)
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        doc[section][key] = value
    path = tmp_path / "er_agent_small.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return path


def cheap(tmp_path: Path) -> Path:
    """Prices whose estimates stay far below $1."""
    return write_prices(tmp_path, input_usd=0.0001, output_usd=0.0001)


def dear(tmp_path: Path) -> Path:
    """Prices whose estimates are above $1 (the user must approve them)."""
    return write_prices(tmp_path, input_usd=1000.0, output_usd=5000.0)


def enable_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, budget: float = 30.0) -> None:
    enable_rows(tmp_path, monkeypatch, {TASK: api_row(budget=budget)})


def data_dir() -> Path:
    return get_settings().data_dir


def run_dir(name: str) -> Path:
    return get_settings().runs_dir / f"er-agent-{name}"


class ApiLikeAgent(MockERAgent):
    """The agent mock wearing the identity of the paid provider (its partition), optionally with a
    cost per turn (what the guard would have recorded)."""

    def __init__(self, *, cost_usd: float = 0.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._cost = cost_usd

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="gemini_api", model=GPT, revision=None, tier=Tier.API, task=TASK
        )

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        turn = super().agent_turn(request, timeout_sec=timeout_sec)
        if not self._cost:
            return turn
        usage = Usage(calls=1, input_tokens=100, output_tokens=10, cost_usd=self._cost)
        return dataclasses.replace(turn, usage=usage)


class _Tools:
    """What ``_open_agent_tools`` returns: ``toolbox_for`` and ``close``."""

    def __init__(self, declarations: Any) -> None:
        self._declarations = declarations
        self.closed = False

    def toolbox_for(self, task: Any, arm: Any) -> Any:
        del task
        return EmptyToolbox() if arm == "n" else FakeToolbox(self._declarations)

    def close(self) -> None:
        self.closed = True


class Rig:
    """The seams of the paid path pointed at in-memory fakes; ``built`` records every build."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, agent_mock: ApiLikeAgent | None = None):
        self.physics = FakePhysics()
        self.built: list[str] = []
        self.agent = agent_mock or ApiLikeAgent()
        self.tools: _Tools | None = None
        declarations = load_agent_config().search_declarations()

        def reasoner(settings: object, row: object, guard: object, task: str = "er_bench") -> Any:
            del settings, guard
            assert task == TASK
            self.built.append(f"reasoner:{getattr(row, 'model', None)}")
            return self.agent

        def sim(lake: object) -> Any:
            del lake
            self.built.append("sim")
            return FakeSim(self.physics)

        def vault(lake: object) -> Any:
            del lake
            self.built.append("vault")
            return FakeVault(self.physics)

        def tools(settings: object, lake: object, config: object) -> Any:
            del settings, lake, config
            self.built.append("tools")
            self.tools = _Tools(declarations)
            return self.tools

        def corpus(settings: object, lake: object, config: object) -> Any:
            del settings, lake, config
            self.built.append("corpus")
            return frozenset(), {
                "episodes": 3,
                "unreadable": 0,
                "scene_digests": 0,
                "scene_digests_sha256": "0" * 64,
            }

        monkeypatch.setattr(cli_er, "_make_reasoner", reasoner)
        monkeypatch.setattr(cli_er, "_agent_sim", sim)
        monkeypatch.setattr(cli_er, "_make_vault", vault)
        monkeypatch.setattr(cli_er, "_open_agent_tools", tools)
        monkeypatch.setattr(cli_er, "_agent_corpus", corpus)


@pytest.fixture
def nothing_else_built(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Refuse the simulator, the vault and the tools too (``calls`` refuses the reasoner)."""
    seen: list[str] = []

    def refuse(name: str) -> Any:
        def seam(*args: object, **kwargs: object) -> Any:
            del args, kwargs
            seen.append(name)
            raise AssertionError(f"{name} must not be built here")

        return seam

    monkeypatch.setattr(cli_er, "_agent_sim", refuse("sim"))
    monkeypatch.setattr(cli_er, "_make_vault", refuse("vault"))
    monkeypatch.setattr(cli_er, "_open_agent_tools", refuse("tools"))
    return seen


def estimate_of(pairs: int, *, input_usd: float, output_usd: float, done: int = 0) -> Any:
    from robosearch.agentic.estimate import TokenModel
    from robosearch.providers.gemini_robotics import load_token_config

    tokens = load_token_config()
    model = TokenModel(
        image_tokens=tokens.image_tokens(height=240, width=320),
        chars_per_token=tokens.chars_per_token,
        tool_declaration_tokens=tokens.agent_tool_declaration_tokens,
        history_growth_tokens_per_turn=tokens.agent_history_growth_tokens_per_turn,
        input_safety_factor=tokens.input_safety_factor,
    )
    return run_estimate(
        load_agent_config(),
        model,
        pairs=pairs,
        done_pairs=done,
        input_usd_per_mtok=input_usd,
        output_usd_per_mtok=output_usd,
    )


def last_value(text: str, prefix: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith(prefix)]
    assert lines, (prefix, text)
    return lines[-1][len(prefix) :].strip()


# ============================================================================ help and docs
def test_help_lists_the_group_every_command_and_documents_the_exit_codes() -> None:
    assert "agent" in er("--help").output
    top = agent("--help").output
    for name in ("prompts", "dry-run", "run", "report", "status"):
        assert name in top
    for argv in (("prompts",), ("dry-run",), ("run",), ("report",), ("status",)):
        assert "Exit codes" in agent(*argv, "--help").output, argv
    run_help = " ".join(agent("run", "--help").output.split())
    for flag in (
        "--pilot", "--mock", "--real-sim", "--max-usd", "--max-total-calls", "--confirm-estimate",
        "--allow-api", "--run-id", "--resume", "--override-stop", "--agent-config", "--prices",
    ):  # fmt: skip
        assert flag in run_help
    assert "kill switch" in run_help and "pre-registered stop" in run_help
    doc = " ".join((cli_er.__doc__ or "").split())
    for name in ("agent prompts", "agent dry-run", "agent run", "agent report", MISSING_ROW):
        assert name in doc
    assert cli_er.EXIT_OK == 0 and cli_er.EXIT_REFUSED == 5 and cli_er.EXIT_INCOMPLETE == 6


# ===================================================================================== prompts
def test_prompts_prints_the_prompt_set_and_its_digest_and_builds_nothing(
    calls: Calls, nothing_else_built: list[str]
) -> None:
    config = load_agent_config()
    result = agent("prompts")
    assert result.exit_code == 0, result.output
    digest = prompt_set_sha256(config)
    assert result.output.strip().endswith(f"prompt set sha256: {digest}")
    for text in (
        " ".join(config.prompts.system_instruction.split()),
        config.prompts.tool_sentence,
        config.prompts.forced_finish,
        *config.prompts.goal_sentences,
        *config.tools.descriptions,
    ):
        assert text in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []


def test_prompts_json_carries_the_digest_and_the_tool_schema_digests() -> None:
    config = load_agent_config()
    result = agent("prompts", "--json")
    assert result.exit_code == 0, result.output
    body = json.loads(result.output)
    assert body["prompt_set_sha256"] == prompt_set_sha256(config)
    assert set(body["tool_schema_sha256"]) == {d.name for d in config.all_declarations()}
    assert body["prompts"]["system_instruction"] == config.prompts.system_instruction
    assert agent("prompts", "--json").output == result.output  # deterministic


def test_the_digest_is_over_the_prompt_text_and_a_bad_config_is_an_error(tmp_path: Path) -> None:
    other = write_config(tmp_path, limits__max_attempts=2)
    base = json.loads(agent("prompts", "--json").output)["prompt_set_sha256"]
    # the limits are in the task prompt text only through the rendered sentence, not the template:
    # the pin is over the template and the descriptions, so a limit change keeps the digest
    assert (
        json.loads(agent("prompts", "--json", "--agent-config", str(other)).output)[
            "prompt_set_sha256"
        ]
        == base
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: nope\n", encoding="utf-8")
    result = agent("prompts", "--agent-config", str(bad))
    assert result.exit_code == 1 and "error:" in result.output


# ====================================================================================== dry-run
def test_dry_run_without_a_price_entry_prints_calls_and_tokens_and_exits_3(
    tmp_path: Path, calls: Calls, nothing_else_built: list[str]
) -> None:
    result = agent("dry-run", "--prices", str(write_prices(tmp_path, input_usd=None)))
    assert result.exit_code == cli_er.EXIT_NO_PRICE == 3, result.output
    assert "no price entry for gemini_api/" in result.output
    assert "1100 call(s)" in result.output and "66 call(s)" in result.output
    assert "n/a (no price)" in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []


def test_dry_run_prints_calls_tokens_and_usd_per_arm_pilot_full_and_the_limits(
    tmp_path: Path, calls: Calls
) -> None:
    prices = write_prices(tmp_path, input_usd=2.0, output_usd=10.0)
    result = agent("dry-run", "--prices", str(prices), "--pilot")
    assert result.exit_code == 0, result.output
    pilot = estimate_of(6, input_usd=2.0, output_usd=10.0)
    full = estimate_of(100, input_usd=2.0, output_usd=10.0)
    out = result.output
    for arm in (pilot.arm_n, pilot.arm_t):
        line = last_value(out, f"arm {arm.arm.upper()}:")
        assert f"{arm.turns} turn(s)/episode" in line
        assert f"input {arm.input_tokens} tok" in line and f"output {arm.output_tokens} tok" in line
        assert f"${pilot.usd(arm):.4f}" in line
    assert f"per pair: {pilot.calls_per_pair} call(s)" in out
    assert f"{pilot.total_calls} call(s)" in last_value(out, "pilot:")
    assert f"${pilot.total_usd:.4f}" in last_value(out, "pilot:")
    assert f"{full.total_calls} call(s)" in last_value(out, "full :")
    assert f"${full.total_usd:.4f}" in last_value(out, "full :")
    assert f"estimate_usd_per_pair ${pilot.usd_per_pair:.4f}" in out
    # the default limits are 1.25 x the estimate of the selected variant
    assert f"--max-usd default 1.25 x estimate = ${1.25 * pilot.total_usd:.4f}" in out
    assert (
        f"--max-total-calls default 1.25 x estimate = {math.ceil(1.25 * pilot.total_calls)}" in out
    )
    assert "partition gemini-robotics-er-2-preview__er-agent-v1__" in out
    assert "prices sha256" in out and "STOP file:" in out
    assert "scripts/heavy_lock.py" in out  # the run renders
    assert "dry run: no request was sent and nothing was written" in out
    assert calls.reasoner == [] and calls.guard_calls == []
    assert not (data_dir() / "runs").exists() or not list((data_dir() / "runs").glob("er-agent-*"))


def test_dry_run_matches_the_a21_budget_figures_in_order_of_magnitude(tmp_path: Path) -> None:
    """The ADR's reference: $0.175 and 11 calls per pair at $2 / $10 per Mtok (the token model is
    an estimate: within a factor of 1.5, and the call count is exact)."""
    est = estimate_of(1, input_usd=2.0, output_usd=10.0)
    config = load_agent_config()
    assert est.calls_per_pair == config.budget.expected_calls_per_pair == 11
    assert est.usd_per_pair is not None
    ratio = est.usd_per_pair / config.budget.expected_usd_per_pair
    assert 0.67 < ratio < 1.5, ratio


def test_dry_run_json_and_confirmation_figures(tmp_path: Path) -> None:
    result = agent("dry-run", "--prices", str(dear(tmp_path)), "--pilot", "--json")
    assert result.exit_code == 0, result.output
    body = json.loads(result.output)
    pilot = estimate_of(6, input_usd=1000.0, output_usd=5000.0)
    assert (
        body["variant"] == "pilot" and body["pilot"]["pairs"] == 6 and body["full"]["pairs"] == 100
    )
    assert body["pilot"]["calls"] == pilot.total_calls == 66
    assert body["pilot"]["usd"] == pytest.approx(pilot.total_usd)
    assert body["estimate_usd_per_pair"] == pytest.approx(pilot.usd_per_pair)
    assert body["max_usd_default"] == pytest.approx(1.25 * pilot.total_usd)
    assert body["max_total_calls_default"] == math.ceil(1.25 * 66)
    assert body["requires_user_confirmation"] is True
    assert body["er_agent_row"] is True  # the row exists since P7-E5a (D-081 ceiling 30)
    text = agent("dry-run", "--prices", str(dear(tmp_path)), "--pilot").output
    assert f"--confirm-estimate {pilot.total_usd:.4f}" in text
    cheap_text = agent("dry-run", "--prices", str(cheap(tmp_path)), "--pilot").output
    assert "not needed: below $1 and 1,000 calls" in cheap_text
    # the full run is above 1,000 calls whatever the price
    full = json.loads(agent("dry-run", "--prices", str(cheap(tmp_path)), "--json").output)
    assert full["variant"] == "full" and full["requires_user_confirmation"] is True


def test_dry_run_takes_the_model_from_the_row_else_from_er_model_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = write_prices(tmp_path, model="gemini-test-model", input_usd=1.0, output_usd=2.0)
    enable_rows(tmp_path, monkeypatch, {TASK: api_row(model="gemini-test-model")})
    out = agent("dry-run", "--prices", str(prices)).output
    assert (
        "model gemini-test-model" in out
        and "er_agent row of configs/providers.yaml: enabled" in out
    )
    enable_rows(tmp_path, monkeypatch, {}, drop=[TASK], name="providers-norow.yaml")
    absent = agent("dry-run", "--prices", str(write_prices(tmp_path)))
    assert absent.exit_code == 0, absent.output
    assert f"model {GPT}" in absent.output and "NOT enabled" in absent.output


def test_dry_run_counts_only_the_pairs_not_yet_done_of_a_run_id(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    done = agent("run", "--mock", "--pilot", "--run-id", "x", "--agent-config", str(config))
    assert done.exit_code == 0, done.output
    prices = write_prices(tmp_path, input_usd=2.0, output_usd=10.0)
    out = agent(
        "dry-run", "--run-id", "x", "--agent-config", str(config), "--prices", str(prices), "--json"
    )
    body = json.loads(out.output)
    assert body["full"]["pairs"] == 6 and body["full"]["done_pairs"] == 3
    assert body["full"]["remaining_calls"] == 3 * 11
    assert body["full"]["remaining_usd"] == pytest.approx(body["full"]["usd_per_pair"] * 3)
    # the default limits stay those of the whole run (the harness counts a resumed run cumulatively)
    assert body["max_total_calls_default"] == math.ceil(1.25 * 6 * 11)


@pytest.mark.parametrize("argv", [["--run-id", "bad id!"], ["--run-id", "../x"]])
def test_dry_run_usage_errors_exit_2(argv: list[str], tmp_path: Path) -> None:
    result = agent("dry-run", "--prices", str(cheap(tmp_path)), *argv)
    assert result.exit_code == cli_er.EXIT_USAGE == 2, result.output


def test_dry_run_with_an_unreadable_price_file_is_an_error(tmp_path: Path) -> None:
    broken = tmp_path / "prices.yaml"
    broken.write_text("models: [", encoding="utf-8")
    assert agent("dry-run", "--prices", str(broken)).exit_code == 1


# =========================================================================== run: the refusals
def test_a_paid_run_is_refused_without_allow_api_and_builds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls, nothing_else_built: list[str]
) -> None:
    enable_agent(tmp_path, monkeypatch)
    result = agent("run", "--pilot", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == cli_er.EXIT_REFUSED == 5, result.output
    assert "refused" in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []
    assert not run_dir("v1").exists()


def test_a_paid_run_without_the_er_agent_row_prints_the_documented_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls, nothing_else_built: list[str]
) -> None:
    enable_rows(tmp_path, monkeypatch, {}, drop=[TASK])
    result = agent("run", "--pilot", "--allow-api", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5, result.output
    assert MISSING_ROW in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []
    assert not run_dir("v1").exists()


def test_the_committed_providers_file_has_the_er_agent_row_with_the_d081_ceiling() -> None:
    """The row was added at the approval of the pilot (P7-E5a, D-081); the kill switch is tested
    on a config without it (the next test and ``test_a_paid_run_without_the_row_is_refused``)."""
    from robosearch.settings import load_providers_config

    row = load_providers_config(Path(__file__).resolve().parents[2] / "configs" / "providers.yaml")
    agent_row = row.get("er_agent")
    assert agent_row.tier is Tier.API and agent_row.provider == "gemini_api"
    assert agent_row.model == "gemini-robotics-er-2-preview" and agent_row.budget_usd == 40


def test_the_environment_flag_also_allows_but_the_row_check_still_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    enable_rows(tmp_path, monkeypatch, {}, drop=[TASK])
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")
    result = agent("run", "--pilot", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5 and MISSING_ROW in result.output
    assert calls.reasoner == []


def test_a_paid_run_of_a_mock_tier_row_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls
) -> None:
    mock_row = {"tier": "mock", "provider": "mock"}
    enable_rows(tmp_path, monkeypatch, {TASK: mock_row})
    result = agent("run", "--pilot", "--allow-api", "--prices", str(cheap(tmp_path)))
    assert result.exit_code == 5 and "needs tier api" in result.output
    assert calls.reasoner == []


def test_a_paid_run_without_a_price_entry_exits_3_and_sends_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: Calls, nothing_else_built: list[str]
) -> None:
    enable_agent(tmp_path, monkeypatch)
    rig = Rig(monkeypatch)
    monkeypatch.setattr(cli_er, "_make_reasoner", calls_refusing(calls))  # the guard of the fixture
    result = agent(
        "run", "--pilot", "--allow-api", "--prices", str(write_prices(tmp_path, input_usd=None))
    )
    assert result.exit_code == cli_er.EXIT_NO_PRICE, result.output
    assert "no price entry for gemini_api/" in result.output
    assert "agent experiment er-agent-v1" in result.output  # the dry run came first
    assert [b for b in rig.built if b != "corpus"] == []
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []


def calls_refusing(seen: Calls) -> Any:
    def refuse(*args: object, **kwargs: object) -> Any:
        seen.reasoner.append("built")
        raise AssertionError("a reasoner must not be built here")

    return refuse


def test_above_one_dollar_a_paid_run_needs_the_matching_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_agent(tmp_path, monkeypatch)
    rig = Rig(monkeypatch)
    prices = dear(tmp_path)
    plan = estimate_of(6, input_usd=1000.0, output_usd=5000.0)
    base = ["run", "--pilot", "--allow-api", "--prices", str(prices)]
    none = agent(*base)
    assert none.exit_code == cli_er.EXIT_NEEDS_CONFIRMATION == 4, none.output
    assert f"--confirm-estimate {plan.total_usd:.4f}" in none.output
    wrong = agent(*base, "--confirm-estimate", "0.01")
    assert wrong.exit_code == 4
    assert [b for b in rig.built if b != "corpus"] == []  # nothing was built, nothing was sent
    assert not run_dir("v1").exists()
    ok = agent(*base, "--confirm-estimate", f"{plan.total_usd:.4f}")
    assert ok.exit_code == 0, ok.output
    assert "confirmed by --confirm-estimate" in ok.output
    assert rig.built.count("reasoner:" + GPT) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["--max-usd", "nan"],
        ["--max-usd", "inf"],
        ["--max-usd", "0"],
        ["--max-usd", "-1"],
        ["--max-total-calls", "0"],
        ["--max-total-calls", "-3"],
        ["--resume"],
    ],
)
def test_run_usage_errors_exit_2_before_anything_happens(
    argv: list[str], tmp_path: Path, calls: Calls, nothing_else_built: list[str]
) -> None:
    result = agent("run", "--mock", "--agent-config", str(write_config(tmp_path)), *argv)
    assert result.exit_code == cli_er.EXIT_USAGE == 2, (argv, result.output)
    assert calls.reasoner == [] and nothing_else_built == []


def test_real_sim_without_mock_is_a_usage_error(
    calls: Calls, nothing_else_built: list[str]
) -> None:
    result = agent("run", "--real-sim", "--pilot")
    assert result.exit_code == 2 and "--mock" in result.output
    assert calls.reasoner == [] and nothing_else_built == []


def test_a_run_directory_that_exists_needs_resume(tmp_path: Path) -> None:
    config = write_config(tmp_path)
    first = agent("run", "--mock", "--agent-config", str(config))
    assert first.exit_code == 0, first.output
    again = agent("run", "--mock", "--agent-config", str(config))
    assert again.exit_code == 2 and "--resume" in again.output
    assert agent("run", "--mock", "--resume", "--agent-config", str(config)).exit_code == 0


# =============================================================================== run: the paid path
def test_a_cheap_paid_pilot_runs_in_the_fixed_order_and_closes_what_it_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_agent(tmp_path, monkeypatch)
    rig = Rig(monkeypatch)
    config = write_config(tmp_path)
    result = agent(
        "run", "--pilot", "--allow-api", "--prices", str(cheap(tmp_path)),
        "--agent-config", str(config), "--run-id", "p",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.index("agent experiment er-agent-v1") < out.index("spend limit")
    assert "pairs done 3/6" in out and "no success rate is shown here" in out
    # corpus read first (the fresh-scene check), then the paid pieces
    assert rig.built == ["corpus", f"reasoner:{GPT}", "tools", "sim", "vault"]
    assert rig.tools is not None and rig.tools.closed
    assert "spent this run: $0.0000 (ledger)" in out
    assert "STOP file:" in out
    # the run directory holds the frozen task set and a manifest with the corpus block
    manifest = json.loads((run_dir("p") / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["corpus"]["episodes"] == 3 and manifest["status"] == "running"
    assert (run_dir("p") / "tasks.jsonl").is_file()
    # the partition is the paid provider's
    assert manifest["partition_id"].startswith(f"{GPT}__er-agent-v1__")


def test_max_usd_stops_the_run_exit_6_and_resume_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_agent(tmp_path, monkeypatch)
    rig = Rig(monkeypatch, ApiLikeAgent(cost_usd=0.005))
    config = str(write_config(tmp_path))
    prices = write_prices(
        tmp_path, input_usd=1.0, output_usd=5.0
    )  # an estimate of about $0.08/pair
    base = ["run", "--allow-api", "--prices", str(prices), "--agent-config", config]
    stopped = agent(*base, "--run-id", "m", "--max-usd", "0.04")
    assert stopped.exit_code == cli_er.EXIT_INCOMPLETE == 6, stopped.output
    assert "STOPPED: max_usd" in stopped.output and "--resume" in stopped.output
    manifest = json.loads((run_dir("m") / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "stopped" and manifest["stop_reason"] == "max_usd"
    again = agent(*base, "--run-id", "m", "--max-usd", "5", "--resume")
    assert again.exit_code == 0, again.output
    assert "pairs done 6/6" in again.output and "status complete" in again.output
    assert rig.built.count("reasoner:" + GPT) == 2


def test_max_total_calls_stops_the_run_exit_6(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_agent(tmp_path, monkeypatch)
    Rig(monkeypatch)
    result = agent(
        "run", "--allow-api", "--prices", str(cheap(tmp_path)),
        "--agent-config", str(write_config(tmp_path)), "--max-total-calls", "5",
    )  # fmt: skip
    assert result.exit_code == 6, result.output
    assert "STOPPED: max_total_calls" in result.output


def test_a_stop_file_ends_the_run_cleanly_before_the_first_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_agent(tmp_path, monkeypatch)
    rig = Rig(monkeypatch)
    (run_dir("s")).mkdir(parents=True)
    (run_dir("s") / "STOP").write_text("", encoding="utf-8")
    result = agent(
        "run", "--allow-api", "--prices", str(cheap(tmp_path)), "--run-id", "s",
        "--agent-config", str(write_config(tmp_path)),
    )  # fmt: skip
    assert result.exit_code == 6, result.output
    assert "STOPPED: stop_file" in result.output
    assert "turns 0" in result.output and rig.physics.runs == 0


def test_a_leakage_audit_violation_is_an_error_not_a_resumable_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    enable_agent(tmp_path, monkeypatch)
    Rig(monkeypatch)

    class Experiment:
        def run(self, **kwargs: Any) -> RunSummary:
            del kwargs
            return RunSummary("stopped", "leakage_audit", 6, 1, 0, 2, 8, 0, 0.0, 8)

    def build(**kwargs: Any) -> Experiment:
        del kwargs
        return Experiment()

    monkeypatch.setattr(cli_er, "_build_experiment", build)
    result = agent(
        "run", "--allow-api", "--prices", str(cheap(tmp_path)),
        "--agent-config", str(write_config(tmp_path)),
    )  # fmt: skip
    assert result.exit_code == 1, result.output
    assert "leakage audit" in result.output and "INVALID" in result.output


# ============================================================================== run: the mock
def test_a_mock_run_needs_no_allow_flag_row_price_or_provider(
    tmp_path: Path, calls: Calls, nothing_else_built: list[str]
) -> None:
    result = agent("run", "--mock", "--pilot", "--agent-config", str(write_config(tmp_path)))
    assert result.exit_code == 0, result.output
    assert (
        "pairs done 3/6" in result.output
        and "(mock tier: no key, no ledger, no price)" in result.output
    )
    assert "STOP file:" in result.output and "fake simulator" in result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []
    assert (run_dir("v1-mock") / "costs.jsonl").is_file()


def test_a_mock_run_of_the_six_pairs_reports_with_a_stable_digest(tmp_path: Path) -> None:
    config = str(write_config(tmp_path, experiment__pilot_pairs=6))
    done = agent("run", "--mock", "--run-id", "six", "--agent-config", config)
    assert done.exit_code == 0, done.output
    assert "pairs done 6/6" in done.output and "status complete" in done.output
    first = agent("report", "--run-id", "six", "--agent-config", config)
    assert first.exit_code == 0, first.output
    digest = last_value(first.output, "report digest:")
    assert len(digest) == 64
    again = agent("report", "--run-id", "six", "--agent-config", config)
    assert again.output == first.output  # offline, deterministic
    as_json = agent("report", "--run-id", "six", "--agent-config", config, "--json")
    body = json.loads(as_json.output)
    assert body["digest"] == digest and body["pairs_analysed"] == 6
    assert body["leakage_audit"]["valid"] is True and body["leakage_audit"]["count"] == 0
    assert body["schema"] == "er-agent-report-v1" and body["interim"] is None
    assert (
        agent("report", "--run-id", "six", "--agent-config", config, "--json").output
        == as_json.output
    )


def test_the_report_is_rebuilt_from_files_with_the_api_disabled_and_nothing_built(
    tmp_path: Path, calls: Calls, nothing_else_built: list[str]
) -> None:
    config = str(write_config(tmp_path, experiment__pilot_pairs=6))
    assert agent("run", "--mock", "--run-id", "r", "--agent-config", config).exit_code == 0
    result = agent("report", "--run-id", "r", "--agent-config", config)
    assert result.exit_code == 0, result.output
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []


def test_a_mock_pilot_then_resume_finishes_the_run_without_repeating_a_pair(tmp_path: Path) -> None:
    config = str(write_config(tmp_path))
    pilot = agent("run", "--mock", "--pilot", "--run-id", "y", "--agent-config", config)
    assert pilot.exit_code == 0 and "status running" in pilot.output
    costs = (run_dir("y") / "costs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(costs) == 6  # 3 pairs x 2 arms
    full = agent("run", "--mock", "--run-id", "y", "--resume", "--agent-config", config)
    assert full.exit_code == 0, full.output
    assert "pairs done 6/6" in full.output and "status complete" in full.output
    after = (run_dir("y") / "costs.jsonl").read_text(encoding="utf-8").splitlines()
    assert after[:6] == costs and len(after) == 12


def test_a_pre_registered_stop_exits_6_and_needs_the_override_to_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_er, "_make_mock_agent", lambda: MockERAgent(invalid_call_every=2))
    config = str(write_config(tmp_path))
    stopped = agent("run", "--mock", "--run-id", "z", "--agent-config", config)
    assert stopped.exit_code == 6, stopped.output
    assert "STOPPED: invalid_call_rate" in stopped.output
    assert "pre-registered stop" in stopped.output and "--override-stop" in stopped.output
    refused = agent("run", "--mock", "--run-id", "z", "--resume", "--agent-config", config)
    assert refused.exit_code == 6 and "invalid_call_rate" in refused.output
    forced = agent(
        "run", "--mock", "--run-id", "z", "--resume", "--override-stop", "--agent-config", config
    )
    assert forced.exit_code == 0, forced.output
    assert "pairs done 6/6" in forced.output


def test_mock_with_real_sim_uses_the_real_attempt_workers_and_prints_the_heavy_lock_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    physics = FakePhysics()
    built: list[str] = []

    def sim(lake: object) -> Any:
        del lake
        built.append("sim")
        return FakeSim(physics)

    def vault(lake: object) -> Any:
        del lake
        built.append("vault")
        return FakeVault(physics)

    monkeypatch.setattr(cli_er, "_agent_sim", sim)
    monkeypatch.setattr(cli_er, "_make_vault", vault)
    result = agent(
        "run", "--mock", "--real-sim", "--pilot", "--agent-config", str(write_config(tmp_path))
    )
    assert result.exit_code == 0, result.output
    assert built == ["sim", "vault"] and "scripts/heavy_lock.py" in result.output
    assert "real attempt workers" in result.output


def test_max_total_calls_also_applies_to_the_mock_run(tmp_path: Path) -> None:
    result = agent(
        "run", "--mock", "--max-total-calls", "4", "--agent-config", str(write_config(tmp_path))
    )
    assert result.exit_code == 6 and "STOPPED: max_total_calls" in result.output


# ================================================================================ report errors
def test_report_usage_and_error_exit_codes(tmp_path: Path) -> None:
    assert agent("report").exit_code == 2
    assert agent("report", "--run-id", "bad id").exit_code == 2
    missing = agent("report", "--run-id", "nope")
    assert missing.exit_code == 1 and "no run 'nope'" in missing.output
    config = str(write_config(tmp_path))
    assert (
        agent("run", "--mock", "--pilot", "--run-id", "part", "--agent-config", config).exit_code
        == 0
    )
    refused = agent("report", "--run-id", "part", "--agent-config", config)
    assert refused.exit_code == 1 and "allow_partial" in refused.output  # no effect peeking
    interim = agent("report", "--run-id", "part", "--agent-config", config, "--allow-partial")
    assert interim.exit_code == 0, interim.output
    assert "interim, not for decision" in interim.output


# ============================================================== RV3f: resume, status, provider
def _walk(value: object) -> list[str]:
    """Every key and string leaf of a JSON value."""
    if isinstance(value, dict):
        items = cast("dict[str, object]", value)
        return [str(k) for k in items] + [t for v in items.values() for t in _walk(v)]
    if isinstance(value, list):
        return [t for v in cast("list[object]", value) for t in _walk(v)]
    return [value] if isinstance(value, str) else []


def test_resume_with_another_prompt_set_is_a_usage_error_and_builds_nothing(
    tmp_path: Path, calls: Calls, nothing_else_built: list[str]
) -> None:
    config = str(write_config(tmp_path))
    first = agent("run", "--mock", "--pilot", "--run-id", "m", "--agent-config", config)
    assert first.exit_code == 0, first.output
    (tmp_path / "other").mkdir()
    changed = str(write_config(tmp_path / "other", prompts__forced_finish="Finish now."))
    refused = agent("run", "--mock", "--resume", "--run-id", "m", "--agent-config", changed)
    assert refused.exit_code == 2, refused.output
    assert "--resume refused" in refused.output and "prompt_set_sha256" in refused.output
    assert calls.reasoner == [] and nothing_else_built == []
    # the unchanged configuration still resumes
    ok = agent("run", "--mock", "--resume", "--run-id", "m", "--agent-config", config)
    assert ok.exit_code == 0, ok.output


def test_a_provider_outage_exits_6_excludes_nothing_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.schemas.errors import ProviderUnavailableError

    class Down(MockERAgent):
        def agent_turn(
            self, request: ERAgentRequest, *, timeout_sec: float | None = None
        ) -> ERAgentTurn:
            raise ProviderUnavailableError("the ledger cannot be written")

    monkeypatch.setattr(cli_er, "_make_mock_agent", lambda: Down())
    config = str(write_config(tmp_path))
    stopped = agent("run", "--mock", "--run-id", "down", "--agent-config", config)
    assert stopped.exit_code == 6, stopped.output
    assert "STOPPED: provider_unavailable" in stopped.output and "nothing was" in stopped.output
    assert not (run_dir("down") / "excluded.jsonl").exists()
    monkeypatch.setattr(cli_er, "_make_mock_agent", lambda: MockERAgent())
    done = agent("run", "--mock", "--run-id", "down", "--resume", "--agent-config", config)
    assert done.exit_code == 0 and "pairs done 6/6" in done.output, done.output
    assert "excluded 0" in done.output


def test_a_run_ends_with_the_mechanics_numbers_as_a_report_not_a_stop(tmp_path: Path) -> None:
    config = str(write_config(tmp_path))
    done = agent("run", "--mock", "--pilot", "--run-id", "mech", "--agent-config", config)
    assert done.exit_code == 0, done.output
    assert "mechanics over 3 pair(s) (a report, not an automatic stop)" in done.output
    assert "failed turns / model turns" in done.output and "invalid-call rate" in done.output
    assert "within the limit" in done.output


def test_status_is_offline_and_shows_mechanics_but_no_outcome(
    tmp_path: Path, calls: Calls, nothing_else_built: list[str]
) -> None:
    config = str(write_config(tmp_path))
    assert (
        agent("run", "--mock", "--pilot", "--run-id", "st", "--agent-config", config).exit_code == 0
    )
    text = agent("status", "--run-id", "st", "--agent-config", config)
    assert text.exit_code == 0, text.output
    for fragment in (
        "pairs: done 3/6", "excluded 0", "remaining 3", "live call(s)", "per finished pair",
        "invalid-call rate", "= failed / model turns", "tool use, arm T:",
        "pre-registered stop (after 2 pair(s)): passed", "mechanics over 3 pair(s)",
    ):  # fmt: skip
        assert fragment in text.output, fragment
    assert calls.reasoner == [] and calls.guard_calls == [] and nothing_else_built == []
    body = json.loads(agent("status", "--run-id", "st", "--agent-config", config, "--json").output)
    assert body["pairs"]["done"] == 3 and body["status"] == "running"
    assert body["turns"]["invalid_call_rate"] == 0.0
    assert (
        set(body["tool_use"]) == {"n", "t"}
        and body["tool_use"]["n"].get("search_past_cases") is None
    )
    assert body["tool_use"]["t"]  # the mock arm T used its tools
    assert body["stop_rule"]["state"] == "passed" and body["mechanics"]["pairs"] == 3
    for word in _walk(body):
        assert "success" not in word.lower() and "task_" not in word.lower(), word
    assert "success rate" not in text.output.replace("no success rate is shown", "")
    assert agent("status", "--run-id", "st", "--agent-config", config, "--json").output == (
        agent("status", "--run-id", "st", "--agent-config", config, "--json").output
    )


def test_status_shows_a_stop_and_an_unfinished_episode_and_its_error_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_er, "_make_mock_agent", lambda: MockERAgent(invalid_call_every=2))
    config = str(write_config(tmp_path))
    assert agent("run", "--mock", "--run-id", "bad", "--agent-config", config).exit_code == 6
    body = json.loads(agent("status", "--run-id", "bad", "--agent-config", config, "--json").output)
    assert body["status"] == "stopped" and body["stop_reason"] == "invalid_call_rate"
    assert body["stop_rule"]["state"] == "fired: invalid_call_rate"
    assert body["mechanics"]["invalid_call_rate_within_limit"] is False
    assert agent("status").exit_code == 2
    assert agent("status", "--run-id", "bad id").exit_code == 2
    missing = agent("status", "--run-id", "nope")
    assert missing.exit_code == 1 and "no run" in missing.output


def test_a_report_of_an_operational_stop_is_interim_and_a_pre_registered_stop_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = str(write_config(tmp_path))
    stopped = agent(
        "run", "--mock", "--max-total-calls", "4", "--run-id", "ops", "--agent-config", config
    )
    assert stopped.exit_code == 6
    refused = agent("report", "--run-id", "ops", "--agent-config", config)
    assert refused.exit_code == 1 and "max_total_calls" in refused.output
    interim = agent("report", "--run-id", "ops", "--agent-config", config, "--allow-partial")
    assert interim.exit_code == 0 and "interim, not for decision" in interim.output
    monkeypatch.setattr(cli_er, "_make_mock_agent", lambda: MockERAgent(invalid_call_every=2))
    assert agent("run", "--mock", "--run-id", "pre", "--agent-config", config).exit_code == 6
    clean = agent("report", "--run-id", "pre", "--agent-config", config, "--json")
    assert clean.exit_code == 0, clean.output
    assert json.loads(clean.output)["interim"] is None  # reports mechanics, never efficacy


# ============================================================================= process rules
def test_the_mock_run_never_imports_the_renderer(tmp_path: Path) -> None:
    """A-18 rule 1: the loop process (here the whole CLI process) leaves ``mujoco`` out."""
    config = write_config(tmp_path)
    probe = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from robosearch.cli import app\n"
        f"r = CliRunner().invoke(app, ['er', 'agent', 'run', '--mock', '--pilot',\n"
        f"                              '--agent-config', {str(config)!r}])\n"
        "assert r.exit_code == 0, r.output\n"
        "heavy = ('mujoco', 'glfw', 'torch', 'lightgbm')\n"
        "bad = [m for m in sys.modules\n"
        "       if m.split('.')[0] in heavy or m.startswith('google.genai')]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        env={**_env(), "ROBOSEARCH_DATA_DIR": str(tmp_path / "proc-data")},
    )
    assert done.returncode == 0, done.stderr[-1500:] + done.stdout[-500:]


def _env() -> dict[str, str]:
    import os

    keep = ("PATH", "HOME", "VIRTUAL_ENV", "LANG", "LC_ALL", "TMPDIR")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(HF_HUB_OFFLINE="1", ROBOSEARCH_ENV_FILE="")
    return env
