"""P8-X1 tuning iteration 1: the registry-true fix instructions of the repair message, the new
prompt versions (``casp-gen-v2``, ``casp-b4-v2``) and the new partition they imply.

No model, no network. The replay test uses tiny inline sources that have the shape of the refused
programs of the dev runs; it also replays the stored cells of the two dev run directories when
they are present on this machine (skipped with a reason otherwise).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Final

import pytest
from pydantic import JsonValue

from robosearch.casp.bench.b4 import B4_PROMPT_VERSION, load_b4_prompt
from robosearch.casp.bench.drivers import prepare_p
from robosearch.casp.generate import (
    REPAIR_TEXT_VERSION,
    LoopOptions,
    build_repair_message,
)
from robosearch.casp.lang.errors import VALIDATION_CODES, PolicyValidationError
from robosearch.casp.lang.limits import ValidatorLimits
from robosearch.casp.lang.validator import validate
from robosearch.casp.registry import (
    FIELD_ALIASES,
    CapabilityRegistry,
    load_prompt,
    load_registry,
    primitive_params,
)
from robosearch.casp.repair import RepairAdvisor, fix_instructions
from robosearch.casp.session import PrepareRequest, options_digest
from robosearch.providers.mock_policy import MockPolicyGenerator, fenced
from robosearch.schemas import ValidationErrorInfo

from ._support import CONFIG_DIR, make_task, run_task
from ._support import config as generator_config

pytestmark = pytest.mark.unit

REPO: Final[Path] = Path(__file__).resolve().parents[4]
INDEX: Final[str] = "bench-diverse"
V1_PROMPT_SHA256: Final[str] = "095406cb673ba4e0e2004e47ea9628fc7014dee250b0ff25cf1ba5337a479d0d"
V2_PROMPT_SHA256: Final[str] = "fadcc24b24cfa7929de1054a384ef9f1c676cf17075eccbac51d375e4a5f87ef"
B4_V1_PROMPT_SHA256: Final[str] = "add349ef02509fe4d0025bf3684b6640721012b1fc176bdab856cd5f2686b9c2"
RUN_DIRS: Final[tuple[str, ...]] = ("casp-p8-x1-p0", "casp-p8-pb-a8")


@cache
def registry() -> CapabilityRegistry:
    return load_registry(CONFIG_DIR / "sdk.yaml")


@cache
def advisor() -> RepairAdvisor:
    return RepairAdvisor.from_registry(registry(), index_name=INDEX)


def _prog(*body: str) -> str:
    """A policy source: the entry line, then each ``body`` line indented by four spaces."""
    return "\n".join(["def policy(ctx, objective):", *(f"    {line}" for line in body), ""])


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _errors_of(source: str) -> tuple[ValidationErrorInfo, ...]:
    reg = registry()
    try:
        validate(
            source,
            primitive_names=frozenset(e.name for e in reg.entries),
            limits=ValidatorLimits(),
            primitive_params=primitive_params(reg),
        )
    except PolicyValidationError as exc:
        return tuple(
            ValidationErrorInfo(code=i.code, line=i.line, message=i.message, hint=i.hint)
            for i in exc.errors
        )
    return ()


def _fixes(
    source: str, params: Mapping[str, JsonValue] | None = None, *, use_advisor: bool = True
) -> list[tuple[str, str]]:
    errors = _errors_of(source)
    assert errors, "the fixture source must be refused by the validator"
    objective: dict[str, JsonValue] = {
        "question": "",
        "intent": "other",
        "params": dict(params or {}),
    }
    out = fix_instructions(
        errors,
        source=source,
        advisor=advisor() if use_advisor else None,
        objective=objective,
    )
    return [(e.code, t or "") for e, t in zip(errors, out, strict=True)]


# ===================================================================== one test per code
def test_star_star_names_the_explicit_keyword_form_of_the_offending_call() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(**objective["params"]["f"])\n'
        "    return ctx.result(items=pool)\n"
    )
    params: dict[str, JsonValue] = {"f": {"task_type": "x", "robot_model": "y"}}
    ((code, text),) = _fixes(source, params)
    assert code == "ForbiddenSyntax" and text.startswith("line 2:")
    assert "`**` is not allowed" in text
    assert (
        "ctx.episodes(robot_model=objective['params']['f']['robot_model'], "
        "task_type=objective['params']['f']['task_type'])"
    ) in text


def test_star_star_through_a_local_variable_and_an_extra_keyword() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    anchor = objective["params"]["a"]\n'
        '    pool = ctx.episodes(**anchor, outcome="failure")\n'
        "    return ctx.result(items=pool)\n"
    )
    ((_, text),) = _fixes(source, {"a": {"task_type": "t", "outcome": "o"}})
    # the explicit outcome wins over the dict entry; the other key is read from the dict
    assert (
        "ctx.episodes(task_type=objective['params']['a']['task_type'], outcome='failure')" in text
    )


def test_star_star_corrects_a_path_that_misses_params() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(**objective["filters"])\n'
        "    return ctx.result(items=pool)\n"
    )
    ((_, text),) = _fixes(source, {"filters": {"robot_model": "r"}})
    assert "objective['params']['filters']['robot_model']" in text


def test_star_star_keys_that_are_no_argument_are_reported_not_passed() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(**objective["params"]["f"])\n'
        "    return ctx.result(items=pool)\n"
    )
    ((_, text),) = _fixes(source, {"f": {"task_type": "t", "surface_friction": 0.5}})
    assert "['f']['task_type']" in text and "['f']['surface_friction']" not in text
    assert "surface_friction" in text and "ctx.where" in text
    for valid in advisor().arguments["episodes"]:
        assert valid in text  # the valid arguments come from the registry


def test_star_star_without_the_request_data_is_generic_but_concrete() -> None:
    source = "def policy(ctx, objective):\n    return ctx.result(items=ctx.episodes(**cfg))\n"
    with_registry = _fixes(source)[0][1]
    first_two = advisor().arguments["episodes"][:2]
    assert f"ctx.episodes({first_two[0]}=<value>, {first_two[1]}=<value>)" in with_registry
    assert "objective has only the keys question, intent and params" in with_registry
    generic = _fixes(source, use_advisor=False)[0][1]
    assert "name=<value>" in generic and "`**` is not allowed" in generic


def test_a_binding_named_like_a_primitive_gets_a_free_name_and_every_line() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    eps = ctx.episodes()\n"
        '    twins = ctx.twins(eps, vary="surface_friction")\n'
        "    rows = [t for t in twins]\n"
        "    return ctx.result(items=rows)\n"
    )
    ((code, text),) = _fixes(source)
    assert code == "BadBinding" and text.startswith("line 3:")
    assert "`twins` is reserved" in text and "rename the variable to `pairs`" in text
    assert "lines 3, 4" in text
    assert '`pairs = ctx.twins(eps, vary="surface_friction")`' in text
    assert "still called as ctx.twins(...)" in text


def test_a_free_name_is_never_a_name_that_the_program_uses_or_reserves() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    pairs = []\n"
        '    twins = ctx.twins(ctx.episodes(), vary="surface_friction")\n'
        "    return ctx.result(items=pairs)\n"
    )
    ((_, text),) = _fixes(source)
    assert "rename the variable to `pairs`" not in text
    suggested = re.search(r"rename the variable to `(\w+)`", text)
    assert suggested is not None
    assert suggested.group(1) not in advisor().primitive_names | {"pairs", "ctx", "list"}


def test_a_builtin_name_is_renamed_too() -> None:
    source = "def policy(ctx, objective):\n    list = [1]\n    return ctx.result(items=list)\n"
    ((_, text),) = _fixes(source)
    assert "rename the variable to `items`" in text and "`list` is reserved" in text


def test_unknown_argument_with_an_in_operator_becomes_a_plain_list_keyword() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(task_type__in=["a", "b"], outcome="failure")\n'
        "    return ctx.result(items=pool)\n"
    )
    ((code, text),) = _fixes(source)
    assert code == "UnknownArgument" and "ctx.episodes has no argument `task_type__in`" in text
    assert "ctx.episodes(outcome='failure', task_type=['a', 'b'])" in text
    assert "Valid arguments of ctx.episodes: " + ", ".join(advisor().arguments["episodes"]) in text


def test_unknown_argument_on_another_field_moves_to_where() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    pool = ctx.episodes(surface_friction__gte=0.5, outcome='success')\n"
        "    return ctx.result(items=pool)\n"
    )
    ((_, text),) = _fixes(source)
    assert "ctx.where(ctx.episodes(outcome='success'), surface_friction__gte=0.5)" in text


def test_unknown_argument_alias_names_the_canonical_keyword() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(target_object="box")\n'
        "    return ctx.result(items=pool)\n"
    )
    ((_, text),) = _fixes(source)
    assert FIELD_ALIASES["target_object"] == "shape"
    assert "use the canonical name `shape`" in text


def test_unknown_argument_of_another_primitive_lists_its_arguments_and_the_closest() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    pool = ctx.episodes()\n"
        '    pairs = ctx.twins(pool, varry="surface_friction")\n'
        "    return ctx.result(items=pairs)\n"
    )
    ((_, text),) = _fixes(source)
    assert "Closest: `vary`" in text
    assert "Valid arguments of ctx.twins: " + ", ".join(advisor().arguments["twins"]) in text


def test_unknown_argument_of_a_positional_only_primitive_says_so() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    pool = ctx.episodes()\n"
        '    t = ctx.table(ctx.group_by(pool, keys=["robot_model"]), r=ctx.rate(field="x"))\n'
        "    return ctx.result(table=t)\n"
    )
    ((_, text),) = _fixes(source)
    assert "takes positional arguments only" in text


def test_a_generator_expression_becomes_a_list_comprehension() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    xs = [1, 2]\n"
        "    ok = all(x > 0 for x in xs)\n"
        "    return ctx.result(unresolved=[str(ok)])\n"
    )
    ((code, text),) = _fixes(source)
    assert code == "ForbiddenSyntax" and "`all([x > 0 for x in xs])`" in text


def test_a_field_called_as_a_primitive_is_read_as_an_attribute() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    pool = ctx.episodes()\n"
        "    t = ctx.table(pool, a=ctx.task_type())\n"
        "    return ctx.result(table=t)\n"
    )
    ((code, text),) = _fixes(source)
    assert code == "UnknownPrimitive"
    assert "`row.task_type` or `row['task_type']`" in text
    assert "The primitives are: " + ", ".join(advisor().available[:3]) in text


def test_a_bare_primitive_name_is_called_through_ctx() -> None:
    source = "def policy(ctx, objective):\n    return ctx.result(items=episodes())\n"
    ((_, text),) = _fixes(source)
    assert "call the primitive as ctx.episodes(...)" in text


def test_other_validator_codes_have_a_short_concrete_fix() -> None:
    cases = {
        "ForbiddenSyntax": _prog("while True:", "    pass"),
        "ForbiddenAttribute": _prog("return ctx.result(items=[1].sort())"),
        "ForbiddenOperator": _prog("x = 2 ** 3", "return ctx.result(unresolved=[str(x)])"),
        "ForbiddenFormat": _prog('return ctx.result(unresolved=[f"{1!r}"])'),
        "ComputedCallee": _prog("f = 3", "return ctx.result(unresolved=[str(f(1))])"),
        "StoreIntoHandle": _prog("d = {}", "d['a'] = 1", "return ctx.result(unresolved=['x'])"),
        "MissingEntry": "def other(ctx, objective):\n    return ctx.result(unresolved=['x'])\n",
        "ForbiddenName": _prog("_x = 1", "return ctx.result(unresolved=['x'])"),
    }
    for code, source in cases.items():
        fixes = _fixes(source)
        assert any(c == code and t for c, t in fixes), (code, fixes)
    for code, text in (item for src in cases.values() for item in _fixes(src)):
        assert text, code


def test_every_validator_code_has_a_non_empty_instruction_or_none_by_design() -> None:
    """The runtime and the extraction codes that have no instruction yield ``None``; every code of
    the validator that a generated program can hit has text (checked above); an unknown code is
    simply left out (``None``), never an exception."""
    errors = [
        ValidationErrorInfo(code=c, line=None, message="x 'y' z", hint=None)
        for c in (*VALIDATION_CODES, "PrimitiveError", "NoCodeBlock", "Whatever")
    ]
    out = fix_instructions(errors, source=None, advisor=None, objective=None)
    assert len(out) == len(errors)
    by_code = dict(zip((e.code for e in errors), out, strict=True))
    assert by_code["Whatever"] is None and by_code["PrimitiveError"] is None
    assert by_code["NoCodeBlock"]
    for code in ("SyntaxError", "ForbiddenSyntax", "BadBinding", "UnknownArgument", "MissingEntry"):
        assert by_code[code], code


def test_instructions_carry_no_host_path_secret_or_code_fence() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(task_type="/Users/someone/secret.txt", bogus_key=1)\n'
        "    return ctx.result(items=pool)\n"
    )
    for _, text in _fixes(source):
        assert "/Users/" not in text and "```" not in text and "sk-" not in text
    message = build_repair_message(
        error_class="ValidationError",
        errors=_errors_of(source),
        source=source,
        advisor=advisor(),
    )
    assert "/Users/" not in message and "```" not in message.split("Reply with exactly")[0]


# ===================================================================== the repair message
def test_the_repair_message_has_a_how_to_fix_block_between_errors_and_observation() -> None:
    source = (
        "def policy(ctx, objective):\n"
        '    twins = ctx.twins(ctx.episodes(), vary="surface_friction")\n'
        "    return ctx.result(items=twins)\n"
    )
    message = build_repair_message(
        error_class="ValidationError",
        errors=_errors_of(source),
        source=source,
        advisor=advisor(),
    )
    lines = message.splitlines()
    end_errors = lines.index("[END DATA]")
    fix_at = lines.index("How to fix (from the system, one line per error above):")
    assert end_errors < fix_at
    assert lines[fix_at + 1].startswith("1. line 2:")
    assert "Apply every fix, keep the rest of the program" in message
    # without a source or an advisor the message still works (no fix text for an unknown shape)
    plain = build_repair_message(error_class="RuntimeError", errors=[])
    assert "How to fix" not in plain


def test_the_loop_sends_the_fix_to_the_model_in_the_second_request() -> None:
    task = make_task(params={"flt": {"task_type": "stack"}})
    bad = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(**objective["params"]["flt"])\n'
        "    return ctx.result(items=pool)"
    )
    good = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(task_type="pick_and_place")\n'
        "    return ctx.result(items=pool)"
    )
    outcome, _, gen = run_task(
        task, [fenced(bad), fenced(good)], options=LoopOptions(advisor=advisor())
    )
    assert len(gen.requests) == 2
    repair = gen.requests[1].messages[-1].content
    assert "ctx.episodes(task_type=objective['params']['flt']['task_type'])" in repair
    assert outcome.attempts[0].error_codes == ("ForbiddenSyntax",)


# ===================================================================== replay of failing sources
# Inline forms of the refused programs of the two dev runs (no data/ needed).
_REPLAY_SOURCES: Final[tuple[str, ...]] = (
    _prog('pool = ctx.episodes(**objective["filters"])', "return ctx.result(items=pool)"),
    _prog('pool = ctx.episodes(task_type__in=["a", "b"])', "return ctx.result(items=pool)"),
    _prog(
        "eps = ctx.episodes(duration_sec__lte=6.0)",
        "t = ctx.table(eps, a=ctx.episode_id())",
        "return ctx.result(table=t)",
    ),
    _prog('pool = ctx.episodes(target_object="sphere")', "return ctx.result(items=pool)"),
    _prog(
        'twins = ctx.twins(ctx.episodes(), vary="surface_friction")',
        "return ctx.result(items=twins)",
    ),
    _prog("ok = all(e in [1] for e in [1])", "return ctx.result(unresolved=[str(ok)])"),
)


def _assert_has_fix_hint(source: str, params: Mapping[str, JsonValue] | None = None) -> None:
    errors = _errors_of(source)
    if not errors:
        return
    objective: dict[str, JsonValue] = {
        "question": "",
        "intent": "other",
        "params": dict(params or {}),
    }
    message = build_repair_message(
        error_class="ValidationError",
        errors=errors,
        source=source,
        advisor=advisor(),
        objective=objective,
    )
    assert message.strip()
    assert "How to fix" in message
    block = message.split("How to fix", 1)[1].split("[DATA observation]", 1)[0]
    numbered = [ln for ln in block.splitlines() if re.match(r"^\d+\. ", ln)]
    assert len(numbered) == min(len(errors), 8)
    for line in numbered:
        assert len(line) > 25  # not empty: a concrete instruction follows the number
        assert re.search(r"`[^`]+`", line) or "is not allowed" in line or "takes" in line, line


@pytest.mark.parametrize("source", _REPLAY_SOURCES)
def test_the_replayed_inline_failures_all_get_a_fix_hint(source: str) -> None:
    _assert_has_fix_hint(source)


def test_the_stored_cells_of_the_dev_runs_all_get_a_fix_hint() -> None:
    cells: list[Path] = []
    for run in RUN_DIRS:
        cells.extend(sorted((REPO / "data" / "runs" / run / "cells").glob("*.policy")))
    if not cells:
        pytest.skip("data/runs/casp-p8-x1-p0 and casp-p8-pb-a8 are not present on this machine")
    refused = 0
    for cell in cells:
        source = cell.read_text(encoding="utf-8")
        if _errors_of(source):
            refused += 1
            _assert_has_fix_hint(source)
    assert refused > 0


# ===================================================================== prompt pins
def test_the_v1_prompt_files_are_untouched() -> None:
    assert _sha(CONFIG_DIR / "prompt_casp_gen_v1.md") == V1_PROMPT_SHA256
    assert _sha(CONFIG_DIR / "b4" / "prompt_casp_b4_v1.md") == B4_V1_PROMPT_SHA256


def _without_block(text: str, heading: str, next_heading: str) -> str:
    start = text.index(heading)
    end = text.index(next_heading)
    return text[:start] + text[end:]


def test_v2_is_v1_plus_the_rule_block_and_nothing_else() -> None:
    p_v1 = (CONFIG_DIR / "prompt_casp_gen_v1.md").read_text(encoding="utf-8")
    p_v2 = (CONFIG_DIR / "prompt_casp_gen_v2.md").read_text(encoding="utf-8")
    assert _without_block(p_v2, "## What the validator refuses", "## Rules of use") == p_v1
    b_v1 = (CONFIG_DIR / "b4" / "prompt_casp_b4_v1.md").read_text(encoding="utf-8")
    b_v2 = (CONFIG_DIR / "b4" / "prompt_casp_b4_v2.md").read_text(encoding="utf-8")
    assert _without_block(b_v2, "## What the system rejects", "## Rules of use") == b_v1


def test_v2_is_pinned_and_loadable() -> None:
    # iteration 2 moved generator.yaml to casp-gen-v3 (test_repair_runtime.py pins it); the v2
    # file stays on disk byte for byte and still renders through the same loader
    assert _sha(CONFIG_DIR / "prompt_casp_gen_v2.md") == V2_PROMPT_SHA256
    v2_text = (CONFIG_DIR / "prompt_casp_gen_v2.md").read_text(encoding="utf-8")
    assert "What the validator refuses" in v2_text
    rendered = load_prompt(CONFIG_DIR)
    assert rendered.prompt_version == "casp-gen-v3"
    assert rendered.prompt_sha256 != V1_PROMPT_SHA256
    assert "What the validator refuses" in rendered.text
    b4 = load_b4_prompt(CONFIG_DIR, registry(), index_name=INDEX)
    assert b4.prompt_version == B4_PROMPT_VERSION == "casp-b4-v3"  # the v2 file is pinned below
    assert "What the system rejects" in b4.text
    assert b4.prompt_sha256 == hashlib.sha256(b4.text.encode("utf-8")).hexdigest()


def test_the_rule_sentences_state_registry_facts() -> None:
    """The names the rule sentences use are the names of the registry, not invented ones."""
    reg = registry()
    episodes = next(e for e in reg.entries if e.name == "episodes")
    keywords = {p.name for p in episodes.signature}
    for text in (
        (CONFIG_DIR / "prompt_casp_gen_v2.md").read_text(encoding="utf-8"),
        (CONFIG_DIR / "b4" / "prompt_casp_b4_v2.md").read_text(encoding="utf-8"),
    ):
        for alias, canonical in FIELD_ALIASES.items():
            assert alias in text and canonical in text
            assert canonical in keywords and alias not in keywords
        for operator in ("__in", "__ne", "__gte", "__gt", "__lte", "__lt"):
            assert operator in text


def test_the_v2_prompts_hold_no_task_text_task_id_or_v1_task_data() -> None:
    for path in (
        CONFIG_DIR / "prompt_casp_gen_v2.md",
        CONFIG_DIR / "b4" / "prompt_casp_b4_v2.md",
    ):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"casp-(dev|v1)-\d", text)
        assert "casp-v1" not in text and "casp-dev" not in text


# ===================================================================== the new partition
def test_the_repair_text_is_part_of_the_generation_options() -> None:
    request = PrepareRequest(
        system="P",
        tasks=(),
        config_dir=CONFIG_DIR,
        generator=generator_config(),
        mock=True,
        policy_generator=MockPolicyGenerator({}),
    )
    pins = prepare_p(request)
    assert pins.options["repair_text"] == REPAIR_TEXT_VERSION == "casp-repair-v3"
    assert pins.prompt_version == "casp-gen-v3"
    older = {**pins.options, "repair_text": "casp-repair-v2"}
    wiring: dict[str, object] = {"index_name": INDEX}
    assert options_digest({"generator": dict(pins.options), "wiring": wiring}) != options_digest(
        {"generator": older, "wiring": wiring}
    )
    # a changed generator.yaml (here: the prompt version) changes the wiring hash as well
    other = {**wiring, "generator_config_sha256": "0" * 64}
    assert options_digest({"generator": dict(pins.options), "wiring": wiring}) != options_digest(
        {"generator": dict(pins.options), "wiring": other}
    )


def test_the_stored_objective_keys_are_the_only_request_data_in_a_fix() -> None:
    """Only key names of ``objective["params"]`` reach a fix text; values stay in the program."""
    source = (
        "def policy(ctx, objective):\n"
        '    pool = ctx.episodes(**objective["params"]["f"])\n'
        "    return ctx.result(items=pool)\n"
    )
    ((_, text),) = _fixes(source, {"f": {"task_type": "SECRET-VALUE-123", "robot_model": "r2"}})
    assert "SECRET-VALUE-123" not in text and "r2" not in text
    assert json.dumps(text)  # plain text
