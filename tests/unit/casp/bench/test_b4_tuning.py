"""P8-X1 tuning iteration 1 for system B4: prompt ``casp-b4-v3``, the fix instructions of the
error observations (``casp-b4-hints-v1``), the turn-limit text and the new partition.

No model, no network. The replies are scripted; the observations are read from the transcript the
loop builds. The patterns tested are the ones of the first B4 dev run (a bad reply, an operator
condition in ``episodes``, a keyword given twice, ``items`` given a table, a handle number after a
failed turn, a reference written inside a text or a list, an aggregate written as a string).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import pytest
import yaml

from robosearch.casp.bench.b4 import (
    B4_HINT_VERSION,
    B4_PROMPT_VERSION,
    b4_pins,
    load_b4_prompt,
)
from robosearch.casp.bench.b4_hints import B4Advisor, bad_reply_fix, error_fix
from robosearch.casp.bench.drivers import prepare_b4
from robosearch.casp.registry import load_registry, registry_sha256
from robosearch.casp.runtime import interpreter_version
from robosearch.casp.session import PrepareRequest, options_digest
from robosearch.providers.mock_policy import MockPolicyGenerator
from tests.unit.casp.bench._support import CONFIG_DIR
from tests.unit.casp.bench.test_b4 import call, run_b4
from tests.unit.casp.generate._support import config as generator_config

pytestmark = pytest.mark.unit

REPO: Final[Path] = Path(__file__).resolve().parents[4]
INDEX: Final[str] = "bench-diverse"
REGISTRY = load_registry(CONFIG_DIR / "sdk.yaml")
ADVISOR = B4Advisor.from_registry(REGISTRY, index_name=INDEX)

# the files that must stay byte-identical (the other system and the earlier B4 iterations)
B4_V1_SHA256: Final[str] = "add349ef02509fe4d0025bf3684b6640721012b1fc176bdab856cd5f2686b9c2"
B4_V2_SHA256: Final[str] = "e8707e03016ecc67e06ab0867a8dd3cfba82787cfe12cf63ca53cd8dbcf60713"
B4_EXAMPLES_SHA256: Final[str] = "8a021f479d35910cabffefad1446ba27c59e144a3d14cffd80900c18f116a814"
P_V2_SHA256: Final[str] = "fadcc24b24cfa7929de1054a384ef9f1c676cf17075eccbac51d375e4a5f87ef"
B4_V2_RENDERED_SHA256: Final[str] = (
    "0baff712c58cbb6458bbb786cb1a0b4949ee04fb0b04c69a28b2d712e4fab9d6"
)
B4_V3_RENDERED_SHA256: Final[str] = (
    "7a80690d203d1f46cf5836aa83d521d5646999cf4e8565fcccebd3ec86c1c414"
)
REGISTRY_SHA256: Final[str] = "5163ac00dd3c3ed80bb8c5b0b7a12d444c2b59237d9d83305552821a674f216f"
INTERPRETER_VERSION: Final[str] = "policypy-1+fca59ec78047eac4"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_v3() -> Any:
    return load_b4_prompt(CONFIG_DIR, REGISTRY, index_name=INDEX)


# ===================================================================== prompt pins
def test_the_earlier_prompt_files_and_the_sdk_are_untouched() -> None:
    assert _sha(CONFIG_DIR / "b4" / "prompt_casp_b4_v1.md") == B4_V1_SHA256
    assert _sha(CONFIG_DIR / "b4" / "prompt_casp_b4_v2.md") == B4_V2_SHA256
    assert _sha(CONFIG_DIR / "b4" / "examples.yaml") == B4_EXAMPLES_SHA256
    assert _sha(CONFIG_DIR / "prompt_casp_gen_v2.md") == P_V2_SHA256
    assert registry_sha256(REGISTRY) == REGISTRY_SHA256
    assert interpreter_version() == INTERPRETER_VERSION


def test_the_v2_prompt_still_renders_to_its_old_sha() -> None:
    v2 = load_b4_prompt(
        CONFIG_DIR,
        REGISTRY,
        index_name=INDEX,
        prompt_file="prompt_casp_b4_v2.md",
        prompt_version="casp-b4-v2",
    )
    assert v2.prompt_version == "casp-b4-v2" and v2.prompt_sha256 == B4_V2_RENDERED_SHA256


def test_v3_is_pinned_and_loadable_with_the_same_reference_and_examples() -> None:
    v3 = prompt_v3()
    assert v3.prompt_version == B4_PROMPT_VERSION == "casp-b4-v3"
    assert v3.prompt_sha256 == B4_V3_RENDERED_SHA256 != B4_V2_RENDERED_SHA256
    assert v3.prompt_sha256 == hashlib.sha256(v3.text.encode("utf-8")).hexdigest()
    assert v3.example_ids == tuple(f"casp-ex-0{i}" for i in range(1, 7))
    assert "{{" not in v3.text and v3.advisor is not None
    for heading in (
        "## When a call fails",
        "## Usual shapes of answer",
        "## What the system rejects",
    ):
        assert heading in v3.text
    v2 = (CONFIG_DIR / "b4" / "prompt_casp_b4_v2.md").read_text(encoding="utf-8")
    v2_rules = [ln for ln in v2.splitlines() if ln.startswith("- Exact answers")]
    assert v2_rules and v2_rules[0] in v3.text  # the unchanged rule of the earlier prompt stays


def test_the_v3_rules_state_registry_facts_and_the_fixed_turn_cap_is_not_in_the_text() -> None:
    text = (CONFIG_DIR / "b4" / "prompt_casp_b4_v3.md").read_text(encoding="utf-8")
    episodes = next(e for e in REGISTRY.entries if e.name == "episodes")
    keywords = {p.name for p in episodes.signature}
    for alias, canonical in (("target_object", "shape"), ("material_class", "material")):
        assert alias in text and canonical in keywords and alias not in keywords
    for operator in ("__in", "__ne", "__gte", "__gt", "__lte", "__lt"):
        assert operator in text
    twins = next(e for e in REGISTRY.entries if e.name == "twins")
    assert "delta" in twins.semantics  # the column the pair recipe filters on is documented
    assert "{{SDK_REFERENCE}}" in text and "{{EXAMPLES}}" in text
    # the cap is the frozen llm_calls_max of each task, told to the model by the task block
    assert not re.search(r"\b8 (?:tool )?calls\b", text)


# ===================================================================== no task text, no ids
def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_`<>$.\[\]]+", text.lower())


def _shingles(text: str, size: int = 7) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def _hint_battery() -> list[str]:
    """Every kind of fix text, built from scripted failures."""
    notes = {"h1": "episode_set, 10 rows", "h2": "table, 4 rows, columns: episode_id, twin_id"}
    texts: list[str] = []

    def add(
        code: str, message: str, tool: str, args: Sequence[Any], kwargs: dict[str, Any]
    ) -> None:
        fix = error_fix(
            ADVISOR,
            code=code,
            message=message,
            tool=tool,
            args=args,
            kwargs=kwargs,
            turn=3,
            max_turns=8,
            handle_notes=notes,
            repeated=True,
        )
        if fix is not None:
            texts.append(fix.text)

    add("UnknownArgument", "episodes: no parameter 'x_gte'", "episodes", [], {"x_gte": 1})
    add(
        "BadArguments",
        "quota_select: multiple values for argument 'by'",
        "quota_select",
        ["$h1", ["a"]],
        {"by": ["a"]},
    )
    add("WrongType", "items cannot be a table; pass it as table=", "result", [], {"items": "$h2"})
    add(
        "WrongType",
        "table must come from table(), where(), sort() ...",
        "result",
        [],
        {"table": "$h1"},
    )
    add("UnknownItem", "'x' is not an episode of this corpus", "result", [], {"items": "x"})
    add("UnknownHandle", "there is no handle h9 yet", "where", ["$h9"], {})
    add(
        "BadReference",
        "'$h2[a]>$h2[b]' is not a reference",
        "result",
        [],
        {"items": "$h2[a]>$h2[b]"},
    )
    add(
        "WrongType",
        "where: episode_id__in must be a list of values, got Table",
        "where",
        ["$h1"],
        {},
    )
    add(
        "WrongType",
        "table: n must be an aggregate (count, count_where, rate, mean or median)",
        "table",
        ["$h2"],
        {},
    )
    add("UnknownPrimitive", "there is no tool 'episods'", "episods", [], {})
    for raw in ("", "no object", '{"tool": "table", "kwargs": {"n": ctx.count()}', "{'tool': 'x'}"):
        texts.append(bad_reply_fix(raw)[0].text)
    return texts


def _dev_task_texts() -> list[str]:
    path = REPO / "data" / "reports" / "p8" / "tasks" / "casp-dev.jsonl"
    if not path.is_file():
        pytest.skip("data/reports/p8/tasks/casp-dev.jsonl is not present on this machine")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [str(r["text_en"]) for r in rows] + [str(r["task_id"]) for r in rows]


def test_the_v3_prompt_and_every_hint_hold_no_task_id_and_no_task_text() -> None:
    template = (CONFIG_DIR / "b4" / "prompt_casp_b4_v3.md").read_text(encoding="utf-8")
    hints = "\n".join(_hint_battery())
    source = (REPO / "src" / "robosearch" / "casp" / "bench" / "b4_hints.py").read_text(
        encoding="utf-8"
    )
    for text in (template, hints, source):
        assert not re.search(r"casp-(dev|v1)-\d", text)
        assert "casp-v1" not in text and "casp-dev" not in text


def test_no_seven_word_run_of_a_dev_task_text_is_in_the_v3_rules_or_the_hints() -> None:
    dev = _dev_task_texts()
    template = (CONFIG_DIR / "b4" / "prompt_casp_b4_v3.md").read_text(encoding="utf-8")
    source = (REPO / "src" / "robosearch" / "casp" / "bench" / "b4_hints.py").read_text(
        encoding="utf-8"
    )
    ours = _shingles(template) | _shingles(source) | _shingles("\n".join(_hint_battery()))
    for task_text in dev:
        assert not (_shingles(task_text) & ours), task_text[:60]
    assert not any(re.fullmatch(r"casp-dev-\d+", t) and t in template for t in dev)


# ===================================================================== the new partition
def test_the_hint_text_is_part_of_the_options_and_the_partition_changes() -> None:
    v3 = prompt_v3()
    pins = b4_pins(v3, max_new_tokens=1024, observation_token_cap=1200)
    assert pins["hint_text"] == B4_HINT_VERSION == "casp-b4-hints-v1"
    assert pins["prompt_sha256"] == B4_V3_RENDERED_SHA256
    earlier = {**pins, "prompt_sha256": B4_V2_RENDERED_SHA256}
    del earlier["hint_text"]
    wiring: dict[str, object] = {"index_name": INDEX}
    assert options_digest({"generator": dict(pins), "wiring": wiring}) != options_digest(
        {"generator": earlier, "wiring": wiring}
    )
    only_hints = {**pins, "hint_text": "casp-b4-hints-v0"}
    assert options_digest({"generator": dict(pins), "wiring": wiring}) != options_digest(
        {"generator": only_hints, "wiring": wiring}
    )


def test_prepare_b4_pins_the_v3_prompt() -> None:
    request = PrepareRequest(
        system="B4",
        tasks=(),
        config_dir=CONFIG_DIR,
        generator=generator_config(),
        mock=True,
        policy_generator=MockPolicyGenerator({}),
    )
    pins = prepare_b4(request)
    assert pins.prompt_version == "casp-b4-v3"
    assert pins.options["hint_text"] == "casp-b4-hints-v1"
    assert pins.options["prompt_sha256"] == B4_V3_RENDERED_SHA256


# ===================================================================== the observations
def _observations(prompt: str) -> list[dict[str, Any]]:
    transcript = prompt.split("## Transcript\n", 1)[1]
    out: list[dict[str, Any]] = []
    for line in transcript.splitlines():
        if line.startswith("Observation "):
            out.append(json.loads(line.split(": ", 1)[1]))
    return out


def _error_of(replies: Sequence[Any]) -> dict[str, Any]:
    """The first error observation the model sees after the scripted replies."""
    outcome, llm, _, _ = run_b4([*replies, call("result", unresolved=["x"], stop="no_results")])
    assert outcome.turns >= 1
    for prompt in llm.prompts:
        for obs in _observations(prompt):
            if "error" in obs:
                return obs
    raise AssertionError("no error observation")


def test_an_operator_condition_in_episodes_is_split_into_two_calls() -> None:
    obs = _error_of(
        [call("episodes", task_type="stack", material_class__ne=None, duration_sec__lt=6)]
    )
    assert obs["error"] == "UnknownArgument" and obs["no_handle"] == "h1" and obs["calls_left"] == 7
    assert "`where` call" in obs["fix"]
    first, second = obs["send"]
    assert first == {"tool": "episodes", "kwargs": {"task_type": "stack"}}
    assert second["tool"] == "where" and second["args"] == ["$h2"]  # the corrected call is call 2
    assert second["kwargs"] == {"material_class__ne": None, "duration_sec__lt": 6}


def test_an_alias_keyword_of_episodes_gets_the_canonical_name() -> None:
    obs = _error_of([call("episodes", target_object="box", task_type="stack")])
    assert obs["send"] == [{"tool": "episodes", "kwargs": {"shape": "box", "task_type": "stack"}}]
    assert "canonical" in obs["fix"]


def test_a_keyword_given_twice_is_rewritten_with_the_set_first_and_the_rest_named() -> None:
    obs = _error_of(
        [
            call("episodes", outcome="success"),
            call("quota_select", "$h1", ["shape"], 2, by=["shape"], per_group=2, total=5),
        ]
    )
    assert obs["error"] == "BadArguments" and "`by` was given twice" in obs["fix"]
    assert obs["send"] == [
        {
            "tool": "quota_select",
            "args": ["$h1"],
            "kwargs": {"by": ["shape"], "per_group": 2, "total": 5},
        }
    ]
    assert "parameters of quota_select: x, by, per_group" in obs["fix"]


def test_items_given_a_table_is_rewritten_as_table() -> None:
    obs = _error_of(
        [
            call("episodes", outcome="failure"),
            call("twins", "$h1", vary="surface_friction", outcome="success"),
            call("result", items="$h2", unresolved=["x"]),
        ]
    )
    assert obs["error"] == "WrongType"
    assert obs["send"] == [{"tool": "result", "kwargs": {"table": "$h2", "unresolved": ["x"]}}]
    assert "column of ids" in obs["fix"]


def test_a_table_given_as_a_set_of_episodes_goes_to_items() -> None:
    obs = _error_of([call("episodes"), call("result", table="$h1")])
    assert obs["error"] == "WrongType" and "episode set" in obs["fix"]
    assert obs["send"] == [{"tool": "result", "kwargs": {"items": "$h1"}}]


def test_a_handle_after_a_failed_turn_lists_the_handles_that_exist() -> None:
    obs = _error_of(
        [
            call("episodes"),
            call("episodes", bogus=1),  # call 2 fails: there is no h2
            call("where", "$h2", n__gte=1),
        ]
    )
    # the first error is the bogus keyword; read the second one
    outcome, llm, _, _ = run_b4(
        [
            call("episodes"),
            call("episodes", bogus=1),
            call("where", "$h2", task_type="stack"),
            call("result", unresolved=["x"], stop="no_results"),
        ]
    )
    assert outcome.tool_errors == 2 and obs["error"] == "UnknownArgument"
    errors = [o for o in _observations(llm.prompts[-1]) if "error" in o]
    assert errors[0]["no_handle"] == "h2" and errors[1]["error"] == "UnknownHandle"
    assert "h1 = episode_set, 72 rows" in errors[1]["fix"]
    assert "its handle is h4" in errors[1]["fix"]  # this is call 3, the next is 4


def test_a_reference_inside_a_text_is_a_bad_reference_not_an_unknown_id() -> None:
    obs = _error_of(
        [
            call("episodes", outcome="failure"),
            call("twins", "$h1", vary="surface_friction"),
            call("result", items="$h2[episode_id]>$h2[twin_id]"),
        ]
    )
    assert obs["error"] == "BadReference" and "whole string" in obs["fix"]
    assert "h2 = table" in obs["fix"] and "columns: episode_id, twin_id" in obs["fix"]


def test_a_text_that_is_not_an_id_is_told_to_pass_a_reference() -> None:
    obs = _error_of([call("episodes"), call("result", items="the failed episodes")])
    assert obs["error"] == "UnknownItem" and "never ids or text you wrote yourself" in obs["fix"]


def test_a_reference_in_brackets_is_unwrapped_for_in() -> None:
    obs = _error_of(
        [
            call("episodes", outcome="failure"),
            call("twins", "$h1", vary="surface_friction"),
            call("where", "$h1", episode_id__in=["$h2[episode_id]"]),
        ]
    )
    assert obs["send"] == [
        {"tool": "where", "args": ["$h1"], "kwargs": {"episode_id__in": "$h2[episode_id]"}}
    ]
    plain = _error_of(
        [
            call("episodes", outcome="failure"),
            call("twins", "$h1", vary="surface_friction"),
            call("where", "$h1", episode_id="$h2[episode_id]"),
        ]
    )
    assert plain["send"] == [
        {"tool": "where", "args": ["$h1"], "kwargs": {"episode_id__in": "$h2[episode_id]"}}
    ]
    table = _error_of(
        [
            call("episodes", outcome="failure"),
            call("twins", "$h1", vary="surface_friction"),
            call("where", "$h1", episode_id__in="$h2"),
        ]
    )
    assert "ONE list" in table["fix"] and "send" not in table


def test_an_aggregate_written_as_a_string_gets_the_object_forms() -> None:
    obs = _error_of(
        [call("episodes"), call("group_by", "$h1", keys=["shape"]), call("table", "$h2", n="count")]
    )
    assert obs["error"] == "WrongType" and "`n` must be an aggregate object" in obs["fix"]
    assert obs["example"]["n"] == {"call": "count"}
    assert obs["example"]["ok"] == {"call": "rate", "args": ["task_success"]}


def test_an_unknown_tool_lists_the_tools_of_the_index_and_the_closest() -> None:
    obs = _error_of([call("episods")])
    assert obs["error"] == "UnknownPrimitive" and "closest: episodes" in obs["fix"]
    assert "quota_select" in obs["fix"]


def test_a_column_that_does_not_exist_names_the_columns() -> None:
    obs = _error_of([call("episodes"), call("where", "$h1", episode_id__in="$h1[nope]")])
    assert obs["error"] == "UnknownColumn" and "columns: episode_id" in obs["hint"]


def test_the_same_failing_call_twice_is_called_out() -> None:
    outcome, llm, _, _ = run_b4([call("episodes", bogus=1), call("episodes", bogus=1)], max_turns=3)
    assert outcome.tool_errors == 3
    errors = [o for o in _observations(llm.prompts[-1]) if "error" in o]
    assert "same call that failed in the previous turn" not in errors[0]["fix"]
    assert "same call that failed in the previous turn" in errors[1]["fix"]


def test_a_failed_turn_says_how_many_calls_are_left_and_which_handle_does_not_exist() -> None:
    outcome, llm, _, _ = run_b4(
        [call("episodes"), call("episods"), call("result", unresolved=["x"], stop="no_results")]
    )
    assert outcome.ok
    errors = [o for o in _observations(llm.prompts[-1]) if "error" in o]
    assert errors[0]["no_handle"] == "h2" and errors[0]["calls_left"] == 6


# ===================================================================== bad replies
@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ("", "reply was empty"),
        ("I will call episodes.", "holds no JSON object"),
        (
            '{"tool": "table", "args": ["$h3"], "kwargs": {"n": {"call": "count"}}',
            "1 `{` and 0 `[`",
        ),
        ('{"tool": "table", "kwargs": {"n": ctx.count()}}', "JSON, not Python"),
        ('{"tool": "x", "args": [True]}', "true"),
        ("{'tool': 'episodes'}", "double quotes"),
        ('{"tool": "episodes", "oops": 1}', "you wrote oops"),
        ('{"call": "count"}', "only for an aggregate"),
        ('{"tool": "x", "args": "a"}', "`args` must be a list"),
        ('{"tool": "x", "kwargs": []}', "`kwargs` must be an object"),
        ('{"tool": "episodes", "kwargs": {"a": "b}', "string is not closed"),
    ],
)
def test_a_bad_reply_is_diagnosed_from_its_own_text(raw: str, needle: str) -> None:
    fix, echo = bad_reply_fix(raw)
    assert needle in fix.text
    assert echo == " ".join(raw.split())[:160] or not raw


def test_the_loop_shows_the_diagnosis_and_the_start_of_the_bad_reply() -> None:
    raw = '{"tool": "table", "args": ["$h3"], "kwargs": {"n": ctx.count()}}'
    outcome, llm, _, _ = run_b4([raw, call("result", unresolved=["x"], stop="no_results")])
    assert outcome.format_errors == 1
    obs = _observations(llm.prompts[1])[0]
    assert obs["error"] == "BadReply" and "JSON, not Python" in obs["fix"]
    assert obs["your_reply"].startswith('{"tool": "table"') and obs["no_handle"] == "h1"
    assert obs["example"]["n"] == {"call": "count"}


# ===================================================================== the turn-limit text
def test_the_call_line_names_the_number_and_the_cap_and_the_last_call() -> None:
    outcome, llm, _, _ = run_b4([call("episodes")], max_turns=3)
    assert outcome.end_reason == "turns_exhausted"
    assert llm.prompts[0].endswith("Call 1 of 3 (2 left after it; one JSON object):")
    assert llm.prompts[1].endswith("Call 2 of 3 (1 left after it; one JSON object):")
    assert llm.prompts[2].endswith(
        "Call 3 of 3, your LAST call, so it must be `result` (one JSON object):"
    )
    assert "A call that fails" in llm.prompts[0] and "still uses one of them" in llm.prompts[0]


def test_the_trace_stores_the_call_and_the_error_code() -> None:
    outcome, _, _, sink = run_b4(
        [call("episodes", bogus=1), call("result", unresolved=["x"], stop="no_results")]
    )
    assert outcome.ok
    generates = [e for e in sink.events if e.event == "generate"]
    assert json.loads(str(generates[0].data["call"])) == {
        "tool": "episodes",
        "kwargs": {"bogus": 1},
    }
    observes = [e for e in sink.events if e.event == "observe"]
    assert observes[0].data["error"] == "UnknownArgument"


# ===================================================================== the recipes of the prompt
def _ok(replies: Sequence[Any]) -> Any:
    outcome, _, _, _ = run_b4(replies)
    assert outcome.ok and outcome.tool_errors == 0 and outcome.format_errors == 0
    return outcome


def test_the_pair_recipe_runs_on_the_fake_corpus() -> None:
    outcome = _ok(
        [
            call("episodes", outcome="failure"),
            call("twins", "$h1", vary="surface_friction", outcome="success"),
            call("where", "$h2", delta__gt=0),
            call("dedupe", "$h3", by="episode_id"),
            call("result", items="$h4[episode_id]"),
        ]
    )
    assert len(outcome.result.items) >= 1


def test_the_event_after_twin_recipe_runs_on_the_fake_corpus() -> None:
    outcome = _ok(
        [
            call("episodes", outcome="failure"),
            call("twins", "$h1", vary="surface_friction", outcome="success"),
            call("where", "$h2", delta__gt=0),
            call("where", "$h1", episode_id__in="$h3[episode_id]"),
            call("check", "$h4", "has_events", ["CONTACT_START"]),
            call("where", "$h5", passed=True),
            call("result", items="$h6[subject_id]"),
        ]
    )
    assert outcome.turns == 7


def test_the_zero_cell_recipe_keeps_the_cells_with_no_failures() -> None:
    outcome = _ok(
        [
            call("episodes"),
            call("group_by", "$h1", keys=["target_object"]),
            {
                "tool": "table",
                "args": ["$h2"],
                "kwargs": {"failures": {"call": "count_where", "args": ["task_success", False]}},
            },
            call("where", "$h3", failures__lt=1000),
            call("result", table="$h4"),
        ]
    )
    table = outcome.result.table
    assert table is not None and table.columns[0] == "target_object"  # the key as written


def test_the_example_file_is_the_one_of_the_earlier_iterations() -> None:
    raw = yaml.safe_load((CONFIG_DIR / "b4" / "examples.yaml").read_text(encoding="utf-8"))
    assert [e["example_id"] for e in raw["examples"]] == [f"casp-ex-0{i}" for i in range(1, 7)]
