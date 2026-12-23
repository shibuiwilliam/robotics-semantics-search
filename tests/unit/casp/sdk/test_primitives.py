"""``build_primitives``: the callables, argument validation, charging, scrubbed errors, layering."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

import robosearch.casp.sdk as sdk
from robosearch.casp.sdk import (
    PRIMITIVE_COST_CLASS,
    S1_PRIMITIVES,
    SdkError,
)
from robosearch.schemas import COST_CLASSES, PRIMITIVE_NAMES, ValidationErrorInfo

from ._fakes import World, build_ctx, eid, make_world

pytestmark = pytest.mark.unit

SDK_ROOT = Path(sdk.__file__).resolve().parent
S2_NAMES = {"search", "similar"}
RUNTIME_NAMES = {"result"}


@pytest.fixture
def world() -> World:
    return make_world()


def test_the_primitives_are_the_lite_sdk_minus_search_and_result(world: World) -> None:
    ctx = build_ctx(world.env)
    assert set(ctx) == set(S1_PRIMITIVES) | S2_NAMES
    assert set(S1_PRIMITIVES) | S2_NAMES | RUNTIME_NAMES == set(PRIMITIVE_NAMES)
    assert set(PRIMITIVE_COST_CLASS) == set(S1_PRIMITIVES)
    assert set(PRIMITIVE_COST_CLASS.values()) <= set(COST_CLASSES)
    assert all(callable(f) for f in ctx.values())


def test_every_call_is_charged_with_the_declared_cost_class(world: World) -> None:
    ctx = build_ctx(world.env)
    eps = ctx["episodes"]()
    grouped = ctx["group_by"](eps, ["task_type"])
    calls: dict[str, Any] = {
        "episodes": lambda: ctx["episodes"](),
        "twins": lambda: ctx["twins"](eid(0), "surface_friction"),
        "facts": lambda: ctx["facts"](eid(20), events=False),
        "episode_of": lambda: ctx["episode_of"](eid(0)),
        "group_by": lambda: ctx["group_by"](eps, ["task_type"]),
        "table": lambda: ctx["table"](grouped, n=ctx["count"]()),
        "count": lambda: ctx["count"](),
        "count_where": lambda: ctx["count_where"]("task_success", True),
        "rate": lambda: ctx["rate"]("task_success"),
        "mean": lambda: ctx["mean"]("duration_sec"),
        "median": lambda: ctx["median"]("duration_sec"),
        "where": lambda: ctx["where"](eps, task_success=True),
        "sort": lambda: ctx["sort"](eps, "duration_sec"),
        "take": lambda: ctx["take"](eps, 3),
        "dedupe": lambda: ctx["dedupe"](eps, "shape"),
        "union": lambda: ctx["union"](eps, eps),
        "quota_select": lambda: ctx["quota_select"](eps, by="shape", per_group=1),
        "coverage": lambda: ctx["coverage"](eps, by="shape", targets=1),
        "check": lambda: ctx["check"](eid(0), "outcome_is", "failure"),
        "evidence": lambda: ctx["evidence"](eid(0), "claim"),
        "show": lambda: ctx["show"](eps, 1),
        "summary": lambda: ctx["summary"](eps),
    }
    for name, call in calls.items():
        before, checks_before = len(world.meter.calls), world.meter.deadline_checks
        call()
        assert world.meter.calls[before] == PRIMITIVE_COST_CLASS[name], name
        assert world.meter.deadline_checks > checks_before, name
    ctx["segments_of"](eid(2))
    assert PRIMITIVE_COST_CLASS["segments_of"] == "moderate"


def test_a_wrong_argument_list_is_a_structured_error_with_hints(world: World) -> None:
    ctx = build_ctx(world.env)
    cases = [
        (lambda: ctx["episodes"](robot="x"), "UnknownArgument", "robot_model"),
        (lambda: ctx["take"](ctx["episodes"]()), "BadArguments", None),
        (lambda: ctx["take"](ctx["episodes"](), 1, 2), "BadArguments", None),
        (
            lambda: ctx["quota_select"](ctx["episodes"](), by=["shape"], per_groups=2),
            "UnknownArgument",
            "per_group",
        ),
        (
            lambda: ctx["coverage"](ctx["episodes"](), by="shape", target=1),
            "UnknownArgument",
            "targets",
        ),
        (
            lambda: ctx["show"](ctx["episodes"](), fieldz=["episode_id"]),
            "UnknownArgument",
            "fields",
        ),
    ]
    for call, code, hint in cases:
        with pytest.raises(SdkError) as info:
            call()
        assert info.value.code == code
        if hint:
            assert hint in (info.value.hint or "")
        assert isinstance(info.value.to_info(3), ValidationErrorInfo)
        assert info.value.error_class == "PrimitiveError"


def test_errors_never_carry_absolute_paths_even_when_the_input_is_a_path(world: World) -> None:
    ctx = build_ctx(world.env)
    hostile = "/Users/someone/secret/.env"
    attempts = [
        lambda: ctx["episodes"](failure_mode=hostile),
        lambda: ctx["episodes"](outcome=hostile),
        lambda: ctx["twins"](eid(0), hostile),
        lambda: ctx["where"](ctx["episodes"](), **{hostile: 1}),
        lambda: ctx["group_by"](ctx["episodes"](), [hostile]),
        lambda: ctx["check"](eid(0), hostile, "x"),
        lambda: ctx["check"](eid(0), "has_events", [hostile]),
        lambda: ctx["sort"](ctx["episodes"](), hostile),
        lambda: ctx["coverage"](ctx["episodes"](), by=["shape", "task_type"], targets={hostile: 1}),
        lambda: ctx["segments_of"](eid(0), types=hostile),
    ]
    path = re.compile(r"(?<![\w.])/[\w.\-]+/[\w.\-/]*")
    for call in attempts:
        with pytest.raises(SdkError) as info:
            call()
        text = f"{info.value.message} {info.value.hint or ''} {info.value}"
        assert "/Users" not in text and not path.search(text), text
    note = ctx["episodes"](task_type=hostile).provenance.notes
    assert note and not any("/Users" in n for n in note)
    label = ctx["coverage"](ctx["episodes"](), by="shape", targets={hostile: 1}).missing
    assert label and not any("/Users" in m for m in label)


def test_results_are_deterministic_across_independent_worlds() -> None:
    def battery(w: World) -> str:
        ctx = build_ctx(w.env)
        eps = ctx["episodes"]()
        out: list[Any] = [
            eps.ids,
            ctx["quota_select"](
                eps, by=["shape", "robot_model"], per_group=2, max_per_family=1, seed=9
            ).ids,
            [
                tuple(r.values)
                for r in ctx["table"](
                    ctx["group_by"](eps, ["material", "task_type"]),
                    n=ctx["count"](),
                    m=ctx["median"]("duration_sec"),
                )
            ],
            [
                tuple(r.values)
                for r in ctx["twins"](
                    ctx["episodes"](outcome="failure"), "surface_friction", "opposite"
                )
            ],
            ctx["show"](ctx["sort"](eps, "surface_friction"), 7),
            ctx["summary"](eps),
        ]
        return hashlib.sha256(json.dumps(out, default=str, sort_keys=True).encode()).hexdigest()

    assert battery(make_world()) == battery(make_world())


def test_the_retrieval_part_is_merged_through_an_explicit_import(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_builder(env: Any) -> dict[str, Any]:
        def search(**kw: Any) -> tuple[str, list[str]]:
            return ("searched", sorted(kw))

        return {"search": search}

    monkeypatch.setattr(sdk, "_retrieval_builder", fake_builder)
    ctx = build_ctx(world.env)
    assert set(ctx) == set(S1_PRIMITIVES) | {"search"}
    assert ctx["search"](text="x") == ("searched", ["text"])

    def clashing(env: Any) -> dict[str, Any]:
        return {"episodes": lambda: None}

    monkeypatch.setattr(sdk, "_retrieval_builder", clashing)
    with pytest.raises(SdkError) as info:
        build_ctx(world.env)
    assert info.value.code == "DuplicatePrimitive"


# ------------------------------------------------------------------------- source scans
ALLOWED_THIRD_PARTY = {"numpy", "pydantic"}
FORBIDDEN_PREFIXES = (
    "robosearch.ltr",
    "robosearch.pipeline",
    "robosearch.sim",
    "robosearch.api",
    "robosearch.agentic",
    "robosearch.providers",
    "robosearch.index",
    "robosearch.storage",
    "robosearch.search.orchestrator",  # S2 (retrieval.py) may import postprocess and usecases only
    "robosearch.search._orchestrator",
    "robosearch.cli",
    "robosearch.casp.lang",
    "robosearch.casp.runtime",
    "robosearch.casp.host",
)
WRITE_NAMES = {
    "append_episodes",
    "append_segments",
    "delete_episode",
    "feed",
    "delete",
    "recall",
    "upsert",
    "write_text",
    "write_bytes",
    "open",
}


def _sources() -> dict[Path, ast.Module]:
    paths = sorted(SDK_ROOT.glob("*.py"))
    assert len(paths) >= 8
    return {p: ast.parse(p.read_text(encoding="utf-8")) for p in paths}


def _imports(tree: ast.Module) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return names


def test_the_sdk_imports_nothing_it_may_not() -> None:
    for path, tree in _sources().items():
        for name in _imports(tree):
            assert not name.startswith(FORBIDDEN_PREFIXES), (path.name, name)
            top = name.split(".")[0]
            assert top != "robosearch" or name.startswith(
                (
                    "robosearch.schemas",
                    "robosearch.casp.base",
                    "robosearch.casp.sdk",
                    "robosearch.search.postprocess",
                    "robosearch.search.usecases",
                )
            ), (path.name, name)
            assert top in {"robosearch", *ALLOWED_THIRD_PARTY} or top in {
                "__future__",
                "bisect",
                "collections",
                "dataclasses",
                "difflib",
                "functools",
                "hashlib",
                "heapq",
                "inspect",
                "json",
                "math",
                "re",
                "typing",
            }, (path.name, name)


def test_the_sdk_has_no_write_or_file_access_and_no_dynamic_code() -> None:
    for path, tree in _sources().items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in WRITE_NAMES, (path.name, node.attr, node.lineno)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {
                    "exec",
                    "eval",
                    "compile",
                    "open",
                    "__import__",
                    "getattr",
                    "setattr",
                }, (path.name, node.func.id, node.lineno)
