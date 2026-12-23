"""The registry equals the SDK it describes (P8-E1): cost classes, caps, signatures, vocabularies,
the keyword families and the per-primitive example fragments, all against the LIVE code.

A registry that drifts from the primitives would give the model a wrong reference, the validator
a wrong keyword set and the budget manager a wrong cost class, so every statement of
``configs/casp/sdk.yaml`` that the code can check is checked here.
"""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest

from robosearch.casp.lang import ValidatorLimits, validate
from robosearch.casp.registry import (
    FIELD_ALIASES,
    OPEN_KEYWORD_PRIMITIVES,
    POSITIONAL_ONLY_PRIMITIVES,
    load_budgets,
    load_registry,
    primitive_params,
)
from robosearch.casp.runtime import execute_policy
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.runtime_result import SegmentLedger, make_result_primitive
from robosearch.casp.sdk import (
    MAX_ROWS,
    PRIMITIVE_COST_CLASS,
    SdkEnv,
    build_primitives,
)
from robosearch.casp.sdk import _common as sdk_common
from robosearch.casp.sdk import present as sdk_present
from robosearch.casp.sdk.retrieval import (
    RETRIEVAL_COST_CLASS,
    WITHIN_HARD_FILTER_MAX_IDS,
    make_nms_hook,
)
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import (
    AGGREGATE_NAMES,
    CASP_SEARCH_MAX_TOP_K,
    CHECK_PREDICATES,
    COST_CLASSES,
    EPISODE_FILTER_NAMES,
    EPISODE_OUTCOMES,
    NON_EXHAUSTIVE_PRIMITIVES,
    POLICY_DECLARED_TERMINATIONS,
    PRIMITIVE_NAMES,
    TWINS_AXIS_TASK_TYPES,
    TWINS_OUTCOMES,
    TWINS_VARY_AXES,
    WHERE_OPERATORS,
    CapabilityEntry,
    CapabilityRegistry,
    FailureMode,
    OutcomeRelation,
    RankingProfile,
    SearchObjective,
    SegmentType,
    VariationAxis,
)
from robosearch.search.usecases import default_usecases

from .sdk._fakes import RUN_ID, FakeBackend, FakeCatalog, build_family_corpus, build_structure
from .sdk.test_retrieval_fakes import FakeSearchHost, build_docs

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "casp"
TASKS = REPO / "data" / "reports" / "p8" / "tasks"


@pytest.fixture(scope="module")
def registry() -> CapabilityRegistry:
    return load_registry(CONFIG / "sdk.yaml")


def entries(registry: CapabilityRegistry) -> dict[str, CapabilityEntry]:
    return {e.name: e for e in registry.entries}


def make_env(meter: BudgetMeter | None = None, *, host: bool = True) -> SdkEnv:
    records = build_family_corpus()
    catalog = FakeCatalog(records)
    backend = FakeBackend(build_structure(records))
    return SdkEnv.open(
        catalog,
        IndexStructureReader(backend),
        run_id=RUN_ID,
        host=FakeSearchHost(build_docs()) if host else None,
        meter=meter,
        nms=make_nms_hook(),
    )


@pytest.fixture(scope="module")
def built() -> dict[str, Callable[..., object]]:
    """Every primitive of the lite SDK as the runtime builds it (``result`` included)."""
    budget = load_budgets(CONFIG / "budgets.yaml").default
    meter = BudgetMeter(budget)
    env = make_env(meter)
    primitives = dict(build_primitives(env))
    primitives["result"] = make_result_primitive(env, meter, SegmentLedger(), object())
    return primitives


# ============================================================================== names and classes
def test_the_registry_names_exactly_the_built_primitives(
    registry: CapabilityRegistry, built: dict[str, Callable[..., object]]
) -> None:
    assert set(built) == set(PRIMITIVE_NAMES) == {e.name for e in registry.entries}


def test_cost_classes_equal_the_live_tables(registry: CapabilityRegistry) -> None:
    live = {**RETRIEVAL_COST_CLASS, **PRIMITIVE_COST_CLASS, "result": "free"}
    assert set(live) == set(PRIMITIVE_NAMES)
    assert set(live.values()) <= set(COST_CLASSES)
    for name, e in entries(registry).items():
        assert e.cost_class == live[name], name


def test_caps_equal_the_live_constants(registry: CapabilityRegistry) -> None:
    by_name = entries(registry)
    for name in NON_EXHAUSTIVE_PRIMITIVES:
        assert by_name[name].caps.max_top_k == CASP_SEARCH_MAX_TOP_K == 200
        assert not by_name[name].exhaustive
    assert by_name["search"].caps.max_set_size == WITHIN_HARD_FILTER_MAX_IDS == 256
    assert by_name["similar"].caps.max_set_size is None
    for name, e in by_name.items():
        if name not in NON_EXHAUSTIVE_PRIMITIVES:
            assert e.exhaustive and e.caps.max_top_k is None, name
        if e.caps.max_rows is not None:
            assert e.caps.max_rows == MAX_ROWS == 20_000, name
    assert by_name["take"].signature[1].maximum == MAX_ROWS
    assert by_name["show"].signature[1].maximum == sdk_present.MAX_SHOW_ROWS
    assert by_name["show"].signature[1].default == sdk_present.DEFAULT_SHOW_ROWS
    for name in NON_EXHAUSTIVE_PRIMITIVES:
        top_k = next(p for p in by_name[name].signature if p.name == "top_k")
        assert top_k.maximum == CASP_SEARCH_MAX_TOP_K and top_k.minimum == 1


def test_exhaustive_primitives_stay_exhaustive_and_searches_do_not() -> None:
    ctx = cast("dict[str, Any]", build_primitives(make_env()))
    eps = ctx["episodes"](outcome="failure")
    assert eps.provenance.exhaustive
    assert ctx["where"](eps, robot_model="franka_panda").provenance.exhaustive
    hits = ctx["search"](text="stack", top_k=5)
    assert not hits.provenance.exhaustive and hits.provenance.capped_at == 200
    assert not ctx["take"](hits, 1).provenance.exhaustive, "the flag is inherited by derived sets"


def test_needs_name_the_primitives_that_read_structure_or_the_orchestrator(
    registry: CapabilityRegistry,
) -> None:
    by_name = entries(registry)
    reads = {n for n, e in by_name.items() if "structure_reader" in e.needs}
    assert reads == {"facts", "segments_of", "check"}
    assert {n for n, e in by_name.items() if "orchestrator" in e.needs} == {"search", "similar"}
    assert {n for n, e in by_name.items() if "catalog" in e.needs} == {
        "episodes",
        "twins",
        "facts",
        "episode_of",
        "check",
    }


# ============================================================================== signatures
def test_every_entry_binds_against_the_built_primitive(
    registry: CapabilityRegistry, built: dict[str, Callable[..., object]]
) -> None:
    for name, e in entries(registry).items():
        sig = inspect.signature(built[name])
        params = list(sig.parameters.values())
        named = [p for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
        if any(p.kind is p.VAR_POSITIONAL for p in params):
            assert name in POSITIONAL_ONLY_PRIMITIVES, name
            assert not named, name
            sig.bind(*[object()] * len(e.signature))
            with pytest.raises(TypeError):
                sig.bind(**{e.signature[0].name: 1})
            continue
        assert [p.name for p in named] == [p.name for p in e.signature], name
        for spec, real in zip(e.signature, named, strict=True):
            assert spec.required == (real.default is real.empty), (name, spec.name)
            if real.default is real.empty or real.default is None:
                assert spec.default is None, (name, spec.name)
            else:
                assert spec.default == real.default, (name, spec.name)
        sig.bind(**{p.name: object() for p in e.signature if p.required})
        if all(p.kind is p.KEYWORD_ONLY for p in named) and named:
            assert "keyword arguments only" in e.semantics, name


def test_the_keyword_families_match_inspect_signature(
    built: dict[str, Callable[..., object]],
) -> None:
    open_keywords = {
        n
        for n, f in built.items()
        if any(p.kind is p.VAR_KEYWORD for p in inspect.signature(f).parameters.values())
    }
    positional_only = {
        n
        for n, f in built.items()
        if any(p.kind is p.VAR_POSITIONAL for p in inspect.signature(f).parameters.values())
    }
    assert open_keywords == OPEN_KEYWORD_PRIMITIVES
    assert positional_only == POSITIONAL_ONLY_PRIMITIVES


def test_primitive_params_equal_the_names_the_runtime_derives(
    registry: CapabilityRegistry, built: dict[str, Callable[..., object]]
) -> None:
    """The runtime's ``_param_names`` (None for ``**kwargs``) and the registry agree."""
    derived: dict[str, frozenset[str] | None] = {}
    for name, f in built.items():
        ps = inspect.signature(f).parameters.values()
        derived[name] = (
            None
            if any(p.kind is p.VAR_KEYWORD for p in ps)
            else frozenset(
                p.name for p in ps if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            )
        )
    params = primitive_params(registry)
    for name, names in derived.items():
        if names is None:
            assert name not in params, name
        else:
            assert params[name] == names, name


# ============================================================================== vocabularies
def choices(e: CapabilityEntry, param: str) -> set[str]:
    spec = next(p for p in e.signature if p.name == param)
    assert spec.choices is not None
    return set(spec.choices)


def test_choices_equal_the_live_vocabularies(registry: CapabilityRegistry) -> None:
    by_name = entries(registry)
    assert choices(by_name["twins"], "vary") == set(TWINS_VARY_AXES)
    assert choices(by_name["twins"], "outcome") == set(TWINS_OUTCOMES)
    assert choices(by_name["episodes"], "outcome") == set(EPISODE_OUTCOMES)
    assert choices(by_name["episodes"], "failure_mode") == {m.value for m in FailureMode}
    assert choices(by_name["check"], "predicate") == set(CHECK_PREDICATES)
    assert choices(by_name["segments_of"], "types") == {t.value for t in SegmentType}
    assert choices(by_name["search"], "profile") == {p.value for p in RankingProfile}
    assert choices(by_name["search"], "usecase") == {u.name for u in default_usecases()}
    for param in ("keep", "vary"):
        assert choices(by_name["similar"], param) == {a.value for a in VariationAxis}
    assert choices(by_name["similar"], "outcome") == {o.value for o in OutcomeRelation}
    assert choices(by_name["result"], "stop") == set(POLICY_DECLARED_TERMINATIONS)
    assert {p.name for p in by_name["episodes"].signature} == set(EPISODE_FILTER_NAMES)


def test_search_default_profile_and_usecase_registry_follow_the_code(
    registry: CapabilityRegistry,
) -> None:
    spec = next(p for p in entries(registry)["search"].signature if p.name == "profile")
    assert spec.default == RankingProfile.scene_discovery.value
    assert all(isinstance(u.name, str) for u in default_usecases())


def test_the_aliases_equal_the_sdk_aliases() -> None:
    assert dict(FIELD_ALIASES) == dict(sdk_common.FIELD_ALIASES)


def test_the_semantics_name_the_closed_lists_they_describe(registry: CapabilityRegistry) -> None:
    by_name = entries(registry)
    twins = " ".join(by_name["twins"].semantics.split())
    for axis, task_types in TWINS_AXIS_TASK_TYPES.items():
        assert f"{axis}: {', '.join(task_types)}" in twins, axis
    table = by_name["table"].semantics
    for aggregate in AGGREGATE_NAMES:
        assert aggregate in table, aggregate
    for operator in WHERE_OPERATORS:
        assert operator in by_name["where"].semantics, operator
    for text in (by_name["episodes"].semantics, by_name["twins"].semantics):
        assert "not an error" in text


def test_search_semantics_state_the_warning_the_prompt_needs(
    registry: CapabilityRegistry,
) -> None:
    search = " ".join(entries(registry)["search"].semantics.split())
    for needle in (
        "NOT EXHAUSTIVE",
        "at most 200 hits",
        "no back-fill",
        "exact hard filter",
        "up to 256 ids",
        "post-filter",
        "fused top 300",
        "even none",
    ):
        assert needle in search, needle
    similar = " ".join(entries(registry)["similar"].semantics.split())
    assert "NOT EXHAUSTIVE" in similar and "no same-robot motion vectors" in similar


def test_absent_lookups_return_empty_values_for_the_flagged_entries(
    registry: CapabilityRegistry,
) -> None:
    flagged = {e.name for e in registry.entries if e.absent_returns_empty}
    assert flagged == {"twins", "facts", "segments_of", "episode_of", "check"}
    ctx = cast("dict[str, Any]", build_primitives(make_env()))
    ghost = "01JD8Z3X6QK4M7N9P2R5T8ZZZZ"
    assert len(ctx["twins"](ghost, vary="robot_model")) == 0
    assert ctx["facts"](ghost)["episode_id"] == ghost and ctx["facts"](ghost)["task_type"] is None
    assert len(ctx["segments_of"](ghost)) == 0
    assert ctx["episode_of"](f"{ghost}:event_phase:000")["task_type"] is None
    assert ctx["check"](ghost, "outcome_is", "success").passed is False


# ============================================================================== example fragments
PRELUDE = """\
eps = ctx.episodes(task_type="stack")
groups = ctx.group_by(eps, keys=["task_type", "robot_model"])
tbl = ctx.table(groups, n=ctx.count(), ok=ctx.rate("task_success"))
ranked = ctx.sort(tbl, "ok", descending=True)
pool = ctx.episodes(outcome="success")
first_set = ctx.episodes(robot_model="franka_panda")
second_set = ctx.episodes(robot_model="ur5e_2f85")
pick = ctx.quota_select(pool, by=["robot_model"], per_group=5, total=20, max_per_family=1)
hits = ctx.search(text="stack", top_k=20)
"""


def wrapped(fragment: str, *, prelude: bool) -> str:
    body = (PRELUDE if prelude else "") + fragment.strip() + "\n"
    if not fragment.lstrip().startswith("return"):
        body += 'return ctx.result(unresolved=["fragment"])\n'
    return "def policy(ctx, objective):\n" + "".join(f"    {line}\n" for line in body.splitlines())


def test_every_example_fragment_validates(registry: CapabilityRegistry) -> None:
    params = primitive_params(registry)
    for e in registry.entries:
        validate(
            wrapped(e.example, prelude=True),
            primitive_names=frozenset(PRIMITIVE_NAMES),
            limits=ValidatorLimits(),
            primitive_params=params,
        )
        tree = ast.parse(e.example)
        assert len(e.example.splitlines()) == 1, f"{e.name}: keep the example to one line"
        called = {
            n.func.attr
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "ctx"
        }
        assert e.name in called, f"{e.name}: the example must call the primitive it documents"


def test_every_example_fragment_runs_on_the_fake_environment(
    registry: CapabilityRegistry,
) -> None:
    profile = load_budgets(CONFIG / "budgets.yaml")
    budget = profile.default
    for e in registry.entries:
        meter = BudgetMeter(budget)
        env = make_env(meter)
        run = execute_policy(
            wrapped(e.example, prelude=True),
            SearchObjective(question="fragment"),
            env=env,
            budget=budget,
        )
        assert run.error_class in (None, "EmptyResult"), (e.name, run.error_class, run.errors)
        assert run.executed, e.name


def _strings(value: object) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {s for v in cast("list[object]", value) for s in _strings(v)}
    if isinstance(value, dict):
        return {s for v in cast("dict[str, object]", value).values() for s in _strings(v)}
    return set()


def _literals(source: str) -> set[str]:
    return {
        n.value
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }


@pytest.mark.skipif(
    not (TASKS / "casp-dev.jsonl").exists(),
    reason="data/reports/p8/tasks is absent (the frozen task sets are not in this checkout)",
)
def test_example_fragments_copy_no_task_of_dev_or_v1(registry: CapabilityRegistry) -> None:
    """No fragment carries the whole set of string parameters of any dev or v1 task."""
    tasks: list[dict[str, Any]] = []
    for name in ("casp-dev.jsonl", "casp-v1.jsonl"):
        tasks += [
            json.loads(line)
            for line in (TASKS / name).read_text(encoding="utf-8").splitlines()
            if line
        ]
    assert len(tasks) == 80
    for e in registry.entries:
        literals = _literals(e.example)
        for task in tasks:
            wanted = _strings(task["params"])
            assert not (len(wanted) >= 2 and wanted <= literals), (e.name, task["task_id"])
            # nor the full filter of a task: its values AND its events together
            assert not (len(wanted & literals) >= 4), (e.name, task["task_id"], wanted & literals)
