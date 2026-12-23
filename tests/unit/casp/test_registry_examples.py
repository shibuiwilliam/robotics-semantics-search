"""The six worked examples of the prompt (P8-E1): they validate against the real validator with the
registry's keyword sets and run on the SDK fake environment to the expected result, computed here
by an independent plain-Python reading of the question. The example parameters are disjoint from
every task of casp-dev and casp-v1 (the semantics of ``check_disjoint.py``, driven by the frozen
manifest; skipped with a visible reason when ``data/reports/p8/tasks`` is absent).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, cast

import numpy as np
import pytest

from robosearch.casp.lang import ValidatorLimits, validate
from robosearch.casp.registry import (
    PolicyExample,
    load_budgets,
    load_examples,
    load_registry,
    primitive_params,
)
from robosearch.casp.runtime import PolicyRun, execute_policy
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.sdk import SdkEnv
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import (
    PRIMITIVE_NAMES,
    Budget,
    EpisodeRecord,
    PolicyResult,
    SearchObjective,
)

from .sdk._fakes import (
    RUN_ID,
    FakeBackend,
    FakeCatalog,
    default_structure,
    eid,
    make_episode,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "casp"
TASKS = REPO / "data" / "reports" / "p8" / "tasks"

SHAPES = ("capsule", "box", "sphere", "cylinder")
MATERIALS = ("wood", "plastic", "metal", "rubber", None)
STYLES = ("nominal", "cautious")
ROBOTS = ("franka_panda", "ur5e_2f85")
MODES = ("slip", "collision", "timeout")
TOKENS = ("CONTACT_START", "GRASP_ACQUIRED", "TANGENTIAL_SLIP", "GRASP_LOSS", "OBJECT_DROP")
N_EPISODES = 600


# ------------------------------------------------------------------------------------ the world
@dataclass(frozen=True)
class Spec:
    """What the plain-Python expectations read (the same facts the records carry)."""

    index: int
    episode_id: str
    shape: str
    material: str | None
    style: str
    robot: str
    success: bool
    failure_mode: str
    duration_sec: float
    family: str | None
    phases: tuple[tuple[str, ...], ...]  # the tokens of the three event_phase segments

    @property
    def tokens(self) -> tuple[str, ...]:
        """The concatenated event_phase tokens in start order (what ``check`` reads)."""
        return tuple(t for phase in self.phases for t in phase)


def _specs() -> list[Spec]:
    rng = np.random.default_rng(20261222)
    specs: list[Spec] = []
    for i in range(N_EPISODES):
        in_family = i % 6 < 3
        block = (i // 6) * 6 if in_family else None
        member = (i % 6) if in_family else 0
        shape = (
            SHAPES[(block // 6 + member) % 4] if block is not None else SHAPES[int(rng.integers(4))]
        )
        material = MATERIALS[int(rng.integers(5))]
        success = bool(rng.random() < 0.62)
        phases = tuple(
            tuple(
                TOKENS[int(t)] for t in rng.choice(5, size=int(rng.integers(0, 3)), replace=False)
            )
            for _ in range(3)
        )
        specs.append(
            Spec(
                index=i,
                episode_id=eid(i),
                shape=shape,
                material=material,
                style=STYLES[int(rng.integers(2))],
                robot=ROBOTS[int(rng.integers(2))],
                success=success,
                failure_mode="none" if success else MODES[int(rng.integers(3))],
                duration_sec=round(4.0 + float(rng.random()) * 8.0, 3),
                family=f"fam-{block}" if block is not None else None,
                phases=phases,
            )
        )
    return specs


def _records(specs: Sequence[Spec]) -> list[EpisodeRecord]:
    out: list[EpisodeRecord] = []
    for s in specs:
        params: dict[str, Any] = {
            "target_object": s.shape,
            "material_class": s.material,
            "controller_style": s.style,
        }
        if s.family is not None:
            params.update(
                variation_family_id=s.family,
                variation_axis="target_object",
                variation_member=s.index % 6,
            )
        out.append(
            make_episode(
                s.index,
                robot=s.robot,
                task="bin_place",
                success=s.success,
                params=params,
                failure_mode=s.failure_mode,
                duration_sec=s.duration_sec,
            )
        )
    return out


def _structure(specs: Sequence[Spec]) -> list[Any]:
    docs: list[Any] = []
    for s in specs:
        docs.extend(default_structure(s.episode_id, [" ".join(phase) for phase in s.phases]))
    return docs


SPECS = _specs()


def _ordered_subsequence(wanted: Sequence[str], have: Sequence[str]) -> bool:
    it = iter(have)
    return all(any(t == h for h in it) for t in wanted)


def make_env(budget: Budget) -> SdkEnv:
    records = _records(SPECS)
    catalog = FakeCatalog(records)
    backend = FakeBackend(_structure(SPECS))
    return SdkEnv.open(
        catalog,
        IndexStructureReader(backend),
        run_id=RUN_ID,
        meter=BudgetMeter(budget),
    )


@pytest.fixture(scope="module")
def examples() -> dict[str, PolicyExample]:
    return {e.example_id: e for e in load_examples(CONFIG / "examples")}


def run_example(example: PolicyExample, source: str | None = None) -> PolicyRun:
    profile = load_budgets(CONFIG / "budgets.yaml")
    budget = profile.for_class(example.task_class)
    env = make_env(budget)
    objective = SearchObjective(question=example.question)
    return execute_policy(
        example.program if source is None else source, objective, env=env, budget=budget
    )


def result_of(run: PolicyRun) -> PolicyResult:
    assert run.error_class is None, (run.error_class, run.errors)
    assert run.result.termination_reason == "objective_satisfied", run.result
    return run.result


# ------------------------------------------------------------------------------- validation
def test_the_examples_cover_the_six_casp_examples_tasks(examples: dict[str, PolicyExample]) -> None:
    assert sorted(examples) == [f"casp-ex-0{k}" for k in range(1, 7)]
    assert [examples[k].task_class for k in sorted(examples)] == [
        "T2",
        "T3",
        "T4",
        "T5",
        "T6",
        "T7",
    ]


def test_every_example_validates_with_the_registry_keyword_sets(
    examples: dict[str, PolicyExample],
) -> None:
    params = primitive_params(load_registry(CONFIG / "sdk.yaml"))
    for example in examples.values():
        validate(
            example.program,
            primitive_names=frozenset(PRIMITIVE_NAMES),
            limits=ValidatorLimits(),
            primitive_params=params,
        )


def test_no_example_binds_a_primitive_or_stores_into_a_value(
    examples: dict[str, PolicyExample],
) -> None:
    import ast

    for example in examples.values():
        tree = ast.parse(example.program)
        bound = {
            n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        assert not bound & set(PRIMITIVE_NAMES), (example.example_id, bound & set(PRIMITIVE_NAMES))
        stores = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Subscript | ast.Attribute) and isinstance(n.ctx, ast.Store)
        ]
        assert not stores, example.example_id


# ------------------------------------------------------------------------------- the programs
def test_ex01_extreme_cell_matches_the_plain_reading(examples: dict[str, PolicyExample]) -> None:
    result = result_of(run_example(examples["casp-ex-01"]))
    cells: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for s in SPECS:
        if s.material is not None:
            cells[(s.shape, s.material)].append(s.success)
    eligible = {k: v for k, v in cells.items() if len(v) >= 20}
    rates = sorted(((sum(v) / len(v), k) for k, v in eligible.items()), reverse=True)
    assert len(rates) >= 5 and rates[0][0] > rates[1][0], "the fake world needs a unique extremum"
    best_rate, (shape, material) = rates[0]
    assert result.table is not None and result.table.columns == (
        "target_object",
        "material_class",
        "n",
        "success_rate",
    )
    assert len(result.table.rows) == 1
    got = result.table.rows[0]
    assert got[0] == shape and got[1] == material
    assert got[2] == len(eligible[(shape, material)])
    assert isinstance(got[3], float) and abs(got[3] - best_rate) <= 1e-9
    assert not result.items


def test_ex02_wide_table_matches_the_plain_reading(examples: dict[str, PolicyExample]) -> None:
    result = result_of(run_example(examples["casp-ex-02"]))
    assert result.table is not None
    assert result.table.columns == (
        "controller_style",
        "target_object",
        "n",
        "success_rate",
        "mean_duration_sec",
        "count_slip",
        "count_collision",
    )
    groups: dict[tuple[str, str], list[Spec]] = defaultdict(list)
    for s in SPECS:
        groups[(s.style, s.shape)].append(s)
    assert len(result.table.rows) == len(groups) == 8
    for row in result.table.rows:
        members = groups[(str(row[0]), str(row[1]))]
        assert row[2] == len(members)
        assert abs(float(row[3] or 0) - sum(m.success for m in members) / len(members)) <= 1e-9
        assert abs(float(row[4] or 0) - mean(m.duration_sec for m in members)) <= 1e-9
        assert row[5] == sum(m.failure_mode == "slip" for m in members)
        assert row[6] == sum(m.failure_mode == "collision" for m in members)


def _twin_pairs() -> set[tuple[str, str]]:
    """Failed capsule episodes with a successful family member (the twin differs in shape)."""
    by_family: dict[str, list[Spec]] = defaultdict(list)
    for s in SPECS:
        if s.family is not None:
            by_family[s.family].append(s)
    pairs: set[tuple[str, str]] = set()
    for s in SPECS:
        if s.family is None or s.success or s.shape != "capsule":
            continue
        for t in by_family[s.family]:
            if t.episode_id != s.episode_id and t.success:
                pairs.add((s.episode_id, t.episode_id))
    return pairs


def test_ex03_pairs_come_back_as_evidence_with_the_twin_id(
    examples: dict[str, PolicyExample],
) -> None:
    result = result_of(run_example(examples["casp-ex-03"]))
    expected = _twin_pairs()
    assert len(expected) >= 8, "the fake world needs enough pairs"
    got = {
        (i.episode_id, str(i.evidence.facts["twin_id"]))
        for i in result.items
        if i.evidence is not None
    }
    assert got == expected and len(result.items) == len(expected)


def test_ex04_the_quota_selection_satisfies_every_constraint(
    examples: dict[str, PolicyExample],
) -> None:
    result = result_of(run_example(examples["casp-ex-04"]))
    by_id = {s.episode_id: s for s in SPECS}
    ids = [i.episode_id for i in result.items]
    assert len(ids) == len(set(ids)) == 100
    pool = {s.episode_id for s in SPECS if s.robot == "franka_panda" and s.success and s.material}
    assert set(ids) <= pool
    per_material: dict[str, int] = defaultdict(int)
    per_family: dict[str, int] = defaultdict(int)
    for i in ids:
        s = by_id[i]
        per_material[str(s.material)] += 1
        if s.family is not None:
            per_family[s.family] += 1
    assert all(per_material[m] >= 20 for m in ("wood", "plastic", "metal", "rubber")), per_material
    assert max(per_family.values(), default=0) <= 1
    assert not result.unresolved, result.unresolved


def test_ex05_anchors_with_ordered_events_and_a_successful_twin(
    examples: dict[str, PolicyExample],
) -> None:
    result = result_of(run_example(examples["casp-ex-05"]))
    by_family: dict[str, list[Spec]] = defaultdict(list)
    for s in SPECS:
        if s.family is not None:
            by_family[s.family].append(s)
    expected = {
        s.episode_id
        for s in SPECS
        if not s.success
        and s.family is not None
        and _ordered_subsequence(("GRASP_ACQUIRED", "GRASP_LOSS"), s.tokens)
        and any(t.success for t in by_family[s.family] if t.episode_id != s.episode_id)
    }
    assert len(expected) >= 4, "the fake world needs several anchors"
    assert {i.episode_id for i in result.items} == expected


@pytest.mark.parametrize("threshold", [120, 9])
def test_ex06_sparse_cells_include_cells_with_zero_failures(
    examples: dict[str, PolicyExample], threshold: int
) -> None:
    example = examples["casp-ex-06"]
    source = example.program.replace("failures__lt=120", f"failures__lt={threshold}")
    assert (source != example.program) == (threshold != 120)
    result = result_of(run_example(example, source))
    cells: dict[tuple[str, str, str], int] = defaultdict(int)
    for s in SPECS:
        if s.material is not None:
            cells[(s.style, s.material, s.robot)] += int(not s.success)
    expected = {k for k, failures in cells.items() if failures < threshold}
    assert expected, "the fake world needs qualifying cells"
    assert result.table is not None
    assert result.table.columns[:3] == ("controller_style", "material_class", "robot_model")
    assert {(str(r[0]), str(r[1]), str(r[2])) for r in result.table.rows} == expected
    if threshold == 9:
        assert len(expected) < len(cells), "the threshold must cut some cells"


# ------------------------------------------------------------------------------- disjointness
def _canon(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _structure_key(task: dict[str, Any]) -> str:
    """The structure key of ``check_disjoint.py`` (class, axis, relation, keys, cell keys, count,
    events, direction, columns, filter field names)."""
    p = cast("dict[str, Any]", task["params"])
    flt = cast(
        "dict[str, Any]",
        p.get("filters") or p.get("pool_filters") or p.get("anchor_filters") or {},
    )
    probe = cast("dict[str, Any]", p.get("probe") or {})
    return _canon(
        {
            "class": task["class"],
            "axis": p.get("axis"),
            "relation": p.get("relation"),
            "keys": p.get("keys"),
            "cell_keys": p.get("cell_keys"),
            "count": p.get("count"),
            "events": p.get("events"),
            "direction": p.get("direction"),
            "columns": sorted(p["columns"]) if "columns" in p else None,
            "filter_fields": sorted(k for k in flt if k != "outcome"),
            "probe": probe.get("type"),
        }
    )


def _load_tasks(name: str) -> list[dict[str, Any]]:
    manifest = json.loads((TASKS / "manifest.json").read_text(encoding="utf-8"))
    path = TASKS / name
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == manifest["files"][name]["sha256"], f"{name} differs from the frozen manifest"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


_NEEDS_TASKS = pytest.mark.skipif(
    not (TASKS / "manifest.json").exists(),
    reason="data/reports/p8/tasks is absent (the frozen task sets are not in this checkout)",
)


@_NEEDS_TASKS
def test_example_questions_equal_the_casp_examples_texts(
    examples: dict[str, PolicyExample],
) -> None:
    tasks = {t["task_id"]: t for t in _load_tasks("casp-examples.jsonl")}
    assert set(tasks) == set(examples)
    for task_id, task in tasks.items():
        assert examples[task_id].question == task["text_en"], task_id
        assert examples[task_id].task_class == task["class"], task_id


@_NEEDS_TASKS
def test_example_parameters_are_disjoint_from_dev_and_v1(
    examples: dict[str, PolicyExample],
) -> None:
    ex = _load_tasks("casp-examples.jsonl")
    ref = [*_load_tasks("casp-dev.jsonl"), *_load_tasks("casp-v1.jsonl")]
    ref_params = {_canon(t["params"]) for t in ref}
    ref_structure: dict[str, set[str]] = defaultdict(set)
    for t in ref:
        ref_structure[t["class"]].add(_structure_key(t))
    templates = {t["template_id"] for t in ref}
    assert {t["task_id"] for t in ex} == set(examples)
    for t in ex:
        assert t["template_id"] not in templates, t["task_id"]
        assert _canon(t["params"]) not in ref_params, t["task_id"]
        assert _structure_key(t) not in ref_structure[t["class"]], t["task_id"]
        assert t["program_code"] is None
