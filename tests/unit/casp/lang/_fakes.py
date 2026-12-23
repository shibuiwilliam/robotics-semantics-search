"""A fake primitive table, handle types and a fake clock for the PolicyPy tests (P8-L1, P8-L2).

Everything is plain Python over a 24-episode in-memory corpus; nothing here imports the SDK,
schemas or settings (the interpreter must not either: contract C16).
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

from robosearch.casp.lang import (
    Hooks,
    Interpreter,
    PrimitiveFailure,
    RunLimits,
    ValidatedModule,
    ValidatorLimits,
    validate,
)

PRIMITIVES = (
    "episodes",
    "twins",
    "facts",
    "segments_of",
    "episode_of",
    "group_by",
    "table",
    "count",
    "count_where",
    "rate",
    "mean",
    "median",
    "where",
    "sort",
    "take",
    "dedupe",
    "union",
    "quota_select",
    "coverage",
    "search",
    "similar",
    "check",
    "show",
    "summary",
    "evidence",
    "result",
)
PRIMITIVE_NAMES: frozenset[str] = frozenset(PRIMITIVES)

ROW_FIELDS = frozenset(
    {
        "episode_id",
        "task_type",
        "robot_model",
        "target_object",
        "task_success",
        "failure_mode",
        "surface_friction",
        "family_id",
    }
)


# ----------------------------------------------------------------------------- handles
class FakeRow(Mapping[str, object]):
    """An episode row; ``r.task_success`` resolves through the mapping (the default reader)."""

    def __init__(self, data: Mapping[str, object]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> object:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        return hash(self._data["episode_id"])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, FakeRow) and self._data == other._data


@dataclass(frozen=True)
class FakeSet:
    rows: tuple[FakeRow, ...]
    exhaustive: bool = True

    def __iter__(self) -> Iterator[FakeRow]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class FakeTable:
    columns: tuple[str, ...]
    rows: tuple[tuple[object, ...], ...]

    def __iter__(self) -> Iterator[FakeRow]:
        return iter(FakeRow(dict(zip(self.columns, r, strict=True))) for r in self.rows)

    def __len__(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class FakeGroups:
    keys: tuple[str, ...]
    groups: tuple[tuple[tuple[object, ...], tuple[FakeRow, ...]], ...]


ATTRIBUTES: dict[type, frozenset[str]] = {
    FakeRow: ROW_FIELDS,
    FakeSet: frozenset(),
    FakeTable: frozenset({"columns"}),
    FakeGroups: frozenset(),
}
ITERABLE: frozenset[type] = frozenset({FakeRow, FakeSet, FakeTable})


# ----------------------------------------------------------------------------- corpus
def _corpus() -> tuple[FakeRow, ...]:
    """24 episodes: 12 base episodes and, for each, a twin of the same family (index + 12) with a
    0.2 higher friction; the twins all succeed except episode 16."""
    rows: list[FakeRow] = []
    tasks = ("stack", "pick_and_place")
    robots = ("franka_panda", "ur5e")
    shapes = ("box", "sphere", "capsule")
    for i in range(24):
        success = i % 3 != 0 if i < 12 else i != 16
        base = 0.4 + 0.1 * ((i % 12) % 3)
        rows.append(
            FakeRow(
                {
                    "episode_id": f"ep{i:02d}",
                    "task_type": tasks[i % 2],
                    "robot_model": robots[(i // 2) % 2],
                    "target_object": shapes[i % 3],
                    "task_success": success,
                    "failure_mode": None if success else ("slip" if i % 2 else "collision"),
                    "surface_friction": round(base + (0.2 if i >= 12 else 0.0), 1),
                    "family_id": f"fam{i % 12:02d}",
                }
            )
        )
    return tuple(rows)


CORPUS = _corpus()
EVENTS: dict[str, tuple[str, ...]] = {
    r["episode_id"]: ("CONTACT", "SLIP", "OBJECT_DROP") if not r["task_success"] else ("CONTACT",)  # type: ignore[misc]
    for r in CORPUS
}


def _row(x: object) -> FakeRow:
    if isinstance(x, FakeRow):
        return x
    raise PrimitiveFailure(code="PrimitiveError", message="not a row handle")


def _rows(x: object) -> tuple[FakeRow, ...]:
    if isinstance(x, FakeSet):
        return x.rows
    if isinstance(x, FakeTable):
        return tuple(iter(x))
    raise PrimitiveFailure(code="PrimitiveError", message="not a set handle")


@dataclass
class FakeHost:
    """Primitive implementations plus a call log."""

    calls: list[str] = field(default_factory=lambda: [])
    log: list[str] = field(default_factory=lambda: [])

    # ---- reads
    def episodes(self, **filters: object) -> FakeSet:
        rows = list(CORPUS)
        for key, value in filters.items():
            if key == "outcome":
                if value == "success":
                    rows = [r for r in rows if r["task_success"]]
                elif value == "failure":
                    rows = [r for r in rows if not r["task_success"]]
                elif value != "any":
                    raise PrimitiveFailure(code="PrimitiveError", message="bad outcome value")
            elif key in ROW_FIELDS:
                rows = [r for r in rows if r[key] == value]
            else:
                raise PrimitiveFailure(code="PrimitiveError", message="unknown argument")
        return FakeSet(tuple(rows))

    def twins(self, x: object, vary: str = "surface_friction", outcome: str = "any") -> FakeSet:
        anchor = _row(x)
        out = [
            r
            for r in CORPUS
            if r["family_id"] == anchor["family_id"] and r["episode_id"] != anchor["episode_id"]
        ]
        if outcome == "success":
            out = [r for r in out if r["task_success"]]
        elif outcome == "opposite":
            out = [r for r in out if r["task_success"] != anchor["task_success"]]
        return FakeSet(tuple(out))

    def facts(self, x: object) -> FakeRow:
        if isinstance(x, FakeSet):
            if len(x) != 1:
                raise PrimitiveFailure(code="PrimitiveError", message="facts needs one episode")
            return x.rows[0]
        return _row(x)

    def episode_of(self, x: object) -> FakeRow:
        return _row(x)

    def segments_of(self, x: object) -> list[dict[str, object]]:
        row = _row(x)
        return [
            {"phase": t, "start_sec": float(i)}
            for i, t in enumerate(EVENTS[str(row["episode_id"])])
        ]

    # ---- aggregation and tables
    def group_by(self, x: object, keys: list[str]) -> FakeGroups:
        buckets: dict[tuple[object, ...], list[FakeRow]] = {}
        for r in _rows(x):
            buckets.setdefault(tuple(r[k] for k in keys), []).append(r)
        ordered = sorted(buckets.items(), key=lambda kv: tuple(str(v) for v in kv[0]))
        return FakeGroups(tuple(keys), tuple((k, tuple(v)) for k, v in ordered))

    def count(self, x: object = None) -> object:
        if x is None:
            return ("agg", "count", None)
        return len(_rows(x))

    def count_where(self, field_name: str, value: object) -> object:
        return ("agg", "count_where", (field_name, value))

    def rate(self, field_name: str) -> object:
        return ("agg", "rate", field_name)

    def mean(self, field_name: str) -> object:
        return ("agg", "mean", field_name)

    def median(self, field_name: str) -> object:
        return ("agg", "median", field_name)

    def table(self, groups: object, **aggs: object) -> FakeTable:
        if not isinstance(groups, FakeGroups):
            raise PrimitiveFailure(code="PrimitiveError", message="table needs groups")
        columns = (*groups.keys, *aggs.keys())
        out: list[tuple[object, ...]] = []
        for key, rows in groups.groups:
            cells: list[object] = []
            for raw_spec in aggs.values():
                spec: tuple[Any, ...] = cast("tuple[Any, ...]", raw_spec)
                kind: Any = spec[1]
                arg: Any = spec[2]
                if kind == "count":
                    cells.append(len(rows))
                elif kind == "rate":
                    cells.append(sum(1 for r in rows if r[str(arg)]) / len(rows))
                elif kind == "count_where":
                    fname: Any = arg[0]
                    wanted: Any = arg[1]
                    cells.append(sum(1 for r in rows if r[fname] == wanted))
                elif kind == "mean":
                    vals = [float(r[str(arg)]) for r in rows]  # type: ignore[arg-type]
                    cells.append(sum(vals) / len(vals))
                else:
                    raise PrimitiveFailure(code="PrimitiveError", message="unknown aggregate")
            out.append((*key, *cells))
        return FakeTable(columns, tuple(out))

    def where(self, x: object, **ops: object) -> object:
        if isinstance(x, FakeTable):
            keep: list[tuple[object, ...]] = []
            for raw in x.rows:
                row = dict(zip(x.columns, raw, strict=True))
                ok = True
                for op, bound in ops.items():
                    name, _, kind = op.rpartition("__")
                    value: Any = row[name]
                    limit: Any = bound
                    if kind == "gte":
                        ok = ok and bool(value >= limit)
                    elif kind == "lt":
                        ok = ok and bool(value < limit)
                    elif kind == "eq":
                        ok = ok and value == bound
                    else:
                        raise PrimitiveFailure(code="PrimitiveError", message="unknown operator")
                if ok:
                    keep.append(raw)
            return FakeTable(x.columns, tuple(keep))
        rows = [r for r in _rows(x) if all(r[k] == v for k, v in ops.items() if "__" not in k)]
        return FakeSet(tuple(rows))

    def sort(self, x: object, key: str, descending: bool = False) -> object:
        if isinstance(x, FakeTable):
            idx = x.columns.index(key)
            rows = sorted(x.rows, key=lambda r: (r[idx], str(r)), reverse=descending)  # type: ignore[arg-type,return-value]
            return FakeTable(x.columns, tuple(rows))
        rows2 = sorted(
            _rows(x), key=lambda r: (str(r[key]), str(r["episode_id"])), reverse=descending
        )
        return FakeSet(tuple(rows2))

    def take(self, x: object, n: int) -> object:
        if isinstance(x, FakeTable):
            return FakeTable(x.columns, x.rows[:n])
        return FakeSet(_rows(x)[:n])

    def dedupe(self, x: object, by: str) -> FakeSet:
        seen: set[object] = set()
        out: list[FakeRow] = []
        for r in _rows(x):
            if r[by] not in seen:
                seen.add(r[by])
                out.append(r)
        return FakeSet(tuple(out))

    def union(self, a: object, b: object) -> FakeSet:
        seen: set[str] = set()
        out: list[FakeRow] = []
        for r in (*_rows(a), *_rows(b)):
            if str(r["episode_id"]) not in seen:
                seen.add(str(r["episode_id"]))
                out.append(r)
        return FakeSet(tuple(out))

    def quota_select(
        self, x: object, by: list[str], per_group: int, max_per_family: int = 1, seed: int = 0
    ) -> FakeSet:
        taken: dict[tuple[object, ...], int] = {}
        fam: dict[object, int] = {}
        out: list[FakeRow] = []
        for r in sorted(_rows(x), key=lambda r: str(r["episode_id"])):
            key = tuple(r[k] for k in by)
            if taken.get(key, 0) >= per_group or fam.get(r["family_id"], 0) >= max_per_family:
                continue
            taken[key] = taken.get(key, 0) + 1
            fam[r["family_id"]] = fam.get(r["family_id"], 0) + 1
            out.append(r)
        return FakeSet(tuple(out))

    def coverage(self, x: object, by: list[str], targets: dict[str, int]) -> dict[str, object]:
        counts: dict[tuple[object, ...], int] = {}
        for r in _rows(x):
            key = tuple(r[k] for k in by)
            counts[key] = counts.get(key, 0) + 1
        want = targets.get("*", 1)
        missing = [list(k) for k, v in sorted(counts.items(), key=str) if v < want]
        return {"missing": missing, "cells": len(counts)}

    # ---- retrieval (a canned, ordered ranking)
    def search(
        self, text: str = "", event: list[str] | None = None, top_k: int = 50, **kw: object
    ) -> FakeSet:
        self.calls.append("search")
        need = tuple(event or ())
        rows = [
            r
            for r in CORPUS
            if all(any(e == t for e in EVENTS[str(r["episode_id"])]) for t in need)
        ]
        return FakeSet(tuple(rows[:top_k]), exhaustive=False)

    def similar(self, x: object, top_k: int = 10) -> FakeSet:
        return FakeSet(tuple(CORPUS[:top_k]), exhaustive=False)

    def check(self, x: object, predicate: str, *args: object, **kw: object) -> dict[str, object]:
        row = _row(x)
        if predicate == "outcome_is":
            ok = (args[0] == "success") == bool(row["task_success"])
        elif predicate == "has_events":
            tokens: Any = args[0]
            events = list(EVENTS[str(row["episode_id"])])
            it = iter(events)
            ok = all(any(t == e for e in it) for t in tokens)
        else:
            raise PrimitiveFailure(code="PrimitiveError", message="unknown predicate")
        return {"predicate": predicate, "ok": ok}

    # ---- presentation and result
    def show(self, x: object, n: int = 5) -> str:
        return f"{len(_rows(x))} rows"

    def summary(self, x: object) -> dict[str, object]:
        rows = _rows(x)
        return {"count": len(rows), "failures": sum(1 for r in rows if not r["task_success"])}

    def evidence(
        self, x: object, claim: str, checks: list[object] | None = None
    ) -> dict[str, object]:
        row = _row(x)
        return {"episode_id": row["episode_id"], "claim": claim, "checks": list(checks or [])}

    def result(
        self,
        items: list[object] | None = None,
        table: object = None,
        unresolved: list[object] | None = None,
        stop: str = "objective_satisfied",
    ) -> dict[str, object]:
        rows: object = None
        if isinstance(table, FakeTable):
            rows = [dict(zip(table.columns, r, strict=True)) for r in table.rows]
        out_items: list[object] = []
        for it in items or []:
            out_items.append(str(it["episode_id"]) if isinstance(it, FakeRow) else it)
        return {
            "items": out_items,
            "table": rows,
            "unresolved": list(unresolved or []),
            "stop": stop,
        }

    def table_of(self) -> dict[str, Callable[..., object]]:
        names = {n: getattr(self, n) for n in PRIMITIVES}
        return names


class FakeClock:
    """A monotonic fake clock: every read advances by ``tick`` seconds."""

    def __init__(self, tick: float = 0.0, start: float = 0.0) -> None:
        self.now = start
        self.tick = tick
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        self.now += self.tick
        return self.now


# ----------------------------------------------------------------------------- builders
def compile_policy(source: str, **limit_kw: int) -> ValidatedModule:
    return validate(
        source,
        primitive_names=PRIMITIVE_NAMES,
        limits=ValidatorLimits(**limit_kw) if limit_kw else ValidatorLimits(),
    )


def make_interpreter(
    host: FakeHost | None = None,
    *,
    limits: RunLimits | None = None,
    clock: Callable[[], float] | None = None,
    hooks: Hooks | None = None,
    extra: Mapping[str, Callable[..., object]] | None = None,
) -> Interpreter:
    h = host or FakeHost()
    prims = dict(h.table_of())
    if extra:
        prims.update(extra)
    return Interpreter(
        prims,
        ATTRIBUTES,
        limits or RunLimits(),
        clock or FakeClock(),
        hooks,
        iterable_types=ITERABLE,
    )


def unchecked(source: str) -> ValidatedModule:
    """A module that skipped the validator: used to test the interpreter's defence in depth."""
    return ValidatedModule(
        tree=ast.parse(source),
        functions=(),
        source_sha256="0" * 64,
        source_bytes=len(source.encode("utf-8")),
        node_count=0,
    )


def run_source(
    source: str,
    objective: object = None,
    *,
    host: FakeHost | None = None,
    limits: RunLimits | None = None,
    clock: Callable[[], float] | None = None,
    hooks: Hooks | None = None,
    validator_limits: ValidatorLimits | None = None,
    extra: Mapping[str, Callable[..., object]] | None = None,
) -> object:
    names = PRIMITIVE_NAMES | frozenset(extra or {})
    module = validate(
        source,
        primitive_names=names,
        limits=validator_limits or ValidatorLimits(),
    )
    return make_interpreter(host, limits=limits, clock=clock, hooks=hooks, extra=extra).run(
        module, objective
    )


def run_unchecked(
    source: str,
    objective: object = None,
    *,
    host: FakeHost | None = None,
    limits: RunLimits | None = None,
    clock: Callable[[], float] | None = None,
    hooks: Hooks | None = None,
    extra: Mapping[str, Callable[..., object]] | None = None,
) -> object:
    return make_interpreter(host, limits=limits, clock=clock, hooks=hooks, extra=extra).run(
        unchecked(source), objective
    )


def ret(expr: str) -> str:
    """A policy returning one expression."""
    return f"def policy(ctx, objective):\n    return {expr}\n"


_LOC: dict[str, Any] = {"lineno": 1, "col_offset": 0, "end_lineno": 1, "end_col_offset": 0}


def _module_returning(value: ast.expr) -> ast.Module:
    fn = ast.FunctionDef(
        name="policy",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="ctx", **_LOC), ast.arg(arg="objective", **_LOC)],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[ast.Return(value=value, **_LOC)],
        decorator_list=[],
        type_params=[],
        **_LOC,
    )
    return ast.Module(body=[fn], type_ignores=[])


def deep_sum_tree(depth: int) -> ast.Module:
    """``return 1 + 1 + ... + 1`` as a left-nested BinOp chain of ``depth`` levels, built without
    recursion (``ast.fix_missing_locations`` and ``ast.parse`` both recurse)."""
    inner: ast.expr = ast.Constant(value=1, **_LOC)
    for _ in range(depth):
        inner = ast.BinOp(left=inner, op=ast.Add(), right=ast.Constant(value=1, **_LOC), **_LOC)
    return _module_returning(inner)


def future_node_tree() -> ast.Module:
    """A tree holding a node type no Python version defines."""

    class FutureNode(ast.expr):
        _fields = ()

    return _module_returning(FutureNode(**_LOC))
