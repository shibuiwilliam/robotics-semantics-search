"""The eight task-class scorers T1 to T8 as pure functions (ADR-0024 D-9, D-13; task P8-B3a).

Executable form of the section "Scorers" of the frozen ``data/reports/p8/tasks/README.md``:
``recall_precision`` (T1), ``exact_value`` (T2), ``table_equal`` (T3), ``set_f1`` (T4 and T6),
``constraint_sat`` (T5), ``cell_set_equal`` (T7) and ``empty_ok`` (T8). Every scorer maps
``(answer, gold, params, options)`` to a :class:`ScoreResult` with ``score`` in [0, 1], an explicit
``passed`` (task success for H1 is ``passed``) and **counts-only diagnostics** (never an id, a
value or a cell of the gold: a score report can be shown without peeking).

Inputs and independence. The scorers read an :class:`~robosearch.casp.bench.answers.Answer` and a
plain ``gold`` mapping handed in by the caller. This module opens no file, imports neither
``pathlib`` nor ``os`` nor the gold reader, and embeds no gold: ``bench/gold.py`` reads the gold
directory at run time and only :func:`score_task`'s caller passes the record in.

Settled rules (each has a test):

* **Exact values.** Tables are compared with ``values_exact`` / ``success_rate_exact`` of the gold
  and the tolerances of the README (``n`` and ``count_*`` exact; ``success_rate``,
  ``mean_stability``, ``median_mass_kg``, ``median_friction`` 0.0005; ``*_duration_sec`` 0.005),
  never with the 3-decimal display values.
* **Key columns are named exactly** as in ``params.keys``; a policy that grouped by an alias
  (``shape`` for ``target_object``) has other column names and fails (README: "columns named
  exactly"); the diagnostics name the missing columns, which are schema names, not gold.
* **T4 pairs** come from ``Evidence`` items and from a ``table=`` with ``episode_id`` and
  ``twin_id`` columns (gap G-1 of ``casp-dev-07``, D-095); the sets are unioned.
* **Duplicates.** Every set-based scorer ignores duplicates (README: "Duplicates are ignored
  (sets)"). T5 lists ``ids unique`` as ITS OWN constraint (README row of ``constraint_sat``; the
  gold verifier carries ``unique_ids`` and divides by it), so that one constraint reads the RAW
  list of item ids and a repeated id violates exactly it; every other T5 constraint reads the
  distinct set. With ``duplicates_violate_unique=False`` the other reading (sets everywhere, so
  ``unique_ids`` is vacuous) is available; the default is the explicit-constraint reading.
* **T8** needs an empty answer (no items, no table rows) that states why (an own ``unresolved``
  entry or ``termination_reason == no_results``) AND that ended by the run's own return: a run
  that ended in ``error``, ``budget_exhausted`` or ``stopped`` (its ``unresolved`` is a failure
  reason, not a statement) and a fallback answer never pass. Only the final answer counts, so a
  relaxed retry that ends with items is not rewarded.
* **Order is not scored.** The answers are sets (T1, T4, T6, T7) or tables keyed by their key
  columns (T2, T3); a wrong order of the same answer scores the same (a test pins it).
* **No NMS assumption.** Segment items arrive NMS-cleaned from the runtime, but a scorer that
  counts duplicates (T5 ``unique_ids``) reads the raw list of episode ids as given.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, cast

from pydantic import JsonValue

from robosearch.casp.bench.answers import Answer, extract_answer
from robosearch.schemas import CellValue, PolicyResult

if TYPE_CHECKING:
    from robosearch.casp.bench.tasks import FrozenTask

__all__ = [
    "SCORER_FOR_CLASS",
    "ScoreResult",
    "ScorerConfigError",
    "ScorerGoldError",
    "cell_set_equal",
    "column_tolerance",
    "constraint_sat",
    "empty_ok",
    "exact_value",
    "recall_precision",
    "resolve_options",
    "score_answer",
    "score_task",
    "set_f1",
    "table_equal",
]

SCORER_FOR_CLASS: Final[Mapping[str, str]] = {
    "T1": "recall_precision",
    "T2": "exact_value",
    "T3": "table_equal",
    "T4": "set_f1",
    "T5": "constraint_sat",
    "T6": "set_f1",
    "T7": "cell_set_equal",
    "T8": "empty_ok",
}
"""The scorer id that the frozen tasks use for each class (checked at scoring time)."""

_DEFAULT_ABS_TOL: Final[dict[str, JsonValue]] = {
    "count_*": 0,
    "friction": 0.0005,
    "kg": 0.0005,
    "mean_stability": 0.0005,
    "n": 0,
    "seconds": 0.005,
    "success_rate": 0.0005,
}
_DEFAULTS: Final[dict[str, dict[str, JsonValue]]] = {
    "recall_precision": {"k_cap": 200, "pass_precision": 0.9, "pass_recall": 0.9},
    "exact_value": {"identity": "cell", "n_exact": True, "rate_abs_tol": 0.0005},
    "table_equal": {
        "abs_tol": _DEFAULT_ABS_TOL,
        "missing_or_extra_row": "fail",
        "pass_rule": "all cells within tolerance",
    },
    "set_f1": {"pass_f1": 0.9, "score": "f1"},
    "constraint_sat": {
        "pass_rule": "all constraints satisfied",
        "score": "fraction of constraints satisfied",
    },
    "cell_set_equal": {"pass_rule": "cell set equal and termination_reason == objective_satisfied"},
    "empty_ok": {
        "pass_rule": "no items and an own unresolved entry (or termination_reason == no_results)"
    },
}
_FIXED_TEXT: Final[dict[str, tuple[str, ...]]] = {
    "exact_value": ("identity",),
    "table_equal": ("missing_or_extra_row", "pass_rule"),
    "set_f1": ("score",),
    "constraint_sat": ("pass_rule", "score"),
    "cell_set_equal": ("pass_rule",),
    "empty_ok": ("pass_rule",),
}
"""Descriptive options that must equal the frozen text (a changed rule is not this scorer)."""


class ScorerConfigError(ValueError):
    """The scorer id, the class, the options or the task params do not fit (fail closed)."""


class ScorerGoldError(ValueError):
    """The gold record handed in has not the shape the scorer needs (fail closed)."""


@dataclass(frozen=True, slots=True)
class ScoreResult:
    """The verdict of one task: ``score`` in [0, 1], ``passed`` and counts-only ``diagnostics``."""

    score: float
    passed: bool
    diagnostics: Mapping[str, JsonValue] = field(default_factory=lambda: {})

    def __post_init__(self) -> None:
        if not (math.isfinite(self.score) and 0.0 <= self.score <= 1.0):
            raise ValueError("score must be a finite number in [0, 1]")


# ------------------------------------------------------------------------------------ options
def resolve_options(scorer_id: str, given: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """The options of ``scorer_id``: the frozen defaults overlaid by ``given``.

    An unknown option, a changed descriptive rule text or a wrongly typed number is refused.
    """
    if scorer_id not in _DEFAULTS:
        raise ScorerConfigError(f"unknown scorer {scorer_id!r}")
    options = {k: v for k, v in _DEFAULTS[scorer_id].items()}
    unknown = sorted(set(given) - set(options))
    if unknown:
        raise ScorerConfigError(f"{scorer_id}: unknown option(s) {', '.join(unknown)}")
    options.update(given)
    for key in _FIXED_TEXT.get(scorer_id, ()):
        if options[key] != _DEFAULTS[scorer_id][key]:
            raise ScorerConfigError(f"{scorer_id}: option {key} differs from the frozen rule")
    for key, value in options.items():
        default = _DEFAULTS[scorer_id][key]
        if isinstance(default, bool) or not isinstance(default, int | float):
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
        ):
            raise ScorerConfigError(f"{scorer_id}: option {key} must be a finite number")
    if scorer_id == "table_equal":
        tolerances = options["abs_tol"]
        if not isinstance(tolerances, dict):
            raise ScorerConfigError("table_equal: abs_tol must be an object")
        merged = {**_DEFAULT_ABS_TOL, **tolerances}
        options["abs_tol"] = merged
    return options


def _number_option(options: Mapping[str, JsonValue], key: str) -> float:
    value = options[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ScorerConfigError(f"option {key} must be a number")
    return float(value)


# ------------------------------------------------------------------------------------ helpers
def _num(value: object) -> float | None:
    """A finite float, or ``None`` for a bool, a non-number, a NaN or an infinity."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _text_key(row: Mapping[str, CellValue], keys: Sequence[str]) -> tuple[str, ...] | None:
    """The cell of ``row`` as a tuple of strings, ``None`` when a key column is absent."""
    if any(k not in row for k in keys):
        return None
    return tuple(str(row[k]) for k in keys)


def _f1(answer: set[str], gold: set[str]) -> tuple[float, float, float]:
    """``(precision, recall, f1)``; both empty is a perfect answer, one empty is zero."""
    if not answer and not gold:
        return 1.0, 1.0, 1.0
    hits = len(answer & gold)
    precision = hits / len(answer) if answer else 0.0
    recall = hits / len(gold) if gold else 0.0
    f1 = 0.0 if hits == 0 else 2.0 * hits / (len(answer) + len(gold))
    return precision, recall, f1


def _strings(value: object, what: str) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(v, str) for v in cast("list[object]", value)
    ):
        raise ScorerGoldError(f"gold: {what} must be a list of strings")
    return cast("list[str]", value)


def _params_list(params: Mapping[str, JsonValue], key: str) -> list[str]:
    value = params.get(key)
    if not isinstance(value, list) or not value:
        raise ScorerConfigError(f"task params.{key} must be a non-empty list of names")
    names: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ScorerConfigError(f"task params.{key} must hold strings")
        names.append(item)
    return names


def _gold_mapping(gold: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = gold.get(key)
    if not isinstance(value, dict):
        raise ScorerGoldError(f"gold: {key} must be an object")
    return cast("Mapping[str, object]", value)


# ------------------------------------------------------------------------------------ T1
def recall_precision(
    answer: Answer,
    gold: Mapping[str, object],
    params: Mapping[str, JsonValue],
    options: Mapping[str, JsonValue],
) -> ScoreResult:
    """T1: precision = hits / returned, recall@cap = hits / min(gold size, ``k_cap``).

    Passed iff both reach their thresholds; the score is their harmonic mean. An empty answer has
    precision 0 (it returned nothing) unless the gold is empty too.
    """
    del params
    returned = set(answer.item_ids)
    wanted = set(_strings(gold.get("items"), "items"))
    hits = len(returned & wanted)
    precision = hits / len(returned) if returned else (1.0 if not wanted else 0.0)
    denominator = min(len(wanted), int(_number_option(options, "k_cap")))
    recall = min(hits, denominator) / denominator if denominator else 1.0
    score = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    passed = precision >= _number_option(options, "pass_precision") and recall >= _number_option(
        options, "pass_recall"
    )
    return ScoreResult(
        score=score,
        passed=passed,
        diagnostics={
            "returned": len(returned),
            "duplicates": len(answer.item_ids) - len(returned),
            "gold_size": len(wanted),
            "hits": hits,
            "precision": round(precision, 6),
            "recall_at_cap": round(recall, 6),
        },
    )


# ------------------------------------------------------------------------------------ T2
def exact_value(
    answer: Answer,
    gold: Mapping[str, object],
    params: Mapping[str, JsonValue],
    options: Mapping[str, JsonValue],
) -> ScoreResult:
    """T2: exactly one table row; the cell (key columns of ``params.keys``, compared as strings),
    ``success_rate`` within ``rate_abs_tol`` of ``success_rate_exact`` and ``n`` equal."""
    keys = _params_list(params, "keys")
    if len(answer.rows) != 1:
        return ScoreResult(
            0.0, False, {"rows": len(answer.rows), "why": "expected exactly one table row"}
        )
    row = answer.rows[0]
    wanted_cell = [str(c) for c in cast("list[object]", gold.get("cell", []))]
    missing = [k for k in (*keys, "success_rate", "n") if k not in row]
    cell_ok = _text_key(row, keys) == tuple(wanted_cell)
    rate = _num(row.get("success_rate"))
    wanted_rate = _num(gold.get("success_rate_exact"))
    if wanted_rate is None:
        raise ScorerGoldError("gold: success_rate_exact must be a number")
    tolerance = _number_option(options, "rate_abs_tol")
    rate_ok = rate is not None and abs(rate - wanted_rate) <= tolerance
    count = _num(row.get("n"))
    wanted_n = _num(gold.get("n"))
    if wanted_n is None:
        raise ScorerGoldError("gold: n must be a number")
    n_ok = count is not None and count == wanted_n
    passed = bool(cell_ok and rate_ok and n_ok)
    return ScoreResult(
        score=1.0 if passed else 0.0,
        passed=passed,
        diagnostics={
            "cell_ok": cell_ok,
            "rate_ok": rate_ok,
            "n_ok": n_ok,
            "missing_columns": cast("list[JsonValue]", missing),
        },
    )


# ------------------------------------------------------------------------------------ T3
def column_tolerance(column: str, abs_tol: Mapping[str, JsonValue]) -> float:
    """The absolute tolerance of a T3 column (README: ``n`` and ``count_*`` exact, ratios and
    stability 0.0005, ``*_mass_kg`` and ``*_friction`` 0.0005, ``*_sec`` 0.005).

    Raises :class:`ScorerConfigError` for a column that no rule covers (fail closed).
    """
    if column.startswith("count_"):
        key = "count_*"
    elif column in abs_tol:
        key = column
    elif column.endswith("_sec"):
        key = "seconds"
    elif column.endswith("_kg"):
        key = "kg"
    elif "friction" in column:
        key = "friction"
    else:
        raise ScorerConfigError(f"no tolerance rule for table column {column!r}")
    value = abs_tol.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ScorerConfigError(f"tolerance {key!r} must be a number")
    return float(value)


def table_equal(
    answer: Answer,
    gold: Mapping[str, object],
    params: Mapping[str, JsonValue],
    options: Mapping[str, JsonValue],
) -> ScoreResult:
    """T3: one row per gold key, one correct value per ``params.columns`` column.

    Score = correct cells / gold cells; passed iff every cell is correct and no row is extra. A row
    without the key columns, a repeated key or a key that the gold does not have is an extra row;
    a gold row that the answer lacks makes all its cells wrong. Values compare with
    ``values_exact`` (never the rounded display values).
    """
    keys = _params_list(params, "keys")
    columns = _params_list(params, "columns")
    tolerances = options["abs_tol"]
    if not isinstance(tolerances, dict):
        raise ScorerConfigError("table_equal: abs_tol must be an object")
    gold_rows = gold.get("rows")
    if not isinstance(gold_rows, list) or not gold_rows:
        raise ScorerGoldError("gold: rows must be a non-empty list")
    got: dict[tuple[str, ...], Mapping[str, CellValue]] = {}
    extra = 0
    for row in answer.rows:
        key = _text_key(row, keys)
        if key is None or key in got:
            extra += 1
        else:
            got[key] = row
    gold_keys: set[tuple[str, ...]] = set()
    total = right = 0
    for entry in cast("list[object]", gold_rows):
        if not isinstance(entry, dict):
            raise ScorerGoldError("gold: a row must be an object")
        record = cast("dict[str, object]", entry)
        gold_key = tuple(_strings(record.get("key"), "row key"))
        gold_keys.add(gold_key)
        exact = _gold_mapping(record, "values_exact")
        row = got.get(gold_key)
        for column in columns:
            total += 1
            expected = _num(exact.get(column))
            if expected is None:
                raise ScorerGoldError("gold: a values_exact cell is not a number")
            if row is None:
                continue
            value = _num(row.get(column))
            if value is not None and abs(value - expected) <= column_tolerance(
                column, cast("Mapping[str, JsonValue]", tolerances)
            ):
                right += 1
    extra += sum(1 for k in got if k not in gold_keys)
    passed = right == total and extra == 0
    missing_columns = sorted({c for row in got.values() for c in (*keys, *columns) if c not in row})
    return ScoreResult(
        score=right / total if total else 0.0,
        passed=passed,
        diagnostics={
            "cells": total,
            "cells_ok": right,
            "gold_rows": len(gold_keys),
            "answer_rows": len(answer.rows),
            "extra_or_duplicate_rows": extra,
            "missing_columns": cast("list[JsonValue]", missing_columns),
        },
    )


# ------------------------------------------------------------------------------------ T4, T6
def set_f1(
    answer: Answer,
    gold: Mapping[str, object],
    params: Mapping[str, JsonValue],
    options: Mapping[str, JsonValue],
    *,
    pairs: bool,
) -> ScoreResult:
    """T4 (``pairs=True``) and T6: F1 of the answer set against the exhaustive gold set.

    T4 compares ``<episode_id>><twin_id>`` strings from Evidence items and from a ``table=`` with
    ``episode_id`` and ``twin_id`` columns; T6 compares the episode ids of the items. Duplicates are
    ignored. Passed iff F1 >= ``pass_f1``; an empty answer on a non-empty gold scores 0.
    """
    del params
    returned = set(answer.all_pairs if pairs else answer.item_ids)
    wanted = set(_strings(gold.get("items"), "items"))
    precision, recall, f1 = _f1(returned, wanted)
    return ScoreResult(
        score=f1,
        passed=f1 >= _number_option(options, "pass_f1"),
        diagnostics={
            "returned": len(returned),
            "gold_size": len(wanted),
            "hits": len(returned & wanted),
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "pairs_from_items": len(set(answer.item_pairs)),
            "pairs_from_table": len(set(answer.table_pairs)),
        },
    )


# ------------------------------------------------------------------------------------ T5
def constraint_sat(
    answer: Answer,
    gold: Mapping[str, object],
    params: Mapping[str, JsonValue],
    options: Mapping[str, JsonValue],
    *,
    duplicates_violate_unique: bool = True,
) -> ScoreResult:
    """T5: a verifier over the answer's episode ids (many sets satisfy it).

    Constraints, in the order of the gold verifier: ``unique_ids``, ``all_in_pool``,
    ``total_exact`` (exactly ``total`` distinct ids), ``family_cap`` (at most ``max_per_family`` per
    variation family; episodes without a family are free) and one ``cell:<value|...>`` per required
    cell (at least ``per_cell_min`` selected episodes in it). Score = satisfied / total
    constraints; passed iff all are. The names are checked against the gold's own list (fail
    closed). See the module docstring for the duplicate rule: ``unique_ids`` reads the raw list
    when ``duplicates_violate_unique`` (default), else it is true by construction.
    """
    del params, options
    verifier = _gold_mapping(gold, "verifier")
    pool_rows = verifier.get("pool")
    cells = verifier.get("cells")
    required = verifier.get("required_cells")
    names = verifier.get("constraints")
    if not (
        isinstance(pool_rows, list)
        and isinstance(cells, list)
        and isinstance(required, list)
        and isinstance(names, list)
    ):
        raise ScorerGoldError("gold: verifier needs pool, cells, required_cells and constraints")
    total = _gold_int(verifier, "total")
    cap = _gold_int(verifier, "max_per_family")
    minimum = _gold_int(verifier, "per_cell_min")
    pool: dict[str, tuple[str | None, int]] = {}
    for entry in cast("list[object]", pool_rows):
        if not (isinstance(entry, list) and len(cast("list[object]", entry)) == 3):
            raise ScorerGoldError("gold: a pool entry must be [episode_id, family_id, cell_index]")
        episode, family, cell_index = cast("list[object]", entry)
        if not isinstance(episode, str) or not isinstance(cell_index, int):
            raise ScorerGoldError("gold: a pool entry is malformed")
        pool[episode] = (family if isinstance(family, str) else None, cell_index)
    raw = list(answer.item_ids)
    distinct = set(raw)
    constraints: dict[str, bool] = {
        "unique_ids": (len(distinct) == len(raw)) if duplicates_violate_unique else True,
        "all_in_pool": all(i in pool for i in distinct),
        "total_exact": len(distinct) == total,
    }
    per_family: dict[str, int] = {}
    per_cell: dict[int, int] = {}
    for episode in distinct:
        entry = pool.get(episode)
        if entry is None:
            continue
        if entry[0] is not None:
            per_family[entry[0]] = per_family.get(entry[0], 0) + 1
        per_cell[entry[1]] = per_cell.get(entry[1], 0) + 1
    constraints["family_cap"] = all(n <= cap for n in per_family.values())
    cell_index = {tuple(_strings(c, "cell")): i for i, c in enumerate(cast("list[object]", cells))}
    for entry in cast("list[object]", required):
        cell = tuple(_strings(entry, "required cell"))
        if cell not in cell_index:
            raise ScorerGoldError("gold: a required cell is not in the cell list")
        constraints["cell:" + "|".join(cell)] = per_cell.get(cell_index[cell], 0) >= minimum
    if list(constraints) != names:
        raise ScorerGoldError("gold: the constraint list differs from the verifier")
    satisfied = sum(constraints.values())
    violated = [name for name, ok in constraints.items() if not ok]
    return ScoreResult(
        score=satisfied / len(constraints),
        passed=satisfied == len(constraints),
        diagnostics={
            "constraints": len(constraints),
            "satisfied": satisfied,
            "violations": cast("list[JsonValue]", violated),
            "returned_ids": len(raw),
            "distinct_ids": len(distinct),
            "duplicate_ids": len(raw) - len(distinct),
            "outside_pool": sum(1 for i in distinct if i not in pool),
            "duplicates_violate_unique": duplicates_violate_unique,
        },
    )


def _gold_int(mapping: Mapping[str, object], key: str) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScorerGoldError(f"gold: {key} must be an integer")
    return value


# ------------------------------------------------------------------------------------ T7
def cell_set_equal(
    answer: Answer,
    gold: Mapping[str, object],
    params: Mapping[str, JsonValue],
    options: Mapping[str, JsonValue],
) -> ScoreResult:
    """T7: the set of key cells of the table equals the gold set exactly AND the run ended with the
    required termination (``objective_satisfied``). Extra columns are ignored; rows without the key
    columns are not cells. The Jaccard index and the search caveat are reported, not scored."""
    del options
    keys = _params_list(params, "keys")
    got: set[tuple[str, ...]] = set()
    for row in answer.rows:
        key = _text_key(row, keys)
        if key is not None:
            got.add(key)
    wanted_rows = gold.get("cells")
    if not isinstance(wanted_rows, list):
        raise ScorerGoldError("gold: cells must be a list")
    wanted = {tuple(_strings(c, "cell")) for c in cast("list[object]", wanted_rows)}
    required = gold.get("required_termination_reason")
    if not isinstance(required, str):
        raise ScorerGoldError("gold: required_termination_reason must be a string")
    union = got | wanted
    equal = got == wanted
    terminated = answer.termination_reason == required
    passed = equal and terminated
    return ScoreResult(
        score=1.0 if passed else 0.0,
        passed=passed,
        diagnostics={
            "set_equal": equal,
            "termination_ok": terminated,
            "jaccard": round(len(got & wanted) / len(union), 6) if union else 1.0,
            "cells_returned": len(got),
            "cells_gold": len(wanted),
            "search_caveat": "non_exhaustive_search" in answer.caveat_codes,
        },
    )


# ------------------------------------------------------------------------------------ T8
def empty_ok(
    answer: Answer,
    gold: Mapping[str, object],
    params: Mapping[str, JsonValue],
    options: Mapping[str, JsonValue],
) -> ScoreResult:
    """T8: no items, no table rows, a stated reason and a run that ended by its own return.

    The reason is an own ``unresolved`` entry or ``termination_reason == no_results``
    (``must_state_unresolved_or_no_results`` of the gold; true for every frozen T8). A run that the
    runtime ended (``error``, ``budget_exhausted``, ``stopped``) or that fell back to B1 does not
    pass even when it is empty: it did not answer. Only the final answer counts, so a relaxed
    retry that ends with an item or a row is not rewarded.
    """
    del params, options
    clean = not answer.item_ids and not answer.rows
    must_state = gold.get("must_state_unresolved_or_no_results", True)
    states = bool(answer.own_unresolved) or answer.termination_reason == "no_results"
    reason_ok = states or must_state is False
    returned = answer.ended_by_return
    passed = clean and reason_ok and returned
    return ScoreResult(
        score=1.0 if passed else 0.0,
        passed=passed,
        diagnostics={
            "no_items": not answer.item_ids,
            "no_rows": not answer.rows,
            "invented_items": len(answer.item_ids),
            "invented_rows": len(answer.rows),
            "states_why": states,
            "ended_by_return": returned,
        },
    )


# ------------------------------------------------------------------------------------ dispatch
def score_answer(
    task: FrozenTask,
    gold: Mapping[str, object],
    answer: Answer,
    *,
    duplicates_violate_unique: bool = True,
) -> ScoreResult:
    """Score ``answer`` of ``task`` against ``gold`` (the ``gold`` object of a gold record)."""
    scorer_id = task.scorer_id
    expected = SCORER_FOR_CLASS.get(task.task_class)
    if expected is None or scorer_id != expected:
        raise ScorerConfigError(
            f"task {task.task_id}: class {task.task_class} is scored by {expected}, not {scorer_id}"
        )
    options = resolve_options(scorer_id, task.scorer_options)
    params = task.record.params
    if scorer_id == "recall_precision":
        return recall_precision(answer, gold, params, options)
    if scorer_id == "exact_value":
        return exact_value(answer, gold, params, options)
    if scorer_id == "table_equal":
        return table_equal(answer, gold, params, options)
    if scorer_id == "set_f1":
        return set_f1(answer, gold, params, options, pairs=task.task_class == "T4")
    if scorer_id == "constraint_sat":
        return constraint_sat(
            answer, gold, params, options, duplicates_violate_unique=duplicates_violate_unique
        )
    if scorer_id == "cell_set_equal":
        return cell_set_equal(answer, gold, params, options)
    return empty_ok(answer, gold, params, options)


def score_task(
    task: FrozenTask,
    gold: Mapping[str, object],
    result: PolicyResult | None,
    *,
    duplicates_violate_unique: bool = True,
) -> ScoreResult:
    """Score a stored result (``None``: the task has no result and scores 0)."""
    return score_answer(
        task, gold, extract_answer(result), duplicates_violate_unique=duplicates_violate_unique
    )
