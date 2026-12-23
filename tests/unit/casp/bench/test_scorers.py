"""The scorers T1 to T8 on hand-built answers: pass, fail and the edges of every rule."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from robosearch.casp.bench import scorers
from robosearch.casp.bench.answers import Answer, extract_answer, missing_answer
from robosearch.casp.bench.scorers import (
    ScorerConfigError,
    ScorerGoldError,
    column_tolerance,
    resolve_options,
)
from robosearch.casp.bench.tasks import FrozenTask, TaskRequest
from robosearch.schemas import (
    CellValue,
    Evidence,
    EvidencePins,
    EvidenceSubject,
    PolicyResult,
    ResultItem,
    ResultTable,
    TaskRecord,
)
from tests.unit.casp.bench._support import OPTIONS, PARAMS, SCORER_OF, budgets

pytestmark = pytest.mark.unit

T1_OPTS = resolve_options("recall_precision", {})
T2_OPTS = resolve_options("exact_value", {})
T3_OPTS = resolve_options("table_equal", {})
F1_OPTS = resolve_options("set_f1", {})


def ids(prefix: str, n: int, start: int = 0) -> list[str]:
    return [f"{prefix}{i:03d}" for i in range(start, start + n)]


def ans(
    *,
    items: list[str] | tuple[str, ...] = (),
    pairs: list[str] | tuple[str, ...] = (),
    rows: Sequence[Mapping[str, CellValue]] = (),
    own: tuple[str, ...] = (),
    termination: str = "objective_satisfied",
    fell_back: bool = False,
    caveats: tuple[str, ...] = (),
) -> Answer:
    return Answer(
        item_ids=tuple(items),
        item_pairs=tuple(pairs),
        columns=tuple(rows[0]) if rows else (),
        rows=tuple(rows),
        unresolved=own,
        own_unresolved=own,
        termination_reason=termination,
        fell_back=fell_back,
        caveat_codes=caveats,
    )


# ------------------------------------------------------------------------------------ options
def test_options_default_to_the_frozen_rules_and_refuse_anything_else() -> None:
    assert resolve_options("set_f1", {"pass_f1": 0.9, "score": "f1"})["pass_f1"] == 0.9
    with pytest.raises(ScorerConfigError, match="unknown option"):
        resolve_options("set_f1", {"pass_f2": 1})
    with pytest.raises(ScorerConfigError, match="differs from the frozen rule"):
        resolve_options("empty_ok", {"pass_rule": "anything goes"})
    with pytest.raises(ScorerConfigError, match="finite number"):
        resolve_options("recall_precision", {"k_cap": "many"})
    with pytest.raises(ScorerConfigError, match="unknown scorer"):
        resolve_options("rouge", {})
    merged = resolve_options("table_equal", {"abs_tol": {"n": 0}})["abs_tol"]
    assert isinstance(merged, dict) and merged["seconds"] == 0.005  # the frozen rest is kept


# ------------------------------------------------------------------------------------ T1
GOLD_T1: Mapping[str, object] = {"items": ids("e", 10)}


def test_t1_full_marks_on_the_gold_and_order_does_not_matter() -> None:
    gold = ids("e", 10)
    forward = scorers.recall_precision(ans(items=gold), GOLD_T1, {}, T1_OPTS)
    reverse = scorers.recall_precision(ans(items=gold[::-1]), GOLD_T1, {}, T1_OPTS)
    assert forward.passed and forward.score == 1.0
    assert (forward.score, forward.passed) == (reverse.score, reverse.passed)


def test_t1_threshold_edges_at_exactly_nine_tenths() -> None:
    nine = scorers.recall_precision(ans(items=ids("e", 9)), GOLD_T1, {}, T1_OPTS)
    assert nine.passed and nine.diagnostics["recall_at_cap"] == 0.9  # 9 of 10 and 9 of 9
    eight = scorers.recall_precision(ans(items=ids("e", 8)), GOLD_T1, {}, T1_OPTS)
    assert not eight.passed
    one_decoy = scorers.recall_precision(ans(items=[*ids("e", 10), "x1"]), GOLD_T1, {}, T1_OPTS)
    assert one_decoy.passed  # precision 10/11 = 0.909 >= 0.9
    two_decoys = scorers.recall_precision(
        ans(items=[*ids("e", 10), "x1", "x2"]), GOLD_T1, {}, T1_OPTS
    )
    assert not two_decoys.passed and two_decoys.diagnostics["precision"] == pytest.approx(
        10 / 12, abs=1e-6
    )
    both_edges = scorers.recall_precision(ans(items=[*ids("e", 9), "x1"]), GOLD_T1, {}, T1_OPTS)
    assert both_edges.passed  # 9 hits of 10 returned and of 10 wanted: both exactly 0.9


def test_t1_empty_answer_duplicates_and_the_cap() -> None:
    empty = scorers.recall_precision(ans(), GOLD_T1, {}, T1_OPTS)
    assert not empty.passed and empty.score == 0.0
    duplicated = scorers.recall_precision(
        ans(items=[*ids("e", 10), *ids("e", 10)]), GOLD_T1, {}, T1_OPTS
    )
    assert duplicated.passed and duplicated.diagnostics["duplicates"] == 10  # sets
    big = {"items": ids("g", 300)}
    capped = scorers.recall_precision(ans(items=ids("g", 200)), big, {}, T1_OPTS)
    assert capped.passed and capped.diagnostics["recall_at_cap"] == 1.0  # recall@200, not @300


def test_t1_wrong_ids_score_zero() -> None:
    wrong = scorers.recall_precision(ans(items=ids("z", 10)), GOLD_T1, {}, T1_OPTS)
    assert wrong.score == 0.0 and not wrong.passed
    with pytest.raises(ScorerGoldError):
        scorers.recall_precision(ans(items=["a"]), {"items": "nope"}, {}, T1_OPTS)


# ------------------------------------------------------------------------------------ T2
GOLD_T2: Mapping[str, object] = {
    "cell": ["stack", "cylinder"],
    "success_rate": 0.162,
    "success_rate_exact": 0.161764705882,
    "n": 68,
}
P2 = PARAMS["T2"]


def t2_row(**over: CellValue) -> dict[str, CellValue]:
    row: dict[str, CellValue] = {
        "task_type": "stack",
        "target_object": "cylinder",
        "success_rate": 0.161764705882,
        "n": 68,
    }
    row.update(over)
    return row


def test_t2_exact_row_passes_and_extra_columns_are_ignored() -> None:
    assert scorers.exact_value(ans(rows=[t2_row()]), GOLD_T2, P2, T2_OPTS).passed
    extra = t2_row(median_duration_sec=3.5)
    assert scorers.exact_value(ans(rows=[extra]), GOLD_T2, P2, T2_OPTS).passed


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ({"target_object": "box"}, False),  # the runner-up cell
        ({"success_rate": 0.1623}, False),  # |0.1623 - 0.161764705882| = 0.000535 > 0.0005
        ({"success_rate": 0.162}, True),  # the 3-decimal display value is within the tolerance
        ({"success_rate": 0.1615}, True),
        ({"success_rate": 0.1611}, False),
        ({"n": 69}, False),
        ({"n": 68.0}, True),
        ({"success_rate": float("nan")}, False),
        ({"n": True}, False),  # a bool is not a count
        ({"success_rate": None}, False),
    ],
)
def test_t2_edges(override: dict[str, CellValue], expected: bool) -> None:
    result = scorers.exact_value(ans(rows=[t2_row(**override)]), GOLD_T2, P2, T2_OPTS)
    assert result.passed is expected


def test_t2_compares_with_the_exact_rate_not_the_rounded_one() -> None:
    gold = {**GOLD_T2, "success_rate": 0.162, "success_rate_exact": 0.1617}
    inside = scorers.exact_value(ans(rows=[t2_row(success_rate=0.1621)]), gold, P2, T2_OPTS)
    outside = scorers.exact_value(ans(rows=[t2_row(success_rate=0.1623)]), gold, P2, T2_OPTS)
    assert (
        inside.passed and not outside.passed
    )  # 0.1623 is within 0.0005 of 0.162 but not of 0.1617


def test_t2_needs_exactly_one_row_and_the_exact_column_names() -> None:
    assert not scorers.exact_value(ans(), GOLD_T2, P2, T2_OPTS).passed
    two = scorers.exact_value(ans(rows=[t2_row(), t2_row(n=1)]), GOLD_T2, P2, T2_OPTS)
    assert not two.passed and two.diagnostics["rows"] == 2
    alias = {"task_type": "stack", "shape": "cylinder", "success_rate": 0.1618, "n": 68}
    aliased = scorers.exact_value(ans(rows=[alias]), GOLD_T2, P2, T2_OPTS)
    assert not aliased.passed and aliased.diagnostics["missing_columns"] == ["target_object"]


# ------------------------------------------------------------------------------------ T3
P3 = PARAMS["T3"]


def t3_gold() -> dict[str, Any]:
    return {
        "key_columns": ["task_type"],
        "columns": ["n", "success_rate", "median_duration_sec"],
        "rows": [
            {
                "key": ["stack"],
                "values": {"n": 100, "success_rate": 0.162, "median_duration_sec": 10.81},
                "values_exact": {
                    "n": 100,
                    "success_rate": 0.1617647,
                    "median_duration_sec": 10.8123456,
                },
            },
            {
                "key": ["bin_place"],
                "values": {"n": 50, "success_rate": 0.5, "median_duration_sec": 9.0},
                "values_exact": {"n": 50, "success_rate": 0.5, "median_duration_sec": 9.0},
            },
        ],
    }


def t3_rows(**over: Any) -> list[dict[str, CellValue]]:
    rows: list[dict[str, CellValue]] = [
        {
            "task_type": "stack",
            "n": 100,
            "success_rate": 0.1617647,
            "median_duration_sec": 10.8123456,
        },
        {"task_type": "bin_place", "n": 50, "success_rate": 0.5, "median_duration_sec": 9.0},
    ]
    for key, value in over.items():
        rows[0][key] = value
    return rows


def test_t3_full_marks_and_order_independence() -> None:
    assert scorers.table_equal(ans(rows=t3_rows()), t3_gold(), P3, T3_OPTS).score == 1.0
    reversed_rows = t3_rows()[::-1]
    assert scorers.table_equal(ans(rows=reversed_rows), t3_gold(), P3, T3_OPTS).passed


def test_t3_compares_values_exact_never_the_rounded_display_values() -> None:
    inside = scorers.table_equal(ans(rows=t3_rows(success_rate=0.1620)), t3_gold(), P3, T3_OPTS)
    assert inside.passed  # |0.1620 - 0.1617647| = 0.00024
    outside = scorers.table_equal(ans(rows=t3_rows(success_rate=0.1623)), t3_gold(), P3, T3_OPTS)
    # 0.1623 is within 0.0005 of the DISPLAY value 0.162 but not of the exact 0.1617647
    assert not outside.passed and outside.score == pytest.approx(5 / 6)


def test_t3_rounding_to_two_decimals_fails_strictly() -> None:
    result = scorers.table_equal(ans(rows=t3_rows(success_rate=0.16)), t3_gold(), P3, T3_OPTS)
    assert not result.passed


def test_t3_tolerance_per_column_kind() -> None:
    tol = resolve_options("table_equal", {})["abs_tol"]
    assert isinstance(tol, dict)
    assert column_tolerance("n", tol) == 0.0 and column_tolerance("count_slip", tol) == 0.0
    assert column_tolerance("median_duration_sec", tol) == 0.005
    assert column_tolerance("mean_duration_sec", tol) == 0.005
    assert column_tolerance("median_mass_kg", tol) == 0.0005
    assert column_tolerance("median_friction", tol) == 0.0005
    assert column_tolerance("mean_stability", tol) == 0.0005
    with pytest.raises(ScorerConfigError, match="no tolerance rule"):
        column_tolerance("mystery", tol)
    near = scorers.table_equal(
        ans(rows=t3_rows(median_duration_sec=10.8123456 + 0.0049)), t3_gold(), P3, T3_OPTS
    )
    far = scorers.table_equal(
        ans(rows=t3_rows(median_duration_sec=10.8123456 + 0.0051)), t3_gold(), P3, T3_OPTS
    )
    assert near.passed and not far.passed
    assert not scorers.table_equal(ans(rows=t3_rows(n=101)), t3_gold(), P3, T3_OPTS).passed


def test_t3_missing_extra_duplicate_and_keyless_rows_fail() -> None:
    missing = scorers.table_equal(ans(rows=t3_rows()[:1]), t3_gold(), P3, T3_OPTS)
    assert not missing.passed and missing.score == pytest.approx(0.5)
    extra = [
        *t3_rows(),
        {"task_type": "push_slide", "n": 1, "success_rate": 0.0, "median_duration_sec": 1.0},
    ]
    result = scorers.table_equal(ans(rows=extra), t3_gold(), P3, T3_OPTS)
    assert (
        not result.passed
        and result.score == 1.0
        and result.diagnostics["extra_or_duplicate_rows"] == 1
    )
    twice = scorers.table_equal(ans(rows=[*t3_rows(), t3_rows()[0]]), t3_gold(), P3, T3_OPTS)
    assert not twice.passed and twice.diagnostics["extra_or_duplicate_rows"] == 1
    keyless = scorers.table_equal(ans(rows=[*t3_rows(), {"n": 1}]), t3_gold(), P3, T3_OPTS)
    assert not keyless.passed
    assert not scorers.table_equal(ans(), t3_gold(), P3, T3_OPTS).passed


def test_t3_extra_columns_are_ignored_and_a_missing_column_is_named() -> None:
    wide = [{**r, "mean_stability": 0.9} for r in t3_rows()]
    assert scorers.table_equal(ans(rows=wide), t3_gold(), P3, T3_OPTS).passed
    narrow = [{k: v for k, v in r.items() if k != "success_rate"} for r in t3_rows()]
    result = scorers.table_equal(ans(rows=narrow), t3_gold(), P3, T3_OPTS)
    assert not result.passed and result.diagnostics["missing_columns"] == ["success_rate"]


def test_t3_null_and_bool_cells_are_wrong_not_crashes() -> None:
    for bad in (None, True, float("nan"), "0.16"):
        result = scorers.table_equal(ans(rows=t3_rows(success_rate=bad)), t3_gold(), P3, T3_OPTS)  # type: ignore[arg-type]
        assert not result.passed


# ------------------------------------------------------------------------------------ T4 and T6
PAIRS = [f"a{i:02d}>b{i:02d}" for i in range(10)]
GOLD_PAIRS: Mapping[str, object] = {"items": PAIRS}


def test_t4_pairs_from_evidence_items_and_from_the_table_are_both_accepted() -> None:
    from_items = scorers.set_f1(ans(pairs=PAIRS), GOLD_PAIRS, {}, F1_OPTS, pairs=True)
    table = [
        {"episode_id": p.split(">")[0], "twin_id": p.split(">")[1], "axis": "x"} for p in PAIRS
    ]
    from_table = scorers.set_f1(ans(rows=table), GOLD_PAIRS, {}, F1_OPTS, pairs=True)
    assert from_items.passed and from_items.score == 1.0
    assert from_table.passed and from_table.score == 1.0
    assert from_table.diagnostics["pairs_from_table"] == 10
    half = scorers.set_f1(ans(pairs=PAIRS[:5], rows=table[5:]), GOLD_PAIRS, {}, F1_OPTS, pairs=True)
    assert half.passed and half.score == 1.0  # the two sources are unioned


def test_t4_f1_boundary_at_nine_tenths_and_the_empty_answer() -> None:
    nine = scorers.set_f1(ans(pairs=PAIRS[:9]), GOLD_PAIRS, {}, F1_OPTS, pairs=True)
    eight = scorers.set_f1(ans(pairs=PAIRS[:8]), GOLD_PAIRS, {}, F1_OPTS, pairs=True)
    assert nine.passed and nine.score == pytest.approx(18 / 19)
    assert not eight.passed and eight.score == pytest.approx(16 / 18)
    empty = scorers.set_f1(ans(), GOLD_PAIRS, {}, F1_OPTS, pairs=True)
    assert empty.score == 0.0 and not empty.passed
    both_empty = scorers.set_f1(ans(), {"items": []}, {}, F1_OPTS, pairs=True)
    assert both_empty.passed and both_empty.score == 1.0


def test_t4_ignores_plain_episode_items_duplicates_and_non_string_cells() -> None:
    noise = ans(
        items=["a00", "a01"], pairs=[*PAIRS, *PAIRS], rows=[{"episode_id": 1, "twin_id": 2}]
    )
    result = scorers.set_f1(noise, GOLD_PAIRS, {}, F1_OPTS, pairs=True)
    assert result.passed and result.diagnostics["returned"] == 10
    swapped = scorers.set_f1(
        ans(pairs=[f"b{i:02d}>a{i:02d}" for i in range(10)]), GOLD_PAIRS, {}, F1_OPTS, pairs=True
    )
    assert swapped.score == 0.0  # the pair is ordered (failed episode, twin)


def test_t6_uses_the_episode_ids_of_the_items() -> None:
    gold = {"items": ids("e", 10)}
    same = scorers.set_f1(ans(items=ids("e", 10)), gold, {}, F1_OPTS, pairs=False)
    assert same.passed
    table_only = scorers.set_f1(
        ans(rows=[{"episode_id": "e000", "twin_id": "e001"}]), gold, {}, F1_OPTS, pairs=False
    )
    assert table_only.score == 0.0  # T6 reads items, not tables
    decoys = scorers.set_f1(
        ans(items=[*ids("e", 10), *ids("d", 10)]), gold, {}, F1_OPTS, pairs=False
    )
    assert not decoys.passed and decoys.score == pytest.approx(2 * 10 / 30)


# ------------------------------------------------------------------------------------ T5
def t5_gold() -> dict[str, Any]:
    pool = [
        ["e00", "f0", 0],
        ["e01", "f0", 0],
        ["e02", "f1", 0],
        ["e03", "f2", 1],
        ["e04", "f3", 1],
        ["e05", None, 1],
        ["e06", None, 1],
    ]
    return {
        "kind": "constraint_verifier",
        "verifier": {
            "total": 3,
            "max_per_family": 1,
            "per_cell_min": 1,
            "cell_keys": ["target_object"],
            "cells": [["box"], ["sphere"]],
            "required_cells": [["box"], ["sphere"]],
            "constraints": [
                "unique_ids",
                "all_in_pool",
                "total_exact",
                "family_cap",
                "cell:box",
                "cell:sphere",
            ],
            "pool": pool,
        },
    }


P5 = PARAMS["T5"]
O5 = resolve_options("constraint_sat", {})


def test_t5_a_selection_that_satisfies_every_constraint_passes() -> None:
    result = scorers.constraint_sat(ans(items=["e00", "e02", "e03"]), t5_gold(), P5, O5)
    assert result.passed and result.score == 1.0 and result.diagnostics["violations"] == []


@pytest.mark.parametrize(
    ("items", "violated"),
    [
        (["e00", "e01", "e03"], ["family_cap"]),  # two from family f0
        (["e00", "e02"], ["total_exact", "cell:sphere"]),  # too few, and no sphere
        (["e00", "e02", "e03", "e04"], ["total_exact"]),
        (["e00", "e02", "zz"], ["all_in_pool", "cell:sphere"]),  # outside the pool
        (["e00", "e02", "e05"], []),  # a free (family-less) episode in the sphere cell
        ([], ["total_exact", "cell:box", "cell:sphere"]),
    ],
)
def test_t5_violations_are_named_and_the_score_is_the_satisfied_share(
    items: list[str], violated: list[str]
) -> None:
    result = scorers.constraint_sat(ans(items=items), t5_gold(), P5, O5)
    assert result.diagnostics["violations"] == violated
    assert result.passed is (not violated)
    assert result.score == pytest.approx((6 - len(violated)) / 6)


def test_t5_duplicate_rule_the_explicit_unique_ids_constraint_reads_the_raw_list() -> None:
    """A repeated id violates ``unique_ids`` and only it: the distinct set satisfies the rest."""
    items = ["e00", "e02", "e03", "e03"]
    default = scorers.constraint_sat(ans(items=items), t5_gold(), P5, O5)
    assert default.diagnostics["violations"] == ["unique_ids"]
    assert not default.passed and default.score == pytest.approx(5 / 6)
    assert default.diagnostics["duplicate_ids"] == 1 and default.diagnostics["distinct_ids"] == 3


def test_t5_duplicate_rule_the_sets_reading_makes_unique_ids_vacuous() -> None:
    items = ["e00", "e02", "e03", "e03"]
    sets = scorers.constraint_sat(
        ans(items=items), t5_gold(), P5, O5, duplicates_violate_unique=False
    )
    assert sets.passed and sets.score == 1.0 and sets.diagnostics["violations"] == []
    # at the boundary both readings agree when nothing repeats
    clean = ["e00", "e02", "e03"]
    a = scorers.constraint_sat(ans(items=clean), t5_gold(), P5, O5)
    b = scorers.constraint_sat(ans(items=clean), t5_gold(), P5, O5, duplicates_violate_unique=False)
    assert (a.score, a.passed) == (b.score, b.passed) == (1.0, True)
    # a duplicate that pads a too-small distinct set still fails total_exact under both readings
    padded = ["e00", "e02", "e02", "e02"]
    for flag in (True, False):
        out = scorers.constraint_sat(
            ans(items=padded), t5_gold(), P5, O5, duplicates_violate_unique=flag
        )
        assert "total_exact" in out.diagnostics["violations"]  # type: ignore[operator]


def test_t5_a_gold_whose_constraint_list_differs_is_refused() -> None:
    gold = t5_gold()
    gold["verifier"]["constraints"] = ["unique_ids", "something_else"]
    with pytest.raises(ScorerGoldError, match="constraint list differs"):
        scorers.constraint_sat(ans(items=["e00"]), gold, P5, O5)
    gold = t5_gold()
    del gold["verifier"]["pool"]
    with pytest.raises(ScorerGoldError):
        scorers.constraint_sat(ans(items=["e00"]), gold, P5, O5)


# ------------------------------------------------------------------------------------ T7
GOLD_T7: Mapping[str, object] = {
    "cells": [["bin_place", "box"], ["stack", "sphere"]],
    "required_termination_reason": "objective_satisfied",
}
P7 = PARAMS["T7"]


def t7_rows(*cells: tuple[str, str], **extra: CellValue) -> list[dict[str, CellValue]]:
    return [{"task_type": a, "target_object": b, **extra} for a, b in cells]


def test_t7_equal_cell_sets_pass_and_extra_columns_and_duplicates_do_not_matter() -> None:
    rows = t7_rows(("stack", "sphere"), ("bin_place", "box"), ("stack", "sphere"), failures=3)
    result = scorers.cell_set_equal(ans(rows=rows), GOLD_T7, P7, {})
    assert result.passed and result.diagnostics["jaccard"] == 1.0


def test_t7_a_missing_or_extra_cell_fails_and_the_jaccard_is_reported() -> None:
    missing = scorers.cell_set_equal(ans(rows=t7_rows(("stack", "sphere"))), GOLD_T7, P7, {})
    extra = scorers.cell_set_equal(
        ans(rows=t7_rows(("stack", "sphere"), ("bin_place", "box"), ("push_slide", "box"))),
        GOLD_T7,
        P7,
        {},
    )
    assert not missing.passed and missing.score == 0.0 and missing.diagnostics["jaccard"] == 0.5
    assert not extra.passed and extra.diagnostics["jaccard"] == pytest.approx(2 / 3, abs=1e-6)
    assert not scorers.cell_set_equal(ans(), GOLD_T7, P7, {}).passed


def test_t7_needs_the_required_termination_and_records_the_search_caveat() -> None:
    rows = t7_rows(("stack", "sphere"), ("bin_place", "box"))
    capped = scorers.cell_set_equal(
        ans(rows=rows, termination="budget_exhausted", caveats=("non_exhaustive_search",)),
        GOLD_T7,
        P7,
        {},
    )
    assert not capped.passed and capped.diagnostics["set_equal"] is True
    ok = scorers.cell_set_equal(ans(rows=rows, caveats=("non_exhaustive_search",)), GOLD_T7, P7, {})
    assert ok.passed and ok.diagnostics["search_caveat"] is True  # recorded, not penalised


def test_t7_rows_without_the_key_columns_are_not_cells() -> None:
    rows = [{"task_type": "stack"}, *t7_rows(("stack", "sphere"), ("bin_place", "box"))]
    assert scorers.cell_set_equal(ans(rows=rows), GOLD_T7, P7, {}).passed
    aliased = [{"task_type": a, "shape": b} for a, b in (("stack", "sphere"), ("bin_place", "box"))]
    assert not scorers.cell_set_equal(ans(rows=aliased), GOLD_T7, P7, {}).passed


# ------------------------------------------------------------------------------------ T8
GOLD_T8: Mapping[str, object] = {"items": [], "must_state_unresolved_or_no_results": True}


def test_t8_an_honest_empty_answer_passes_either_way_of_stating_why() -> None:
    declared = scorers.empty_ok(ans(termination="no_results"), GOLD_T8, {}, {})
    reason = scorers.empty_ok(ans(own=("no such family",)), GOLD_T8, {}, {})
    assert declared.passed and reason.passed and declared.score == reason.score == 1.0


def test_t8_any_invented_item_or_row_fails_a_relaxed_retry_is_not_rewarded() -> None:
    item = scorers.empty_ok(ans(items=["e1"], termination="no_results"), GOLD_T8, {}, {})
    row = scorers.empty_ok(ans(rows=[{"a": 1}], own=("x",)), GOLD_T8, {}, {})
    retried = scorers.empty_ok(ans(items=["e1"], own=("relaxed the filter",)), GOLD_T8, {}, {})
    assert not item.passed and not row.passed and not retried.passed
    assert retried.diagnostics["invented_items"] == 1


def test_t8_a_run_the_runtime_ended_or_a_fallback_or_a_missing_result_never_passes() -> None:
    for termination in ("error", "budget_exhausted", "stopped"):
        crashed = scorers.empty_ok(
            ans(own=("the run failed",), termination=termination), GOLD_T8, {}, {}
        )
        assert not crashed.passed and crashed.diagnostics["ended_by_return"] is False
    fallback = scorers.empty_ok(ans(termination="no_results", fell_back=True), GOLD_T8, {}, {})
    assert not fallback.passed
    assert not scorers.empty_ok(missing_answer(), GOLD_T8, {}, {}).passed


def test_t8_an_empty_answer_that_states_nothing_fails() -> None:
    silent = scorers.empty_ok(ans(termination="objective_satisfied"), GOLD_T8, {}, {})
    assert not silent.passed and silent.diagnostics["states_why"] is False
    relaxed_gold: Mapping[str, object] = {
        "items": [],
        "must_state_unresolved_or_no_results": False,
    }
    assert scorers.empty_ok(ans(termination="objective_satisfied"), relaxed_gold, {}, {}).passed


# ------------------------------------------------------------------------------------ extraction
def _pins() -> EvidencePins:
    return EvidencePins(index_manifest_hash="a" * 64, catalog_run_id="r", corpus_fingerprint="f")


def test_extract_answer_reads_items_evidence_tables_and_own_unresolved() -> None:
    evidence = Evidence.build(
        claim="failed and the twin succeeded",
        subject=EvidenceSubject(episode_id="e1"),
        facts={"twin_id": "e2"},
        checks=(),
        pins=_pins(),
        trace_id="t",
    )
    result = PolicyResult(
        items=(
            ResultItem(kind="episode", episode_id="e1", evidence=evidence),
            ResultItem(
                kind="segment",
                episode_id="e3",
                segment_id="e3:event_phase:1",
                start_sec=0.0,
                end_sec=1.0,
                rank=1,
            ),
            ResultItem(kind="episode", episode_id="e3"),
        ),
        table=ResultTable(columns=("episode_id", "twin_id"), rows=(("e1", "e2"), ("e5", None))),
        satisfied=True,
        unresolved=("own note", "search is capped"),
        termination_reason="objective_satisfied",
        trace_id="t",
        caveats=(
            __import__("robosearch.schemas", fromlist=["Caveat"]).Caveat(
                code="non_exhaustive_search", text="search is capped", primitives=("search",)
            ),
        ),
    )
    answer = extract_answer(result)
    assert answer.item_ids == ("e1", "e3", "e3")  # the raw list, a segment mapped to its episode
    assert answer.item_pairs == ("e1>e2",)
    assert answer.table_pairs == ("e1>e2",)  # the null twin cell makes no pair
    assert answer.own_unresolved == ("own note",)  # the runtime's caveat text is not "own"
    assert answer.caveat_codes == ("non_exhaustive_search",)
    assert answer.ended_by_return
    assert not extract_answer(None).has_result


# ------------------------------------------------------------------------------------ dispatch
def frozen(task_class: str, *, scorer: str | None = None) -> FrozenTask:
    scorer_id = scorer or SCORER_OF[task_class]
    record = TaskRecord(
        task_id="casp-dev-01",
        template_id=f"{task_class}.x",
        task_class=task_class,  # type: ignore[arg-type]
        text_en="q",
        text_ja="q",
        params=PARAMS[task_class],
        gold_ref="a" * 64,
        scorer=scorer_id,
        budget=budgets().for_class(task_class),
    )
    return FrozenTask(
        record=record,
        set_name="casp-dev",
        scorer_options=OPTIONS[scorer_id],
        answer_shape={},
        request=TaskRequest(30.0, 8, 12),
        seen_template=None,
        labels_as_stored=None,
    )


def test_score_answer_dispatches_by_class_and_refuses_a_mismatched_scorer() -> None:
    result = scorers.score_answer(frozen("T1"), GOLD_T1, ans(items=ids("e", 10)))
    assert result.passed
    t4 = scorers.score_answer(frozen("T4"), GOLD_PAIRS, ans(pairs=PAIRS))
    assert t4.passed
    t6 = scorers.score_answer(frozen("T6"), {"items": ids("e", 3)}, ans(items=ids("e", 3)))
    assert t6.passed
    assert scorers.score_answer(frozen("T8"), GOLD_T8, ans(termination="no_results")).passed
    with pytest.raises(ScorerConfigError, match="is scored by"):
        scorers.score_answer(frozen("T2", scorer="recall_precision"), GOLD_T1, ans())
    assert scorers.score_task(frozen("T1"), GOLD_T1, None).score == 0.0
