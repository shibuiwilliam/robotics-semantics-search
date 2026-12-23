"""Full marks on the independent gold of casp-dev and casp-examples, zero on a seeded wrong answer.

Skipped when the frozen task sets and the gold are not on this machine. Only the free sets are
read (casp-dev and the six examples); the counted set casp-v1 is never opened by a test. The
perfect answer is built from the gold the way a policy would return it (a table with the key
columns named exactly as in ``params.keys``); the wrong answer is a plausible mistake per class.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

from robosearch.casp.bench.answers import Answer
from robosearch.casp.bench.gold import GoldReader
from robosearch.casp.bench.scorers import score_answer
from robosearch.casp.bench.tasks import FrozenTask, load_task_set
from tests.unit.casp.bench._support import REAL_P8, budgets

pytestmark = pytest.mark.unit

AVAILABLE = (
    (REAL_P8 / "tasks" / "manifest.json").is_file()
    and (REAL_P8 / "gold" / "manifest.json").is_file()
    and (REAL_P8 / "gold" / "gold-dev.jsonl").is_file()
)


def _answer(**kw: Any) -> Answer:
    rows = kw.pop("rows", ())
    return Answer(
        item_ids=tuple(kw.pop("items", ())),
        item_pairs=tuple(kw.pop("pairs", ())),
        columns=tuple(rows[0]) if rows else (),
        rows=tuple(rows),
        unresolved=tuple(kw.pop("own", ())),
        own_unresolved=tuple(kw.pop("own_unresolved", ())),
        termination_reason=kw.pop("termination", "objective_satisfied"),
    )


def perfect(task: FrozenTask, gold: dict[str, Any]) -> Answer:
    params = task.record.params
    cls = task.task_class
    if cls == "T1" or cls == "T6":
        return _answer(items=gold["items"])
    if cls == "T4":
        return _answer(pairs=gold["items"])
    if cls == "T2":
        keys = params["keys"]
        assert isinstance(keys, list)
        row = dict(zip(keys, gold["cell"], strict=True))
        row.update({"success_rate": gold["success_rate_exact"], "n": gold["n"]})
        return _answer(rows=[row])
    if cls == "T3":
        keys = params["keys"]
        assert isinstance(keys, list)
        return _answer(
            rows=[
                {**dict(zip(keys, r["key"], strict=True)), **r["values_exact"]}
                for r in gold["rows"]
            ]
        )
    if cls == "T5":
        return _answer(items=gold["certificate"]["selected_ids"])
    if cls == "T7":
        keys = params["keys"]
        assert isinstance(keys, list)
        return _answer(rows=[dict(zip(keys, c, strict=True)) for c in gold["cells"]])
    return _answer(own_unresolved=("nothing matches",), termination="no_results")


def wrong(task: FrozenTask, gold: dict[str, Any]) -> Answer:
    """A plausible mistake per class (never the empty answer, which is the easy case)."""
    params = task.record.params
    cls = task.task_class
    if cls in ("T1", "T6"):
        half = gold["items"][: max(1, len(gold["items"]) // 2)]
        return _answer(items=[*half, "01DECOY000000000000000000A", "01DECOY000000000000000000B"])
    if cls == "T4":
        return _answer(pairs=gold["items"][: len(gold["items"]) // 2])
    if cls == "T2":
        keys = params["keys"]
        assert isinstance(keys, list)
        runner = gold["runner_up"]
        row = dict(zip(keys, runner["cell"], strict=True))
        row.update({"success_rate": runner["success_rate_exact"], "n": runner["n"]})
        return _answer(rows=[row])
    if cls == "T3":
        keys = params["keys"]
        assert isinstance(keys, list)
        rows = [
            {**dict(zip(keys, r["key"], strict=True)), **r["values_exact"]} for r in gold["rows"]
        ]
        rows[0]["n"] = rows[0]["n"] + 1
        return _answer(rows=rows)
    if cls == "T5":
        return _answer(items=gold["certificate"]["selected_ids"][:-1])
    if cls == "T7":
        keys = params["keys"]
        assert isinstance(keys, list)
        return _answer(rows=[dict(zip(keys, c, strict=True)) for c in gold["cells"][:-1]])
    return _answer(items=["01DECOY000000000000000000A"], own_unresolved=("relaxed",))


@pytest.mark.skipif(
    not AVAILABLE, reason="the frozen P8 task sets and gold are not on this machine"
)
@pytest.mark.parametrize("set_name", ["casp-dev", "casp-examples"])
def test_full_marks_on_the_gold_and_zero_on_a_seeded_wrong_answer(
    set_name: str,
) -> None:
    loaded = load_task_set(set_name, REAL_P8, budgets())
    reader = GoldReader(REAL_P8 / "gold")
    classes: set[str] = set()
    for task in loaded.tasks:
        gold = dict(reader.record(task.record).gold)
        good = score_answer(task, gold, perfect(task, gold))
        bad = score_answer(task, gold, wrong(task, gold))
        assert good.passed and good.score == 1.0, (task.task_id, good)
        assert not bad.passed and bad.score < 1.0, (task.task_id, bad)
        classes.add(task.task_class)
    assert classes >= {"T2", "T3", "T4", "T5", "T6", "T7"}
    if set_name == "casp-dev":
        assert classes == {f"T{i}" for i in range(1, 9)}


@pytest.mark.skipif(
    not AVAILABLE, reason="the frozen P8 task sets and gold are not on this machine"
)
def test_the_rounded_three_decimal_gold_values_stay_inside_the_tolerance_of_the_exact_ones() -> (
    None
):
    """The display values of the gold are within the scorer tolerance of the exact values, so a
    policy that returns the exact aggregates and one that returns 3 decimals of a ratio agree."""
    loaded = load_task_set("casp-dev", REAL_P8, budgets())
    reader = GoldReader(REAL_P8 / "gold")
    for task in loaded.tasks:
        gold: dict[str, Any] = dict(reader.record(task.record).gold)
        if task.task_class == "T2":
            assert abs(gold["success_rate"] - gold["success_rate_exact"]) <= 0.0005
        if task.task_class == "T3":
            for row in cast("list[dict[str, Any]]", gold["rows"]):
                shown, exact = row["values"]["success_rate"], row["values_exact"]["success_rate"]
                assert abs(shown - exact) <= 0.0005
