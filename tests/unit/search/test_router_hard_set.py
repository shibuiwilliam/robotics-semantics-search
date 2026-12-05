"""Router regression set: the 119-query HARD set of the router bake-off (P2-S4, decision D-023).

``configs/search/hard_queries.yaml`` holds the queries with their expected plans (frozen before any
model or router ran on them; the sha256 of the frozen block is checked here) and the committed
per-query baseline. The metric is the bake-off's "exact-core plan match": hard filters (value
level), soft boosts (when the expectation lists them), and the event tokens and ``ordered`` flag
all match; a query with ``alts`` passes if any reading does.

* a query that passes must keep passing (floor);
* a known failure is an xfail-strict test: fixing it fails the run until its line is removed from
  the ``baseline.known_failures`` block of the YAML (the baseline can only improve);
* hallucinated filters / events (a filter on a field the expectation does not contain, an event
  token it does not contain) may not rise above the measured ceilings.

The scorer is a faithful port of ``data/reports/p2-s4/common.py`` (which is git-ignored data).

ADR-0021 D-11: the 10 queries that name a box, cube or cylinder expect, in addition, their
``mjcf_entities`` filter (the documented mechanical rule ``gold_support.P6_SHAPE_RULE``, applied
to every reading); the frozen block, its sha256, the floors and the ceilings are unchanged.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from robosearch.schemas.search import FILTERABLE_FIELDS, FilterKind, ParsedSearchPlan, RangeFilter
from robosearch.search.query_router import QueryRouter

from .gold_support import P6_SHAPE_RULE, load_gold, shape_entities

HARD_PATH = Path(__file__).resolve().parents[3] / "configs" / "search" / "hard_queries.yaml"
FROZEN_SHA256 = "7e1f686957769804c8f88dfdb7eb005df8d4c5f7ccfeba43e46a3282c1fef63d"
BEGIN = "#== ORIGINAL hard_set.yaml BEGIN (byte-exact) ==\n"
END = "#== ORIGINAL hard_set.yaml END ==\n"

# Measured with the router of P2-13r (hallucinated queries among 60 dev / 59 held-out); the rule
# router before this task had 6 and 4. Only a router improvement may lower these.
HALLU_CEILING = {"dev": 0, "heldout": 2}
# Pass-count floors of the P2-13r router (rules baseline before the task: 26 dev / 34 held-out).
PASS_FLOOR = {"dev": 58, "heldout": 48}

ALIASES = {
    "F": "params.surface_friction",
    "M": "params.object_mass_kg",
    "G": "params.gravity_mps2",
    "D": "params.disturbance_force_n",
    "ST": "params.physics_stability_score",
    "PF": "sensor_stats.peak_contact_force_n",
    "SV": "sensor_stats.peak_slip_velocity_mps",
    "ROBOT": "params.robot_model",
    "TASK": "params.task_type",
    "CTRL": "params.ctrl_mode",
    "OK": "params.task_success",
    "FAIL": "params.failure_mode",
}


# ------------------------------------------------------------------------------------ items
@dataclass(frozen=True)
class Item:
    field: str
    lo: float | None = None
    hi: float | None = None
    nums: tuple[float, ...] | None = None
    vals: frozenset[str | bool] | None = None

    @property
    def numeric(self) -> bool:
        return FILTERABLE_FIELDS.get(self.field) is FilterKind.numeric


def _item(
    name: str,
    gte: float | None,
    lte: float | None,
    eq: Any,
    in_: list[Any] | tuple[Any, ...] | None,
) -> Item:
    if FILTERABLE_FIELDS.get(name) is FilterKind.numeric:
        if in_ is not None:
            return Item(name, nums=tuple(sorted(float(v) for v in in_)))
        if eq is not None:
            return Item(name, lo=float(eq), hi=float(eq))
        return Item(name, lo=gte, hi=lte)
    values: list[Any] = list(in_) if in_ is not None else ([eq] if eq is not None else [])
    return Item(name, vals=frozenset(values))


def _from_filter(f: RangeFilter) -> Item:
    return _item(f.field, f.gte, f.lte, f.eq, list(f.in_) if f.in_ else None)


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-6 + 1e-3 * abs(b)


def _hard_match(pred: Item, exp: Item) -> bool:
    if pred.field != exp.field:
        return False
    if exp.numeric:
        if (pred.nums is None) != (exp.nums is None):
            return False
        if exp.nums is not None and pred.nums is not None:
            return len(pred.nums) == len(exp.nums) and all(
                _close(a, b) for a, b in zip(pred.nums, exp.nums, strict=True)
            )
        return _close(pred.lo, exp.lo) and _close(pred.hi, exp.hi)
    return pred.vals == exp.vals


def _soft_match(pred: Item, exp: Item) -> bool:
    if pred.field != exp.field or not exp.numeric:
        return False
    if exp.lo is None or exp.hi is None:
        return pred.nums is None and _close(pred.lo, exp.lo) and _close(pred.hi, exp.hi)
    target = (exp.lo + exp.hi) / 2.0
    if pred.lo is None or pred.hi is None:
        return False
    return pred.lo <= target <= pred.hi and (pred.hi - pred.lo) / 2.0 <= 0.25 * target + 1e-9


def _greedy(preds: list[Item], exps: list[Item], match: Any) -> tuple[list[Item], list[Item]]:
    """``(unmatched predictions, unmatched expectations)`` of a greedy one-to-one matching."""
    rest = list(preds)
    missed: list[Item] = []
    for e in exps:
        hit = next((p for p in rest if match(p, e)), None)
        if hit is None:
            missed.append(e)
        else:
            rest.remove(hit)
    return rest, missed


# --------------------------------------------------------------------------- expectations
@dataclass(frozen=True)
class Variant:
    hard: list[Item]
    soft: list[Item] | None
    ev: tuple[tuple[str, ...], bool] | None  # (tokens, ordered); None = no event query


@dataclass(frozen=True)
class HardQuery:
    id: str
    cat: str
    text: str
    split: str
    variants: tuple[Variant, ...]
    inexp: frozenset[str]


def _items(raw: list[dict[str, Any]] | None) -> list[Item] | None:
    if raw is None:
        return None
    return [
        _item(
            ALIASES.get(str(d.get("f") or d["field"]), str(d.get("f") or d["field"])),
            d.get("gte"),
            d.get("lte"),
            d.get("eq"),
            d.get("in"),
        )
        for d in raw
    ]


def _event(raw: dict[str, Any] | None) -> tuple[tuple[str, ...], bool] | None:
    return None if raw is None else (tuple(raw["t"]), bool(raw["ordered"]))


def _variant(raw: dict[str, Any]) -> Variant:
    return Variant(_items(raw.get("hard")) or [], _items(raw.get("soft")), _event(raw["ev"]))


def _document() -> dict[str, Any]:
    return cast("dict[str, Any]", yaml.safe_load(HARD_PATH.read_text(encoding="utf-8")))


def _p6_amended(qid: str, variant: Variant) -> Variant:
    """ADR-0021 D-11 shape rule: a query naming a shape also expects its ``mjcf_entities`` filter.

    Applied to every reading (``alts`` too); the frozen block itself is never edited and the
    hallucination ceilings stay as measured (gold_support.P6_SHAPE_RULE documents the rule).
    """
    entities = P6_SHAPE_RULE.get(qid)
    if entities is None:
        return variant
    added = Item("mjcf_entities", vals=frozenset(entities))
    return Variant([*variant.hard, added], variant.soft, variant.ev)


def load_hard(*, p6_rule: bool = True) -> list[HardQuery]:
    doc = _document()
    split = {i: name for name, ids in doc["splits"].items() for i in ids}
    out: list[HardQuery] = []
    for q in doc["queries"]:
        variants = (_variant(q), *(_variant(a) for a in q.get("alts", [])))
        if p6_rule:
            variants = tuple(_p6_amended(q["id"], v) for v in variants)
        out.append(
            HardQuery(
                id=q["id"],
                cat=q["cat"],
                text=q["text"],
                split=split[q["id"]],
                variants=variants,
                inexp=frozenset(ALIASES.get(str(x), str(x)) for x in q.get("inexp", [])),
            )
        )
    return out


# -------------------------------------------------------------------------------- scoring
@dataclass(frozen=True)
class Score:
    exact_core: bool
    hallucinated: bool
    errors: int


def _score_variant(v: Variant, q: HardQuery, plan: ParsedSearchPlan) -> Score:
    hard = [_from_filter(f) for f in plan.hard_filters]
    extra, missed = _greedy(hard, v.hard, _hard_match)
    exp_fields = {e.field for e in v.hard}
    hallu_filters = [x for x in hard if x.field not in exp_fields or x.field in q.inexp]
    errors = len(extra) + len(missed)
    soft_ok = True
    if v.soft is not None:
        _, soft_missed = _greedy(
            [_from_filter(b.filter) for b in plan.soft_boosts], v.soft, _soft_match
        )
        soft_ok = not soft_missed
        errors += len(soft_missed)
    eq = plan.event_query
    pred = None if eq is None else (tuple(t.value for t in eq.tokens), eq.ordered)
    exp_tokens: set[str] = set(v.ev[0]) if v.ev else set()
    pred_tokens: set[str] = set(pred[0]) if pred else set()
    errors += len(pred_tokens - exp_tokens) + len(exp_tokens - pred_tokens)
    seq_ok = (v.ev[0] if v.ev else None) == (pred[0] if pred else None)
    ordered_ok = (v.ev[1] == pred[1]) if v.ev and pred else (v.ev is None and pred is None)
    exact = not extra and not missed and soft_ok and seq_ok and ordered_ok
    return Score(exact, bool(hallu_filters or pred_tokens - exp_tokens), errors)


def score(q: HardQuery, plan: ParsedSearchPlan) -> Score:
    """Best reading of ``q`` (exact first, then fewest errors), as in the bake-off scorer."""
    scores = [_score_variant(v, q, plan) for v in q.variants]
    return min(scores, key=lambda s: (not s.exact_core, s.errors))


# ----------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def queries() -> list[HardQuery]:
    return load_hard()


@pytest.fixture(scope="module")
def known_failures() -> dict[str, str]:
    return cast("dict[str, str]", _document()["baseline"]["known_failures"])


@pytest.fixture(scope="module")
def scores(queries: list[HardQuery]) -> dict[str, Score]:
    router = QueryRouter()
    return {q.id: score(q, router.route(q.text)) for q in queries}


# ------------------------------------------------------------------------------ file checks
def test_the_frozen_block_is_byte_identical_to_the_original() -> None:
    text = HARD_PATH.read_text(encoding="utf-8")
    start = text.index(BEGIN) + len(BEGIN)
    frozen = text[start : text.index(END)]
    assert hashlib.sha256(frozen.encode("utf-8")).hexdigest() == FROZEN_SHA256


def test_the_p6_shape_rule_table_matches_an_independent_surface_scan() -> None:
    """``P6_SHAPE_RULE`` names exactly the frozen gold / hard queries that mention a shape."""
    texts = {q.id: q.text for q in load_gold()}
    texts.update({q.id: q.text for q in load_hard(p6_rule=False)})
    assert len(texts) == 145 + 119  # the ids of the two sets are disjoint
    scanned = {qid: found for qid, text in texts.items() if (found := shape_entities(text))}
    assert scanned == P6_SHAPE_RULE


def test_the_set_has_119_queries_and_a_complete_split(queries: list[HardQuery]) -> None:
    assert len(queries) == 119
    assert len({q.id for q in queries}) == 119
    assert {q.split for q in queries} == {"dev", "heldout"}
    assert sum(q.split == "dev" for q in queries) == 60
    assert sum(q.split == "heldout" for q in queries) == 59
    split_ids = [i for ids in _document()["splits"].values() for i in ids]
    assert sorted(split_ids) == sorted(q.id for q in queries)


def test_the_baseline_names_only_real_queries(
    queries: list[HardQuery], known_failures: dict[str, str]
) -> None:
    ids = {q.id for q in queries}
    assert set(known_failures) <= ids
    assert all(reason.strip() for reason in known_failures.values())


# ------------------------------------------------------------------------- per-query floor
def _params() -> list[Any]:
    out: list[Any] = []
    failures = cast("dict[str, str]", _document()["baseline"]["known_failures"])
    for q in load_hard():
        marks = (
            [pytest.mark.xfail(strict=True, reason=f"[{q.cat}] {failures[q.id]}")]
            if q.id in failures
            else []
        )
        out.append(pytest.param(q.id, id=q.id, marks=marks))
    return out


@pytest.mark.parametrize("query_id", _params())
def test_hard_query_exact_core(
    query_id: str, scores: dict[str, Score], queries: list[HardQuery]
) -> None:
    text = next(q.text for q in queries if q.id == query_id)
    assert scores[query_id].exact_core, f"{query_id} {text!r} no longer matches its expected plan"


# ----------------------------------------------------------------------------- aggregates
def test_pass_counts_do_not_fall(queries: list[HardQuery], scores: dict[str, Score]) -> None:
    for split, floor in PASS_FLOOR.items():
        got = sum(scores[q.id].exact_core for q in queries if q.split == split)
        assert got >= floor, f"{split}: {got} < {floor}"


def test_no_category_falls_below_the_baseline(
    queries: list[HardQuery], scores: dict[str, Score], known_failures: dict[str, str]
) -> None:
    cats: dict[tuple[str, str], list[int]] = {}
    for q in queries:
        row = cats.setdefault((q.split, q.cat), [0, 0])
        row[1] += 1
        row[0] += scores[q.id].exact_core
    for (split, cat), (ok, n) in sorted(cats.items()):
        floor = n - sum(
            1 for q in queries if (q.split, q.cat) == (split, cat) and q.id in known_failures
        )
        assert ok >= floor, f"{split}/{cat}: {ok}/{n} < {floor}"


def test_hallucinations_do_not_rise(queries: list[HardQuery], scores: dict[str, Score]) -> None:
    for split, ceiling in HALLU_CEILING.items():
        got = sum(scores[q.id].hallucinated for q in queries if q.split == split)
        assert got <= ceiling, f"{split}: {got} hallucinated queries > {ceiling}"


def test_a_structureless_query_still_gets_the_safe_default() -> None:
    router = QueryRouter()
    for text in ("something interesting to look at", "ぼんやりした映像", "a video"):
        plan, _ = router.route_with_diagnostics(text)
        assert not plan.hard_filters
        assert not plan.soft_boosts
        assert plan.event_query is None
