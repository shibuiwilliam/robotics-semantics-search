"""Selection and coverage: ``quota_select`` and ``coverage`` (ADR-0024 D-13 KEEP item 3).

``quota_select(set, by, per_group, total, max_per_family, seed)`` is deterministic from its
arguments and the env seed (a seeded ``numpy`` generator per call, invariant 9). The per-group
minimum is solved exactly as a maximum flow (groups need ``per_group`` episodes, a variation
family can give at most ``max_per_family`` episodes in total, episodes without a family are
free), so a family that spans several cells is spent where it is needed; the remaining slots up
to ``total`` are filled round-robin over the groups. What could not be filled is reported in
``shortfalls`` of the returned set, never hidden.

``coverage(set, by, targets)`` counts exactly: every bucket of the ``by`` fields that exists in
the corpus (or is named in ``targets``) with its count, its target and what is missing.
"""

from __future__ import annotations

import heapq
from collections import deque
from typing import Final, cast

from robosearch.schemas import EPISODE_FIELDS, CellValue

from ._common import (
    as_collection,
    as_int,
    as_str_list,
    begin,
    charge_rows,
    check_row_cap,
    columns_of,
    data_of,
    resolve_column,
    tuple_order_key,
    unique_names,
    wrong_type,
)
from .env import SdkEnv
from .errors import SdkError, quote, scrub
from .values import MAX_ROWS, CoverageReport, EpisodeSet, SegmentSet, make_table

__all__ = ["bucket_label", "coverage", "quota_select"]

_MAX_SHORTFALL_LINES: Final[int] = 20
_MAX_MISSING_LINES: Final[int] = 50
_I_FAMILY: Final[int] = EPISODE_FIELDS.index("variation_family_id")


def bucket_label(key: tuple[CellValue, ...]) -> str:
    """The label of a bucket: its key cells joined by ``|`` (``null``, ``true``, ``false``)."""
    parts: list[str] = []
    for cell in key:
        if cell is None:
            parts.append("null")
        elif isinstance(cell, bool):
            parts.append("true" if cell else "false")
        else:
            parts.append(str(cell))
    return "|".join(parts)


# ------------------------------------------------------------------------------ max flow
class _MaxFlow:
    """Dinic's algorithm, iterative, for the small graphs of ``quota_select``."""

    def __init__(self, n: int) -> None:
        self._n = n
        self._adj: list[list[int]] = [[] for _ in range(n)]
        self._to: list[int] = []
        self._cap: list[int] = []

    def add_edge(self, u: int, v: int, cap: int) -> int:
        index = len(self._to)
        self._to.extend((v, u))
        self._cap.extend((cap, 0))
        self._adj[u].append(index)
        self._adj[v].append(index + 1)
        return index

    def flow_on(self, edge: int) -> int:
        return self._cap[edge ^ 1]

    def run(self, source: int, sink: int) -> int:
        total = 0
        while True:
            level = self._levels(source, sink)
            if level[sink] < 0:
                return total
            pointer = [0] * self._n
            while True:
                pushed = self._augment(source, sink, level, pointer)
                if pushed == 0:
                    break
                total += pushed

    def _levels(self, source: int, sink: int) -> list[int]:
        level = [-1] * self._n
        level[source] = 0
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for e in self._adj[u]:
                v = self._to[e]
                if self._cap[e] > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    queue.append(v)
        return level

    def _augment(self, source: int, sink: int, level: list[int], pointer: list[int]) -> int:
        path: list[int] = []
        u = source
        while True:
            if u == sink:
                bottleneck = min(self._cap[e] for e in path)
                for e in path:
                    self._cap[e] -= bottleneck
                    self._cap[e ^ 1] += bottleneck
                return bottleneck
            advanced = False
            while pointer[u] < len(self._adj[u]):
                e = self._adj[u][pointer[u]]
                v = self._to[e]
                if self._cap[e] > 0 and level[v] == level[u] + 1:
                    path.append(e)
                    u = v
                    advanced = True
                    break
                pointer[u] += 1
            if advanced:
                continue
            if not path:
                return 0
            level[u] = -1  # dead end: prune
            e = path.pop()
            u = self._to[e ^ 1]
            pointer[u] += 1


# ------------------------------------------------------------------------- quota_select
def _quota_by_flow(
    members: list[list[int]],
    family: list[str | None],
    per_group: int,
    cap: int,
) -> set[int]:
    """Choose up to ``per_group`` positions per group with at most ``cap`` per family (maximum)."""
    selected: set[int] = set()
    demand: list[int] = []
    fam_in_group: list[dict[str, list[int]]] = []
    for group in members:
        free = [p for p in group if family[p] is None][:per_group]
        selected.update(free)
        demand.append(per_group - len(free))
        by_family: dict[str, list[int]] = {}
        for p in group:
            fid = family[p]
            if fid is not None:
                by_family.setdefault(fid, []).append(p)
        fam_in_group.append(by_family)
    families = sorted({f for d in fam_in_group for f in d})
    if not families or not any(demand):
        return selected
    n_groups = len(members)
    node_of = {fid: 1 + n_groups + i for i, fid in enumerate(families)}
    sink = 1 + n_groups + len(families)
    flow = _MaxFlow(sink + 1)
    for g, need in enumerate(demand):
        if need > 0:
            flow.add_edge(0, 1 + g, need)
    edges: list[tuple[int, int, str]] = []
    for g, by_family in enumerate(fam_in_group):
        if demand[g] <= 0:
            continue
        for fid, positions in by_family.items():
            edges.append((flow.add_edge(1 + g, node_of[fid], min(cap, len(positions))), g, fid))
    for fid in families:
        flow.add_edge(node_of[fid], sink, cap)
    flow.run(0, sink)
    for edge, g, fid in edges:
        k = flow.flow_on(edge)
        if k > 0:
            selected.update(fam_in_group[g][fid][:k])
    return selected


def _round_robin(
    members: list[list[int]],
    family: list[str | None],
    selected: set[int],
    *,
    target: int,
    group_limit: int | None,
    cap: int | None,
) -> None:
    """Add positions one at a time to the least-filled group until ``target`` are selected."""
    counts = [sum(1 for p in group if p in selected) for group in members]
    spent: dict[str, int] = {}
    for p in selected:
        fid = family[p]
        if fid is not None:
            spent[fid] = spent.get(fid, 0) + 1
    pointer = [0] * len(members)
    heap = [(counts[g], g) for g in range(len(members))]
    heapq.heapify(heap)
    while heap and len(selected) < target:
        count, g = heapq.heappop(heap)
        if group_limit is not None and count >= group_limit:
            continue
        group = members[g]
        chosen: int | None = None
        while pointer[g] < len(group):
            p = group[pointer[g]]
            pointer[g] += 1
            if p in selected:
                continue
            fid = family[p]
            if cap is not None and fid is not None and spent.get(fid, 0) >= cap:
                continue
            chosen = p
            break
        if chosen is None:
            continue
        selected.add(chosen)
        fid = family[chosen]
        if fid is not None:
            spent[fid] = spent.get(fid, 0) + 1
        heapq.heappush(heap, (count + 1, g))


def quota_select(
    env: SdkEnv,
    x: object,
    by: object,
    per_group: object,
    total: object = None,
    max_per_family: object = None,
    seed: object = 0,
) -> EpisodeSet:
    """Select episodes so that every group of ``by`` has up to ``per_group`` of them, at most
    ``max_per_family`` per variation family (episodes without a family are unconstrained), and,
    when ``total`` is given, fill up to ``total`` round-robin over the groups.

    Deterministic from ``seed``. The per-group minimum is optimal under the family cap (maximum
    flow). If ``total`` is smaller than ``per_group`` times the number of groups the groups are
    filled round-robin up to ``total``. Shortfalls (groups below ``per_group``, fewer than
    ``total`` episodes available) are listed in the ``shortfalls`` attribute of the result. The
    result keeps the order of ``x``.
    """
    begin(env, "quota_select")
    if not isinstance(x, EpisodeSet):
        raise wrong_type("quota_select", "x", "an episode set", x)
    names = as_str_list("quota_select", "by", by)
    unique_names("quota_select", names, "by")
    q = as_int("quota_select", "per_group", per_group, minimum=1, maximum=MAX_ROWS)
    want_total = (
        None
        if total is None
        else as_int("quota_select", "total", total, minimum=1, maximum=MAX_ROWS)
    )
    cap = (
        None
        if max_per_family is None
        else as_int("quota_select", "max_per_family", max_per_family, minimum=1, maximum=MAX_ROWS)
    )
    seed_value = as_int("quota_select", "seed", seed, minimum=0, maximum=2**31 - 1)
    columns = columns_of(x)
    indices = [resolve_column("quota_select", n, columns) for n in names]
    rows = data_of(x)
    buckets: dict[tuple[CellValue, ...], list[int]] = {}
    for position, row in enumerate(rows):
        buckets.setdefault(tuple(row[i] for i in indices), []).append(position)
    keys = sorted(buckets, key=tuple_order_key)
    rng = env.rng_for(seed_value)
    members: list[list[int]] = []
    for key in keys:
        group = buckets[key]
        members.append([group[int(j)] for j in rng.permutation(len(group))])
    raw_family = [row[_I_FAMILY] for row in rows]
    family: list[str | None] = [f if isinstance(f, str) else None for f in raw_family]
    notes: list[str] = []
    selected: set[int]
    if want_total is not None and want_total < q * len(keys):
        notes.append(
            f"total {want_total} is below per_group {q} x {len(keys)} groups: "
            "the groups were filled round-robin"
        )
        selected = set()
        _round_robin(members, family, selected, target=want_total, group_limit=q, cap=cap)
    else:
        if cap is None:
            selected = {p for group in members for p in group[:q]}
        else:
            selected = _quota_by_flow(members, family, q, cap)
        if want_total is not None:
            _round_robin(members, family, selected, target=want_total, group_limit=None, cap=cap)
    shortfalls: list[str] = []
    if not (want_total is not None and want_total < q * len(keys)):
        for key, group in zip(keys, members, strict=True):
            got = sum(1 for p in group if p in selected)
            if got < q:
                shortfalls.append(f"group {bucket_label(key)}: {got} of {q} per_group")
    if want_total is not None and len(selected) < want_total:
        shortfalls.append(f"selected {len(selected)} of total {want_total}: the pool is exhausted")
    if len(shortfalls) > _MAX_SHORTFALL_LINES:
        extra = len(shortfalls) - _MAX_SHORTFALL_LINES
        shortfalls = [*shortfalls[:_MAX_SHORTFALL_LINES], f"... and {extra} more shortfalls"]
    ordered = sorted(selected)
    charge_rows(env, len(ordered))
    prov = x.provenance.then("quota_select").with_notes(*notes).with_shortfalls(*shortfalls)
    return EpisodeSet(tuple(x.rows[p] for p in ordered), prov)


# ------------------------------------------------------------------------------- coverage
def _parse_targets(targets: object) -> tuple[int | None, dict[str, int]]:
    original: object = targets
    if isinstance(targets, bool):
        raise wrong_type("coverage", "targets", "a number or a dict", targets)
    if isinstance(targets, int):
        return as_int("coverage", "targets", targets, minimum=0), {}
    if not isinstance(targets, dict):
        raise wrong_type(
            "coverage", "targets", "a number or a dict of bucket label to number", targets
        )
    default: int | None = None
    explicit: dict[str, int] = {}
    for label, value in cast("dict[object, object]", targets).items():
        if not isinstance(label, str):
            raise wrong_type("coverage", "targets", "a dict with string keys", original)
        number = as_int("coverage", f"targets[{label}]", value, minimum=0)
        if label == "*":
            default = number
        else:
            explicit[label] = number
    return default, explicit


def coverage(env: SdkEnv, x: object, by: object, targets: object) -> CoverageReport:
    """Exact counts per bucket of the ``by`` fields against ``targets``.

    ``targets`` is a number (every bucket) or a dict from bucket label (key cells joined by
    ``|``, ``null`` for a null cell; ``*`` for all other buckets) to number. The buckets are
    those that exist among ALL the run's episodes (for an episode set) or among the table's rows,
    plus the labels named in ``targets``: a bucket with no selected episode is listed with count
    0. ``missing`` has one short text per bucket below its target.
    """
    begin(env, "coverage")
    source = as_collection("coverage", "x", x)
    if isinstance(source, SegmentSet):
        raise SdkError("WrongType", "coverage: x must be an episode set or a table")
    names = as_str_list("coverage", "by", by)
    unique_names("coverage", names, "by")
    default, explicit = _parse_targets(targets)
    columns = columns_of(source)
    indices = [resolve_column("coverage", n, columns) for n in names]
    counts: dict[tuple[CellValue, ...], int] = {}
    for row in data_of(source):
        k = tuple(row[i] for i in indices)
        counts[k] = counts.get(k, 0) + 1
    if isinstance(source, EpisodeSet):
        universe_rows = [r.values for r in env.snapshot.rows]
    else:
        universe_rows = data_of(source)
    universe: dict[tuple[CellValue, ...], None] = {}
    for row in universe_rows:
        universe.setdefault(tuple(row[i] for i in indices), None)
    label_of = {bucket_label(k): k for k in universe}
    for label in explicit:
        if label not in label_of:
            parts = label.split("|")
            if len(parts) != len(names):
                raise SdkError(
                    "BadArgument",
                    f"coverage: target {quote(label)} has {len(parts)} part(s), "
                    f"by has {len(names)}",
                    "join the key cells of one bucket with |, in the order of by",
                )
            key = tuple(parts)
            label_of[label] = key
            universe.setdefault(key, None)
            counts.setdefault(key, 0)
    rows: list[tuple[CellValue, ...]] = []
    missing: list[str] = []
    for key in sorted(universe, key=tuple_order_key):
        label = bucket_label(key)
        target = explicit.get(label, default)
        if target is None:
            continue
        got = counts.get(key, 0)
        short = max(0, target - got)
        rows.append((*key, got, target, short))
        if short:
            missing.append(scrub(f"{label}: {got} of {target}", 240))
    check_row_cap(len(rows), "coverage")
    if len(missing) > _MAX_MISSING_LINES:
        extra = len(missing) - _MAX_MISSING_LINES
        missing = [*missing[:_MAX_MISSING_LINES], f"... and {extra} more buckets below target"]
    charge_rows(env, len(rows))
    table = make_table(
        [*names, "count", "target", "missing_count"], rows, source.provenance.then("coverage")
    )
    return CoverageReport(table, tuple(missing), not missing, len(source))
