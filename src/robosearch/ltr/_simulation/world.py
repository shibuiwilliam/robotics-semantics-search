"""What the simulated user knows: the queries it asks and the true grade of every item.

* **Queries** are Tier 1 queries (``generate_queries`` with the simulator's own seed), restricted
  to the seed episodes of the ``train`` fold of the split the Tier 3 builder uses (ADR-0008 A1.8:
  a query seeded in another fold would be excluded as a whole).
* **Calls** are the ones the Tier 1 collection issues (``ltr/_collect/calls.plan_call``: same text,
  waveform, structured plan and video legs), sent to ``POST /v1/search``.
* **Grades** are the ground-truth Tier 1 label function (``label_vector``), total over the corpus
  (0 for the seed episode, as in Tier 1). No feature value is read anywhere.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._collect.calls import CollectCall, WaveformMaker, plan_call
from robosearch.ltr._labels.queries import LabeledQuery, generate_queries, read_waveform_source
from robosearch.ltr._labels.tier1_config import Tier1Config
from robosearch.ltr._labels.tier1_rules import label_vector
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.ltr._simulation.transport import SimulationError
from robosearch.schemas import RankingProfile
from robosearch.search._orchestrator.config import load_profiles_config
from robosearch.search.dtw_reranker import load_dtw_config
from robosearch.search.query_by_example import ExampleLimits
from robosearch.search.query_router import default_router
from robosearch.storage.lake_paths import LakePaths

__all__ = ["GradeBook", "PlanOf", "QueryPool", "build_query_pool", "default_plan_of", "search_body"]

PlanOf = Callable[[LabeledQuery], CollectCall]
QueryPool = dict[RankingProfile, tuple[LabeledQuery, ...]]
_CACHE_QUERIES: Final[int] = 4096


def build_query_pool(
    table: SegmentTable,
    cfg: Tier1Config,
    *,
    profiles: Sequence[RankingProfile],
    per_profile: int,
    seed: int,
    n_folds: int,
    fold_seed: int,
) -> QueryPool:
    """Train-fold queries of ``profiles`` (generation order); every profile must get one."""
    counts = {p: (per_profile if p in profiles else 0) for p in RankingProfile}
    queries = generate_queries(table, cfg, seed=seed, per_profile=counts)
    pool: QueryPool = {}
    for profile in RankingProfile:
        if profile not in profiles:
            continue
        mine = tuple(
            q
            for q in queries
            if q.profile is profile
            and q.split == "train"
            and episode_split(q.seed_episode_id, n_folds, fold_seed) == "train"
            and (
                q.waveform is None
                or episode_split(q.waveform.episode_id, n_folds, fold_seed) == "train"
            )
        )
        if not mine:
            raise SimulationError(f"no train-fold query for profile {profile.value}")
        pool[profile] = mine
    return pool


def default_plan_of(lake: LakePaths) -> PlanOf:
    """The collection's query planner over the repository's router and search configuration."""
    profiles = load_profiles_config()
    router = default_router()
    waveforms = WaveformMaker(
        lambda spec: read_waveform_source(lake, spec),
        ExampleLimits.from_configs(profiles.example, load_dtw_config()),
    )

    def plan_of(query: LabeledQuery) -> CollectCall:
        return plan_call(query, router=router, similar=profiles.similar, waveform_maker=waveforms)

    return plan_of


def search_body(call: CollectCall, top_k: int) -> dict[str, Any]:
    """The ``POST /v1/search`` body of a planned call (the server assigns the query id)."""
    body: dict[str, Any] = {"profile": call.profile.value, "top_k": top_k}
    if call.text is not None:
        body["query"] = call.text
    if call.plan is not None:
        body["plan"] = call.plan.model_dump(mode="json")
    if call.waveform is not None:
        body["example_waveform"] = [list(row) for row in call.waveform]
    return body


class GradeBook:
    """Ground-truth Tier 1 grades of (query, segment) pairs (label vectors cached per query)."""

    def __init__(self, table: SegmentTable, cfg: Tier1Config) -> None:
        self._table = table
        self._cfg = cfg
        self._cache: OrderedDict[str, NDArray[np.int8]] = OrderedDict()

    def grades(self, query: LabeledQuery, segment_ids: Sequence[str]) -> NDArray[np.int64]:
        """Grades 0..4 in the order of ``segment_ids``; an unknown segment is an error."""
        if not segment_ids:
            return np.zeros(0, dtype=np.int64)
        vector = self._cache.get(query.query_id)
        if vector is None:
            vector = label_vector(query, self._table, self._cfg)
            self._cache[query.query_id] = vector
            if len(self._cache) > _CACHE_QUERIES:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(query.query_id)
        known = self._table.segment_ids  # sorted
        wanted = np.asarray(segment_ids, dtype=np.str_)
        at = np.minimum(np.searchsorted(known, wanted), known.shape[0] - 1)
        if not bool(np.all(known[at] == wanted)):
            raise SimulationError(
                "the server returned a segment that is not in the labelled corpus table "
                "(index and corpus differ)"
            )
        return vector[at].astype(np.int64)
