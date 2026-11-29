"""A planted-signal corpus of synthetic ``QueryRecord`` s (no search stack) for the harness tests.

Every query has a pool of ``POOL`` candidates with planted grades; the RRF order is only weakly
related to the grade. A ranker is a function of the pool (``good`` sorts by grade, ``bad`` by
reversed grade, ``same`` keeps the RRF order, ``random`` shuffles), so a test can ask whether the
harness tells a deliberately good reranker from a deliberately bad one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from robosearch.ltr._eval.groundtruth import GroundTruth, GroundTruthIndex
from robosearch.ltr._eval.scoring import QueryRecord, RankedList

from .test_eval_support import ep, gt, plain_display, sid

POOL = 12
Mode = Callable[[Sequence[str], Mapping[str, int], np.random.Generator], list[str]]


def good(pool: Sequence[str], grades: Mapping[str, int], rng: np.random.Generator) -> list[str]:
    del rng
    return sorted(pool, key=lambda i: (-grades.get(i, 0), pool.index(i)))


def bad(pool: Sequence[str], grades: Mapping[str, int], rng: np.random.Generator) -> list[str]:
    del rng
    return sorted(pool, key=lambda i: (grades.get(i, 0), pool.index(i)))


def same(pool: Sequence[str], grades: Mapping[str, int], rng: np.random.Generator) -> list[str]:
    del grades, rng
    return list(pool)


def shuffled(pool: Sequence[str], grades: Mapping[str, int], rng: np.random.Generator) -> list[str]:
    del grades
    order = rng.permutation(len(pool))
    return [pool[int(i)] for i in order]


def _list(ids: Sequence[str], pool: Sequence[str]) -> RankedList:
    ids = tuple(ids)
    return RankedList(ids, tuple(float(len(pool) - pool.index(i)) for i in ids))


def planted_records(
    profile: str,
    *,
    n1: int = 80,
    n2: int = 40,
    model: Mode | None = good,
    masked: Mode | None = None,
    judged_share: float = 1.0,
    seed: int = 0,
) -> tuple[list[QueryRecord], GroundTruthIndex]:
    """Tier 1 queries (two per seed episode) and Tier 2 queries (EN/JA twin pairs)."""
    rng = np.random.default_rng(seed)
    records: list[QueryRecord] = []
    truth: dict[str, GroundTruth] = {}
    ep_counter = 1000
    for tier, n in ((1, n1), (2, n2)):
        for q in range(n):
            pool: list[str] = []
            grades: dict[str, int] = {}
            for j in range(POOL):
                ep_counter += 1
                s = sid(ep_counter, 0)
                pool.append(s)
                grades[s] = int(rng.choice([0, 0, 1, 2, 3, 4]))
                truth[s] = gt(
                    s,
                    robot="franka_panda" if j % 2 else "ur5e_2f85",
                    shape="box" if j % 3 else "cylinder",
                    mass=0.1 + 0.1 * j,
                    friction=0.3 + 0.05 * j,
                    stability=1.0,
                )
            if tier == 1:
                qid = f"t1-{profile[:2]}-{q:04d}"
                cluster = f"seed{q // 2}"  # two queries per seed episode
                kwargs: dict[str, object] = {
                    "grade_of": {s: g for s, g in grades.items() if g > 0},
                    "relevant_episodes": frozenset(
                        s.split(":")[0] for s, g in grades.items() if g >= 3
                    ),
                    "param_targets": {"object_mass_kg": 0.5, "surface_friction": 0.5}
                    if profile == "sim_config_match"
                    else {},
                    "seed_episode": ep(1),
                }
            else:
                lang = "en" if q % 2 == 0 else "ja"
                qid = f"{profile[:2]}-{lang}-{q // 2:02d}"
                cluster = f"{profile[:2]}-{q // 2:02d}"
                judged = {
                    s: g
                    for k, (s, g) in enumerate(grades.items())
                    if k < math.ceil(judged_share * POOL)
                }
                kwargs = {"judged": judged, "lang": lang}
            lists: dict[str, RankedList] = {
                "rrf": _list(pool, pool),
                "rrf_nms_only": _list(pool, pool),
            }
            for name, mode in (("model", model), ("masked", masked)):
                if mode is not None:
                    lists[name] = _list(mode(pool, grades, rng), pool)
            records.append(
                QueryRecord(
                    tier=tier,
                    query_id=qid,
                    profile=profile,
                    cluster=cluster,
                    pool_ids=tuple(pool),
                    n_before_filter=len(pool) + 5,
                    lists=lists,
                    display=plain_display,
                    **kwargs,  # type: ignore[arg-type]
                )
            )
    return records, GroundTruthIndex(truth)
