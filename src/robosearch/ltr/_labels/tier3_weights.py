"""Inverse-propensity weights and the four weighting schemes (ADR-0008 D-1, D-5, D-6).

Pure NumPy: no log, no config file, no LightGBM. The Tier 3 builder and experiment E-B26 call the
same :func:`apply_weighting`, so what was measured is what trains.

* Propensity (position-based examination model): ``theta_r = r^-eta`` for the 1-based DISPLAYED
  rank ``r``; weight ``w(r) = 1 / max(theta_r, floor) = min(r^eta, 1 / floor)``.
* With ``P_q`` the positive rows (grade > 0) of query ``q``, ``w_i = w(rank_i)`` and
  ``G_i = label_gain[grade_i]``::

      S0  one group per query; every row 1
      S1  one group per query; positive row i: w_i, other rows: 1
      S2  one group per query; every row w_q = sum_{P_q} G_i w_i / sum_{P_q} G_i
      S3  one group per positive: positive i plus all grade-0 rows of the query;
          every row of that group w_i G_i / sum_{P_q} G_k   (the groups of q add up to w_q)

* Self-normalisation (D-5, over all queries of one call = one profile build): S1 divides the
  positive-row weights by their mean (other rows stay 1); S2 and S3 divide by the mean of ``w_q``,
  so the mean query mass is 1.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.tier3_config import SCHEMES, Scheme

__all__ = [
    "WeightSummary",
    "WeightedRows",
    "apply_weighting",
    "effective_sample_size",
    "examination_propensity",
    "ips_weights",
]

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


def examination_propensity(ranks: I64, eta: float) -> F64:
    """``theta_r = r^-eta`` of 1-based displayed ranks (``theta_1 = 1``); same shape as input."""
    r = np.asarray(ranks)
    if not np.issubdtype(r.dtype, np.integer):
        raise ValueError("ranks must be integers (1-based displayed positions)")
    if r.size and int(r.min()) < 1:
        raise ValueError("ranks are 1-based: a rank below 1 has no propensity")
    if not math.isfinite(eta) or eta < 0.0:
        raise ValueError(f"eta must be finite and >= 0, got {eta!r}")
    return np.power(r.astype(np.float64), -float(eta))


def ips_weights(ranks: I64, eta: float, floor: float) -> F64:
    """Clipped inverse-propensity weights ``1 / max(r^-eta, floor)``, in ``[1, 1 / floor]``."""
    if not 0.0 < floor <= 1.0:
        raise ValueError(f"floor must be in (0, 1], got {floor!r}")
    return 1.0 / np.maximum(examination_propensity(ranks, eta), floor)


def effective_sample_size(weights: F64) -> float:
    """``(sum w)^2 / sum w^2`` (0.0 for no weights)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return 0.0
    return float(np.sum(w) ** 2 / np.sum(w * w))


@dataclass(frozen=True, slots=True)
class WeightSummary:
    """What a build reports about its weights (ADR-0008 D-5).

    A weight UNIT is what self-normalisation averages over: a positive row (S1), a query (S2, S3:
    its mass; S0: 1). ``max_weight`` and ``ess`` are over the normalised units; ``max_ips_weight``,
    ``ess_ips`` and the clipping counts are over the raw weights of the positive rows.
    """

    scheme: Scheme
    eta: float
    floor: float
    n_queries: int
    n_positives: int
    n_clipped_positives: int
    clipped_share: float
    max_ips_weight: float
    ess_ips: float
    normaliser: float
    """The mean raw unit weight that was divided out (1.0 for S0)."""
    n_units: int
    max_weight: float
    ess: float

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True, eq=False)
class WeightedRows:
    """Training rows of a weighting scheme as indices into the input rows.

    Output rows of one group are contiguous. ``subgroup`` is the 0-based ordinal of the positive
    inside its query for S3 (the group is ``(query, subgroup)``) and -1 for the other schemes
    (the group is the query).
    """

    rows: I64  # shape: (m,), input row of every output row
    query: I64  # shape: (m,), input query ordinal of every output row
    subgroup: I64  # shape: (m,)
    weight: F64  # shape: (m,), self-normalised
    summary: WeightSummary


def apply_weighting(
    group_sizes: I64,
    grades: I64,
    ranks: I64,
    *,
    scheme: Scheme,
    eta: float,
    floor: float,
    label_gain: Sequence[int],
) -> WeightedRows:
    """Weights (and, for S3, groups) of the queries described by ``group_sizes``.

    ``grades`` and ``ranks`` (displayed, 1-based) hold one entry per row, the rows of a query
    contiguous. Every query needs at least one positive row and every positive grade a positive
    ``label_gain`` (the trainer's gain table).
    """
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; expected one of {SCHEMES}")
    sizes = np.asarray(group_sizes, dtype=np.int64)
    y = np.asarray(grades, dtype=np.int64)
    r = np.asarray(ranks)
    if sizes.ndim != 1 or sizes.size == 0 or int(sizes.min()) < 1:
        raise ValueError("group_sizes must be a non-empty 1-D array of positive sizes")
    n = int(sizes.sum())
    if y.shape != (n,) or r.shape != (n,):
        raise ValueError(f"grades and ranks must have shape ({n},)")
    gains = np.asarray(label_gain, dtype=np.float64)
    if y.size and (int(y.min()) < 0 or int(y.max()) >= gains.size):
        raise ValueError("a grade has no entry in label_gain")
    w = ips_weights(r, eta, floor)
    positive = y > 0
    g = np.where(positive, gains[y], 0.0)
    if np.any(positive & (g <= 0.0)):
        raise ValueError("every positive grade needs a positive label_gain")
    n_queries = int(sizes.size)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    if int(np.add.reduceat(positive.astype(np.int64), starts).min()) < 1:
        raise ValueError("every query needs at least one positive row")
    query_of_row = np.repeat(np.arange(n_queries, dtype=np.int64), sizes)

    rows = np.arange(n, dtype=np.int64)
    query = query_of_row
    subgroup = np.full(n, -1, dtype=np.int64)
    normaliser = 1.0
    if scheme == "S0":
        weight = np.ones(n, dtype=np.float64)
        units = np.ones(n_queries, dtype=np.float64)
    elif scheme == "S1":
        normaliser = float(np.mean(w[positive]))
        units = w[positive] / normaliser
        weight = np.ones(n, dtype=np.float64)
        weight[positive] = units
    else:
        gain_sum = np.add.reduceat(g, starts)
        mass = np.add.reduceat(g * w, starts) / gain_sum
        normaliser = float(np.mean(mass))
        units = mass / normaliser
        if scheme == "S2":
            weight = units[query_of_row]
        else:
            rows, query, subgroup, weight = _one_group_per_positive(
                starts, sizes, positive, g * w / gain_sum[query_of_row] / normaliser
            )

    w_pos = w[positive]
    clipped = int(np.sum(examination_propensity(r, eta)[positive] < floor))
    summary = WeightSummary(
        scheme=scheme,
        eta=float(eta),
        floor=float(floor),
        n_queries=n_queries,
        n_positives=int(w_pos.size),
        n_clipped_positives=clipped,
        clipped_share=clipped / int(w_pos.size),
        max_ips_weight=float(w_pos.max()),
        ess_ips=effective_sample_size(w_pos),
        normaliser=normaliser,
        n_units=int(units.size),
        max_weight=float(units.max()),
        ess=effective_sample_size(units),
    )
    return WeightedRows(rows=rows, query=query, subgroup=subgroup, weight=weight, summary=summary)


def _one_group_per_positive(
    starts: I64, sizes: I64, positive: NDArray[np.bool_], row_mass: F64
) -> tuple[I64, I64, I64, F64]:
    """S3 expansion: ``row_mass[i]`` of positive row ``i`` is the weight of its whole group."""
    rows: list[I64] = []
    query: list[I64] = []
    subgroup: list[I64] = []
    weight: list[F64] = []
    for q, (start, size) in enumerate(zip(starts.tolist(), sizes.tolist(), strict=True)):
        span = positive[start : start + size]
        negatives = np.flatnonzero(~span) + start
        for ordinal, i in enumerate((np.flatnonzero(span) + start).tolist()):
            members = np.sort(np.concatenate((negatives, [i]))).astype(np.int64)
            rows.append(members)
            query.append(np.full(members.size, q, dtype=np.int64))
            subgroup.append(np.full(members.size, ordinal, dtype=np.int64))
            weight.append(np.full(members.size, row_mass[i], dtype=np.float64))
    return (
        np.concatenate(rows),
        np.concatenate(query),
        np.concatenate(subgroup),
        np.concatenate(weight),
    )
