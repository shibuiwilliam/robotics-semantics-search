"""Pairing and bootstrap helpers of the development tool.

Two kinds of pairing exist:

* **same pool** (candidate model against RRF on one captured pool): the skip rule is ranker
  independent, so ``_eval.bootstrap.deltas`` (strict) is used by the commands;
* **across configurations** (a Japanese-baseline candidate against C0): the recall differs, hence
  the pools and the skip rule differ per configuration. The paired delta is taken over the queries
  whose metric is defined for BOTH configurations; ``n_dropped`` counts the others, split into
  ``n_base_only`` (defined under the base, C0, only: the candidate lost every reachable relevant
  item), ``n_candidate_only`` (defined under the candidate only: it gained one) and
  ``n_neither``. A zero-filled mean (an undefined value counted as 0.0: nothing relevant was
  reachable) over every listed query is reported as a diagnostic next to it. The decision rule
  uses the paired mean, unchanged (RV-5 F2 finding 4: kept so the recorded D-5 decision
  reproduces); the one-sided counts and the zero-filled mean show the reader what it leaves out.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from robosearch.ltr._eval.bootstrap import BootstrapResult, bootstrap_ci, cluster_sums

__all__ = ["PairedDelta", "breakdown_by", "cross_config_delta", "paired_bootstrap"]


@dataclass(frozen=True, slots=True)
class PairedDelta:
    """Per-query deltas (candidate minus base) over the queries defined for both."""

    delta: Mapping[str, float]
    n_both: int
    n_dropped: int
    mean: float | None
    mean_zero_filled: float | None
    n_base_only: int = 0  # defined under the base (C0) only
    n_candidate_only: int = 0  # defined under the candidate only
    n_neither: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "n_both": self.n_both,
            "n_dropped": self.n_dropped,
            "n_base_only": self.n_base_only,
            "n_candidate_only": self.n_candidate_only,
            "n_neither": self.n_neither,
            "mean_zero_filled": self.mean_zero_filled,
        }


def cross_config_delta(
    candidate: Mapping[str, float | None],
    base: Mapping[str, float | None],
    ids: Sequence[str],
) -> PairedDelta:
    """Paired delta over ``ids`` (see the module docstring)."""
    delta: dict[str, float] = {}
    filled: list[float] = []
    base_only = candidate_only = neither = 0
    for q in ids:
        c, b = candidate.get(q), base.get(q)
        filled.append((0.0 if c is None else c) - (0.0 if b is None else b))
        if c is not None and b is not None:
            delta[q] = c - b
        elif b is not None:
            base_only += 1
        elif c is not None:
            candidate_only += 1
        else:
            neither += 1
    n_both = len(delta)
    return PairedDelta(
        delta,
        n_both,
        len(ids) - n_both,
        math.fsum(delta.values()) / n_both if n_both else None,
        math.fsum(filled) / len(filled) if filled else None,
        n_base_only=base_only,
        n_candidate_only=candidate_only,
        n_neither=neither,
    )


def paired_bootstrap(
    delta: Mapping[str, float],
    clusters: Mapping[str, str],
    rng: np.random.Generator,
    b: int,
    ci: float,
) -> BootstrapResult | None:
    """Cluster bootstrap (ADR-0009 D6 resampling) of the mean of ``delta``; ``None`` when empty."""
    if not delta:
        return None
    return bootstrap_ci(cluster_sums(delta, clusters), rng, b, ci)


def breakdown_by(
    values: Mapping[str, Mapping[str, float | None]],
    ids: Sequence[str],
    groups: Mapping[str, str | None],
    *,
    baseline: str,
) -> dict[str, dict[str, Any]]:
    """Mean per ranker and group, and the mean delta of every other ranker against ``baseline``.

    ``values[ranker][query_id]``; a query counts for a group when ``baseline`` is defined for it,
    and a ranker's mean uses the queries defined for it and the baseline. Report-only.
    """
    out: dict[str, dict[str, Any]] = {}
    keys = sorted({g for q in ids if (g := groups.get(q)) is not None})
    for key in keys:
        members = [q for q in ids if groups.get(q) == key]
        base = values.get(baseline, {})
        usable = [q for q in members if base.get(q) is not None]
        means: dict[str, float] = {}
        deltas: dict[str, float] = {}
        for ranker in sorted(values):
            both = [q for q in usable if values[ranker].get(q) is not None]
            if not both:
                continue
            means[ranker] = math.fsum(values[ranker][q] or 0.0 for q in both) / len(both)
            if ranker != baseline:
                deltas[ranker] = math.fsum(
                    (values[ranker][q] or 0.0) - (base[q] or 0.0) for q in both
                ) / len(both)
        out[key] = {"n": len(usable), "means": means, f"delta_vs_{baseline}": deltas}
    return out
