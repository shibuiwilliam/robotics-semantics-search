"""Recall legs (CLAUDE.md 3.2 step 2): which legs a plan needs, and running them in parallel.

One :class:`RecallRequest` per leg (ADR-0010): ``bm25f`` for the plain-words lexical query,
``event_phrase`` for the event query, ``sax_ngram`` when SAX tokens were supplied, one ANN leg per
resolved query vector (leg id ``channel:key``), ``param_only`` for soft boosts (or as the only
source of a pure-filter query). Hard filters travel in the plan and are applied by the backend on
EVERY leg.

``param_only`` returns zero-score documents in id order (ADR-0010 A4); fused as-is they would
add id-ordered noise to the RRF, so when the plan has soft boosts only the documents that
matched a boost take part in fusion (``drop_zero``). Without boosts the leg participates only as
the sole source of a filter-only query, where id order is the only order there is.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from robosearch.index.base import IndexBackend
from robosearch.schemas import (
    ParsedSearchPlan,
    QueryVectorKey,
    RecallChannel,
    RecallRequest,
    SaxField,
    ScoredId,
)

from .config import ProfileSettings
from .vectors import KEY_CHANNEL, Unresolved

__all__ = [
    "LegDiagnostic",
    "LegOutcome",
    "LegSpec",
    "build_legs",
    "event_gate_members",
    "run_legs",
]


@dataclass(frozen=True, slots=True)
class LegDiagnostic:
    """What happened to one recall leg (``status``: ok / skipped / failed)."""

    leg_id: str
    status: Literal["ok", "skipped", "failed"]
    n_hits: int = 0
    reason: str | None = None
    latency_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class LegSpec:
    request: RecallRequest
    drop_zero: bool = False  # drop score <= 0 hits before fusion (param_only with boosts)

    @property
    def leg_id(self) -> str:
        return self.request.leg_id


@dataclass(frozen=True, slots=True)
class LegOutcome:
    spec: LegSpec
    hits: tuple[ScoredId, ...]
    error: str | None
    latency_ms: float

    @property
    def diagnostic(self) -> LegDiagnostic:
        if self.error is not None:
            return LegDiagnostic(self.spec.leg_id, "failed", 0, self.error, self.latency_ms)
        return LegDiagnostic(self.spec.leg_id, "ok", len(self.hits), None, self.latency_ms)


def _ann_request(
    plan: ParsedSearchPlan, k: int, key: QueryVectorKey, vector: NDArray[np.float32]
) -> RecallRequest:
    return RecallRequest(
        channel=KEY_CHANNEL[key],
        k=k,
        plan=plan,
        vector_key=key,
        vector=tuple(vector.tolist()),
    )


def build_legs(
    plan: ParsedSearchPlan,
    profile: ProfileSettings,
    vectors: Mapping[QueryVectorKey, NDArray[np.float32]],
    unresolved: Sequence[Unresolved],
    *,
    sax_tokens: Mapping[SaxField, str] | None = None,
    filter_only: bool | None = None,
) -> tuple[list[LegSpec], list[LegDiagnostic]]:
    """The legs to run for ``plan`` and the diagnostics of the requested-but-skipped ones.

    A leg whose inputs are absent from the plan is simply not built (no diagnostic); a leg the
    plan asks for but that cannot run (channel disabled by the profile, embedder missing, zero or
    wrong-size vector) is reported as ``skipped`` with the reason. Specs come back in canonical
    (leg id) order so the run is independent of dict order.

    ``filter_only`` says whether the QUERY (not the profile) carries hard filters, which lets
    ``param_only`` be the sole source of a signal-less query; it defaults to
    ``bool(plan.hard_filters)``. The orchestrator passes the pre-default value so that a profile's
    ``default_filters`` never turn a query without any signal into an id-ordered filter listing.
    """
    has_filters = bool(plan.hard_filters) if filter_only is None else filter_only
    enabled = set(profile.channels)
    k = profile.recall_k
    specs: list[LegSpec] = []
    skipped: list[LegDiagnostic] = [
        LegDiagnostic(u.leg_id, "skipped", reason=u.reason) for u in unresolved
    ]

    def disabled(leg_id: str) -> None:
        skipped.append(LegDiagnostic(leg_id, "skipped", reason="channel disabled by the profile"))

    if (plan.lexical_query or "").strip():
        if RecallChannel.bm25f in enabled:
            specs.append(LegSpec(RecallRequest(channel=RecallChannel.bm25f, k=k, plan=plan)))
        else:
            disabled(str(RecallChannel.bm25f))
    if plan.event_query is not None:
        if RecallChannel.event_phrase in enabled:
            specs.append(LegSpec(RecallRequest(channel=RecallChannel.event_phrase, k=k, plan=plan)))
        else:
            disabled(str(RecallChannel.event_phrase))
    if sax_tokens:
        if RecallChannel.sax_ngram in enabled:
            request = RecallRequest(
                channel=RecallChannel.sax_ngram, k=k, plan=plan, sax_tokens=dict(sax_tokens)
            )
            specs.append(LegSpec(request))
        else:
            disabled(str(RecallChannel.sax_ngram))
    for key in sorted(vectors, key=str):
        channel = KEY_CHANNEL[key]
        if channel in enabled:
            specs.append(LegSpec(_ann_request(plan, k, key, vectors[key])))
        else:
            disabled(f"{channel}:{key}")
    if plan.soft_boosts:
        if RecallChannel.param_only in enabled:
            request = RecallRequest(channel=RecallChannel.param_only, k=k, plan=plan)
            specs.append(LegSpec(request, drop_zero=True))
        else:
            disabled(str(RecallChannel.param_only))
    elif not specs and has_filters and RecallChannel.param_only in enabled:
        specs.append(LegSpec(RecallRequest(channel=RecallChannel.param_only, k=k, plan=plan)))
    specs.sort(key=lambda s: s.leg_id)
    skipped.sort(key=lambda d: d.leg_id)
    return specs, skipped


def _timed_recall(backend: IndexBackend, spec: LegSpec) -> LegOutcome:
    start = time.perf_counter()
    try:
        hits = tuple(backend.recall(spec.request))
        error = None
    except Exception as exc:  # a failing leg degrades the query, it does not fail it
        hits = ()
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
    return LegOutcome(spec, hits, error, (time.perf_counter() - start) * 1000.0)


def run_legs(
    backend: IndexBackend, executor: Executor, specs: Sequence[LegSpec]
) -> list[LegOutcome]:
    """Run every leg (in parallel when there are several); outcomes in the order of ``specs``.

    Results are collected by position, never by completion time, so the output does not depend
    on thread timing.
    """
    if len(specs) <= 1:
        return [_timed_recall(backend, s) for s in specs]
    futures = [executor.submit(_timed_recall, backend, s) for s in specs]
    return [f.result() for f in futures]


def event_gate_members(backend: IndexBackend, leg: LegOutcome) -> tuple[frozenset[str], str | None]:
    """Ids of EVERY document matching the event query, and a note when the leg alone was not enough.

    The event gate is a hard constraint, so its membership must not depend on the ``k`` cut of the
    displayed ``event_phrase`` leg (a backend returns hits by score then ``segment_id``: with more
    than ``k`` matches the tail would be dropped in ULID order). A lexical channel returns ONLY
    positive matches (ADR-0010 A3), so a leg that came back with fewer than ``k`` hits is already
    complete; a saturated leg is re-asked with the same request and ``k = max(count(), k)``, which
    is an uncapped membership query within the unchanged ``IndexBackend`` protocol (the leg's own
    hits, ranks and scores are not touched). If that second query fails, the capped membership is
    used and the returned note says so.
    """
    request = leg.spec.request
    members = frozenset(h.segment_id for h in leg.hits)
    if len(leg.hits) < request.k:
        return members, None
    try:
        wide = request.model_copy(update={"k": max(int(backend.count()), request.k)})
        full = frozenset(h.segment_id for h in backend.recall(wide))
    except Exception as exc:  # degrade to the capped membership, never fail the query
        return members, (
            f"event_gate membership query failed ({type(exc).__name__}); "
            f"the k={request.k}-limited event_phrase leg is used"
        )
    return members | full, None
