"""Reciprocal-rank fusion of the recall legs (CLAUDE.md 3.2 step 3).

``rrf_score(d) = sum over the legs that returned d of  weight(leg) / (constant + rank_leg(d))``
with 1-based ranks (the spec's ``sum(1 / (60 + rank))``). Ranks inside a leg are COMPETITION ranks
("1224"): hits with equal scores share the best rank of their group, so the order of the
``segment_id`` (a ULID, i.e. creation time) cannot bias fusion. Pure and deterministic: the terms
are summed with :func:`math.fsum` (exactly rounded, independent of leg order), ties on the fused
score are broken by ascending ``segment_id`` AFTER scoring, and the per-leg bookkeeping (ranks,
raw scores, raw ``ScoredId.components``) is kept for the ``CandidatePayload``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from robosearch.schemas import ScoredId
from robosearch.schemas.channels import parse_leg_id

__all__ = ["FusedHit", "rrf_fuse"]


@dataclass(frozen=True, slots=True)
class FusedHit:
    """One fused candidate and what each leg said about it (keys are leg ids)."""

    segment_id: str
    rrf_score: float
    ranks: Mapping[str, int] = field(default_factory=lambda: {})
    scores: Mapping[str, float] = field(default_factory=lambda: {})
    components: Mapping[str, Mapping[str, float]] = field(default_factory=lambda: {})


def _ranked(hits: Sequence[ScoredId]) -> list[ScoredId]:
    """Leg hits in the backend contract order (score desc, id asc), first duplicate wins."""
    seen: set[str] = set()
    unique: list[ScoredId] = []
    for hit in sorted(hits, key=lambda h: (-h.score, h.segment_id)):
        if hit.segment_id not in seen:
            seen.add(hit.segment_id)
            unique.append(hit)
    return unique


def rrf_fuse(
    legs: Mapping[str, Sequence[ScoredId]],
    *,
    constant: float = 60.0,
    top_n: int,
    weights: Mapping[str, float] | None = None,
) -> list[FusedHit]:
    """Fuse ranked legs into the best ``top_n`` candidates, best first.

    ``legs`` maps a leg id (``channel`` or ``channel:vector_key``) to its hits. ``weights`` maps
    a CHANNEL name to a multiplier applied to every leg of that channel (default 1.0). The rank of
    a hit is ``1 + (number of distinct documents of the leg with a strictly greater score)``: a
    leg that is not perfectly sorted still ranks consistently, equal scores share a rank (so a
    4-hit leg scoring 5, 3, 3, 1 ranks 1, 2, 2, 4) and a repeated document keeps its best rank. A
    document in one leg only gets that leg's term. Output order: ``rrf_score`` desc, then
    ``segment_id`` asc.
    """
    if not (math.isfinite(constant) and constant > 0.0):
        raise ValueError(f"constant must be a positive finite number, got {constant}")
    if top_n < 0:
        raise ValueError(f"top_n must be >= 0, got {top_n}")
    channel_weight = dict(weights or {})
    terms: dict[str, list[float]] = {}
    ranks: dict[str, dict[str, int]] = {}
    scores: dict[str, dict[str, float]] = {}
    comps: dict[str, dict[str, dict[str, float]]] = {}
    for leg_id in sorted(legs):
        channel = str(parse_leg_id(leg_id)[0])
        weight = float(channel_weight.get(channel, 1.0))
        if not (math.isfinite(weight) and weight > 0.0):
            raise ValueError(f"weight of {channel} must be positive and finite, got {weight}")
        rank = 0
        previous: float | None = None
        for position, hit in enumerate(_ranked(legs[leg_id]), start=1):
            if previous is None or hit.score != previous:
                rank = position  # competition ranking: a tie group shares its best position
                previous = hit.score
            sid = hit.segment_id
            terms.setdefault(sid, []).append(weight / (constant + rank))
            ranks.setdefault(sid, {})[leg_id] = rank
            scores.setdefault(sid, {})[leg_id] = float(hit.score)
            if hit.components:
                comps.setdefault(sid, {})[leg_id] = {k: float(v) for k, v in hit.components.items()}
    fused = [
        FusedHit(
            segment_id=sid,
            rrf_score=math.fsum(t),
            ranks=ranks[sid],
            scores=scores[sid],
            components=comps.get(sid, {}),
        )
        for sid, t in terms.items()
    ]
    fused.sort(key=lambda h: (-h.rrf_score, h.segment_id))
    return fused[:top_n]
