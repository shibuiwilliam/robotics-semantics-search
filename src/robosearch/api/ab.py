"""The A/B split of one profile between two rerankers (ADR-0013 D-11; ADR-0001: L6 wires).

An experiment is part of the promoted pointer. ``api/serving.py`` builds one ``LTRReranker`` per
arm and wraps both in :class:`AbReranker`. The arm of a query is a PURE function of the experiment
id and the server-generated query id (``schemas.feedback.assignment_bucket``): ``treatment`` iff the
bucket is below ``treatment_share_bp``. ``rerank``, ``finalize``, the response body and the recorded
``AssignmentRecord`` all recompute it, so no per-query routing state exists and nothing a client
sends can change it. The ``X-RoboSearch-Variant`` header is validated and echoed in the debug block,
never acted on.

Imports only L1 ``schemas`` and the L4 ``Reranker`` Protocol.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from robosearch.schemas import (
    AssignmentArm,
    AssignmentRecord,
    CandidatePayload,
    RankingProfile,
    assignment_bucket,
)
from robosearch.search.ranker import QueryContext, RerankedCandidate, Reranker

__all__ = [
    "VARIANT_HEADER",
    "VARIANT_PATTERN",
    "AbExperiment",
    "AbReranker",
    "Assignment",
    "assignment_of",
]

VARIANT_HEADER: Final[str] = "X-RoboSearch-Variant"
"""Request header naming a variant: validated and echoed, it never changes the assignment."""

VARIANT_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AbExperiment:
    """A loaded experiment. The versions are those the two arms really score with (``None``: the
    arm serves the RRF order); they are what an ``AssignmentRecord`` carries."""

    experiment_id: str
    treatment_share_bp: int
    control_model_version: str | None
    treatment_model_version: str | None


@dataclass(frozen=True, slots=True)
class Assignment:
    """The arm of one query under one experiment (derived, never stored)."""

    experiment: AbExperiment
    profile: RankingProfile
    query_id: str

    @property
    def bucket(self) -> int:
        return assignment_bucket(self.experiment.experiment_id, self.query_id)

    @property
    def arm(self) -> AssignmentArm:
        if self.bucket < self.experiment.treatment_share_bp:
            return AssignmentArm.treatment
        return AssignmentArm.control

    def record(self, timestamp: datetime) -> AssignmentRecord:
        """The L1 record (raises ``pydantic.ValidationError`` for ids the contract refuses)."""
        return AssignmentRecord(
            query_id=self.query_id,
            timestamp=timestamp,
            ranking_profile=self.profile,
            experiment_id=self.experiment.experiment_id,
            treatment_share_bp=self.experiment.treatment_share_bp,
            bucket=self.bucket,
            arm=self.arm,
            control_model_version=self.experiment.control_model_version,
            treatment_model_version=self.experiment.treatment_model_version,
        )


class AbReranker:
    """A ``Reranker`` over a treatment (base) and a control reranker.

    A profile in ``experiments`` is dispatched per query; every other profile is served by the
    treatment reranker. It holds no per-query state: ``finalize`` derives the arm again from the
    same ``(profile, query_id)``. :meth:`close` closes both rerankers.
    """

    def __init__(
        self,
        treatment: Reranker,
        control: Reranker,
        experiments: Mapping[RankingProfile, AbExperiment],
    ) -> None:
        self._treatment = treatment
        self._control = control
        self._experiments = dict(experiments)

    @property
    def treatment(self) -> Reranker:
        return self._treatment

    @property
    def control(self) -> Reranker:
        return self._control

    @property
    def experiments(self) -> Mapping[RankingProfile, AbExperiment]:
        return dict(self._experiments)

    def assignment(self, profile: RankingProfile, query_id: str) -> Assignment | None:
        """The assignment of a query, or ``None`` for a profile without an experiment."""
        experiment = self._experiments.get(profile)
        return None if experiment is None else Assignment(experiment, profile, query_id)

    def reranker_for(self, profile: RankingProfile, query_id: str) -> Reranker:
        assignment = self.assignment(profile, query_id)
        if assignment is not None and assignment.arm is AssignmentArm.control:
            return self._control
        return self._treatment

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        return self.reranker_for(ctx.plan.ranking_profile, ctx.query_id).rerank(ctx, candidates)

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        self.reranker_for(ctx.plan.ranking_profile, ctx.query_id).finalize(ctx, displayed_ids)

    def close(self) -> None:
        """Close both arms; the failure of one does not skip the other."""
        for reranker in (self._control, self._treatment):
            close = getattr(reranker, "close", None)
            if close is None:
                continue
            try:
                close()
            except Exception:
                _log.warning("error while closing an A/B arm", exc_info=True)


def assignment_of(reranker: Reranker, profile: RankingProfile, query_id: str) -> Assignment | None:
    """The assignment ``reranker`` serves a query under (``None``: it runs no experiment)."""
    if isinstance(reranker, AbReranker):
        return reranker.assignment(profile, query_id)
    return None
