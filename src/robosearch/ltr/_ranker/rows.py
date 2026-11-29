"""``FeatureLog`` rows of one pending query (built at flush time, off the scoring path)."""

from __future__ import annotations

from collections.abc import Mapping

from robosearch.ltr._ranker.pending import PendingQuery
from robosearch.schemas import FeatureLog

__all__ = ["build_feature_logs"]


def build_feature_logs(
    entry: PendingQuery, displayed_ranks: Mapping[str, int] | None
) -> list[FeatureLog]:
    """One ``FeatureLog`` per served candidate.

    ``rank_pre_postprocess`` is the 1-based served position; ``rank_displayed`` is the 1-based
    position in the displayed list, ``None`` for candidates NMS/MMR removed (or when ``finalize``
    never ran, ``displayed_ranks is None``). All rows carry the query's rerank timestamp.
    """
    shown = displayed_ranks or {}
    names = entry.feature_names
    logs: list[FeatureLog] = []
    for index, candidate_id in enumerate(entry.candidate_ids):
        values = entry.features[index].tolist()
        logs.append(
            FeatureLog(
                query_id=entry.query_id,
                ranking_profile=entry.profile,
                candidate_id=candidate_id,
                features=dict(zip(names, values, strict=True)),
                rank_pre_postprocess=index + 1,
                rank_displayed=shown.get(candidate_id),
                candidate=entry.inputs[index],
                model_version=entry.model_version,
                timestamp=entry.timestamp,
            )
        )
    return logs
