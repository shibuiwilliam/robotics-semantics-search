"""G4 scope constants (ADR-0019 D-2; user decision: mining leaves G4).

``training_data_mining`` is served by the default quality filter (``task_success = true``,
``physics_stability_score >= 0.8``) plus RRF; its model line is ended and it no longer takes
part in gate G4. ``G4_PROFILES`` lists the profiles for which G4 requires a retrained candidate
that passes the fresh-set conditions; ``RRF_ONLY_PROFILES`` lists the profiles that serve RRF
whatever the ship config and the pointer say, and for which model-producing commands refuse.
"""

from __future__ import annotations

from typing import Final

from .ltr import RankingProfile

G4_PROFILES: Final[tuple[RankingProfile, ...]] = (RankingProfile.sensor_anomaly_debug,)
RRF_ONLY_PROFILES: Final[frozenset[RankingProfile]] = frozenset(
    {RankingProfile.training_data_mining}
)
