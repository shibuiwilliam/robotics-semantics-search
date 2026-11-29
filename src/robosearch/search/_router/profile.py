"""Ranking-profile choice from intent cues (CLAUDE.md 1.3). Scores are additive and explicit.

* ``sensor_anomaly_debug``: an ordered chain of >= 2 events, sensor-type event tokens (spike,
  slip, torque saturation, joint limit), sensor cue words, constraints on ``sensor_stats.*``.
* ``training_data_mining``: explicit training / dataset wording, diversity / cleanliness wording,
  stability constraints.
* ``sim_config_match``: explicit "same parameters" wording, value statements (``mass 2 kg``),
  and queries that are only ``params.*`` constraints with nothing descriptive.
* ``scene_discovery``: baseline; visual wording, descriptive content, failure descriptions.
Ties resolve in the configured priority order.
"""

from __future__ import annotations

from dataclasses import dataclass

from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.ltr import RankingProfile

from .config import ProfilesConfig
from .text import find_literal


@dataclass(frozen=True, slots=True)
class ProfileSignals:
    text: str  # normalized query
    event_tokens: tuple[PhysicsEventType, ...]
    ordered_chain_len: int
    constrained_quantities: frozenset[str]  # quantities with a hard or soft numeric constraint
    constrained_fields: frozenset[str]
    value_statements: int
    has_descriptive: bool  # objects, descriptors, unexplained words
    has_failure: bool  # failure mode / outcome mentions
    has_visual: bool
    has_non_param_filter: bool  # outcome, failure mode, ...
    has_param_structure: bool  # any robot / task / ctrl_mode / params.* constraint


def _count_cues(text: str, cues: tuple[str, ...]) -> int:
    return sum(1 for cue in cues if find_literal(text, cue))


def choose_profile(
    cfg: ProfilesConfig, default: RankingProfile, s: ProfileSignals
) -> tuple[RankingProfile, dict[RankingProfile, float]]:
    w = cfg.weights
    scores: dict[RankingProfile, float] = {p: 0.0 for p in RankingProfile}

    sensor = 0.0
    if s.ordered_chain_len >= 2:
        sensor += w["sequence_events"]
    sensor += w["sensor_event_token"] * len(set(s.event_tokens) & set(cfg.sensor_event_tokens))
    sensor += min(w["sensor_cue"] * _count_cues(s.text, cfg.cues.sensor), w["sensor_cue_cap"])
    n_sensor_fields = sum(1 for f in s.constrained_fields if f.startswith("sensor_stats."))
    sensor += min(w["sensor_stats_filter"] * n_sensor_fields, w["sensor_stats_cap"])
    scores[RankingProfile.sensor_anomaly_debug] = sensor

    train = w["train_explicit"] * _count_cues(s.text, cfg.cues.training_explicit)
    train += w["train_soft"] * _count_cues(s.text, cfg.cues.training_soft)
    if train > 0.0 and "stability" in s.constrained_quantities:
        train += w["train_stability"]
    scores[RankingProfile.training_data_mining] = train

    config = w["config_explicit"] * _count_cues(s.text, cfg.cues.config_explicit)
    if s.value_statements:
        config += w["config_value_statement"]
    pure_params = (
        s.has_param_structure
        and not s.has_descriptive
        and not s.has_non_param_filter
        and not s.event_tokens
        and not any(f.startswith("sensor_stats.") for f in s.constrained_fields)
        and sensor == 0.0
    )
    if pure_params:
        config += w["config_pure_params"]
    scores[RankingProfile.sim_config_match] = config

    scene = w["scene_visual"] if s.has_visual else 0.0
    scene += w["scene_descriptive"] if s.has_descriptive else 0.0
    scene += w["scene_failure"] if s.has_failure else 0.0
    scores[RankingProfile.scene_discovery] = scene
    scores[default] += cfg.scene_baseline  # the configured default profile wins ties at zero signal

    best = max(scores.values())
    for profile in cfg.priority:
        if scores[profile] == best:
            return profile, scores
    return default, scores  # pragma: no cover - priority covers every profile
