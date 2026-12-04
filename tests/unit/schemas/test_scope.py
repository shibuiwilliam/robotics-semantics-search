"""Pin test for the G4 scope constants (ADR-0019 D-2)."""

from __future__ import annotations

import pytest

import robosearch.schemas as pkg
from robosearch.schemas import G4_PROFILES, RRF_ONLY_PROFILES, RankingProfile

pytestmark = pytest.mark.unit


def test_exact_contents() -> None:
    assert (RankingProfile.sensor_anomaly_debug,) == G4_PROFILES
    assert frozenset({RankingProfile.training_data_mining}) == RRF_ONLY_PROFILES


def test_container_types() -> None:
    assert isinstance(G4_PROFILES, tuple)
    assert isinstance(RRF_ONLY_PROFILES, frozenset)


def test_members_are_ranking_profiles() -> None:
    assert all(isinstance(p, RankingProfile) for p in G4_PROFILES)
    assert all(isinstance(p, RankingProfile) for p in RRF_ONLY_PROFILES)


def test_sets_are_disjoint() -> None:
    assert set(G4_PROFILES).isdisjoint(RRF_ONLY_PROFILES)
    assert len(set(G4_PROFILES)) == len(G4_PROFILES)


def test_names_exported() -> None:
    assert "G4_PROFILES" in pkg.__all__
    assert "RRF_ONLY_PROFILES" in pkg.__all__
    assert pkg.G4_PROFILES is G4_PROFILES
    assert pkg.RRF_ONLY_PROFILES is RRF_ONLY_PROFILES
