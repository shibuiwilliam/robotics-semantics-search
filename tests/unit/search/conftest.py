"""Shared fixtures: one compiled router per test session (sudachi loads once)."""

from __future__ import annotations

import pytest

from robosearch.search.query_router import QueryRouter, default_router


@pytest.fixture(scope="session")
def router() -> QueryRouter:
    return default_router()
