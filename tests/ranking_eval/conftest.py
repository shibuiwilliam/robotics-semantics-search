"""Marks for ``tests/ranking_eval`` (nothing else lives here).

``pyproject.toml`` (a single-writer hotspot) does not register ``ranking_eval`` yet, and
``--strict-markers`` is on, so the mark is registered here until the orchestrator adds it to the
``markers`` list. Real-data tests of this directory additionally carry ``models`` (they load the
real embedders; excluded by the default ``-m`` of ``addopts``, CLAUDE.md invariant 13) and must be
run under ``scripts/heavy_lock.py``.
"""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "ranking_eval: ranking / training-serving evaluation (tests/ranking_eval)",
    )
