"""Fixtures shared by the sim unit tests."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _scratch_cwd(  # pyright: ignore[reportUnusedFunction]
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Run every sim unit test from a scratch cwd.

    MuJoCo appends warnings (NaN injection tests, GL warnings) to ``MUJOCO_LOG.TXT`` in the
    current directory and cannot be redirected, so they must not run from the repo root.
    """
    scratch: Path = tmp_path_factory.mktemp("cwd")
    monkeypatch.chdir(scratch)
    yield
