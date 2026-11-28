"""Package skeleton smoke test."""

import os

import pytest


@pytest.mark.unit
def test_import_and_version() -> None:
    import robosearch

    assert isinstance(robosearch.__version__, str)
    assert robosearch.__version__


@pytest.mark.unit
def test_hermetic_env() -> None:
    assert os.environ["HF_HUB_OFFLINE"] == "1"
