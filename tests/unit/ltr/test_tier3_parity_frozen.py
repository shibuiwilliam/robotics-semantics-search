"""RV-5 F4: ``verify-features`` refuses the frozen ``bench-medium`` index by FILE IDENTITY and by
folded name, not by exact string (the reference machine's APFS volume is case-insensitive, so
``--index-name BENCH-MEDIUM`` would open ``data/index/bench-medium`` and take its writer lock).

Every index directory here lives under ``tmp_path``; nothing is opened (the opener fails the test
if it is reached)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._labels import tier3_parity
from robosearch.ltr._labels.tier3_parity import (
    frozen_index_refusal,
    open_training_index,
    verify_training_features,
)
from robosearch.ltr.retrain import main
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings

pytestmark = pytest.mark.unit

ANOMALY = RankingProfile.sensor_anomaly_debug
CANDIDATE = "20261129T000000000000Z-333333333333"


def _case_insensitive(directory: Path) -> bool:
    probe = directory / "case-probe"
    probe.mkdir()
    upper = directory / "CASE-PROBE"
    return upper.exists() and os.path.samefile(probe, upper)


def _no_fold(name: str) -> str:
    """Name folding switched off: only file identity can refuse a case variant."""
    return name


def _never_open(opened: list[str]) -> Any:
    def opener(settings: Settings, name: str) -> Any:
        opened.append(name)
        raise AssertionError("a frozen index must never be opened")

    return opener


def _settings_with_frozen_index(tmp_path: Path) -> Settings:
    settings = Settings(data_dir=tmp_path / "data")
    (settings.index_dir / "bench-medium").mkdir(parents=True)
    (settings.index_dir / "bench-medium-i2").mkdir()
    return settings


def _tree(settings: Settings) -> list[str]:
    return sorted(str(p.relative_to(settings.data_dir)) for p in settings.data_dir.rglob("*"))


@pytest.mark.parametrize(
    "name", ["BENCH-MEDIUM", "Bench-Medium", "bench-MEDIUM", f"{chr(0xFF42)}ench-medium"]
)
def test_case_and_compatibility_variants_of_a_frozen_name_are_refused(name: str) -> None:
    refusal = frozen_index_refusal(name)
    assert refusal is not None and "ADR-0019 D-1" in refusal


@pytest.mark.parametrize("name", ["BENCH-MEDIUM", "Bench-Medium"])
def test_verify_features_exits_2_on_a_case_variant_without_opening_the_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    settings = _settings_with_frozen_index(tmp_path)
    before = _tree(settings)
    opened: list[str] = []
    argv = ["verify-features", "--profile", ANOMALY.value, "--candidate", CANDIDATE]
    capsys.readouterr()
    assert (
        main([*argv, "--index-name", name], settings=settings, open_index=_never_open(opened)) == 2
    )
    assert "ADR-0019 D-1" in capsys.readouterr().err
    assert opened == [] and _tree(settings) == before


def test_an_alias_of_the_frozen_index_directory_is_refused_by_identity(tmp_path: Path) -> None:
    """A symlinked name that shares no letters with ``bench-medium`` is the same directory."""
    settings = _settings_with_frozen_index(tmp_path)
    (settings.index_dir / "innocent").symlink_to(
        settings.index_dir / "bench-medium", target_is_directory=True
    )
    assert frozen_index_refusal("innocent") is None  # by name alone it is an ordinary name
    refusal = frozen_index_refusal("innocent", index_dir=settings.index_dir)
    assert refusal is not None and "ADR-0019 D-1" in refusal
    opened: list[str] = []
    report = verify_training_features(
        settings, ANOMALY, CANDIDATE, index_name="innocent", open_index=_never_open(opened)
    )
    assert not report.ok and report.lineage_sha256 is None and report.rows_checked == 0
    assert any("ADR-0019 D-1" in p for p in report.problems), report.problems
    before = _tree(settings)
    argv = ["verify-features", "--profile", ANOMALY.value, "--candidate", CANDIDATE]
    assert (
        main([*argv, "--index-name", "innocent"], settings=settings, open_index=_never_open(opened))
        != 0
    )
    assert opened == [] and _tree(settings) == before


def test_identity_alone_refuses_a_case_variant_on_a_case_insensitive_volume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings_with_frozen_index(tmp_path)
    if not _case_insensitive(tmp_path):
        pytest.skip("tmp_path is on a case-sensitive volume: no case variant is the same file")
    assert os.path.samefile(
        settings.index_dir / "BENCH-MEDIUM", settings.index_dir / "bench-medium"
    )
    monkeypatch.setattr(tier3_parity, "_fold", _no_fold)
    assert frozen_index_refusal("BENCH-MEDIUM", index_dir=settings.index_dir) is not None


def test_a_case_variant_is_refused_on_a_case_sensitive_volume_too(tmp_path: Path) -> None:
    """Where ``BENCH-MEDIUM`` would be another directory, the folded name still refuses it."""
    settings = _settings_with_frozen_index(tmp_path)
    assert frozen_index_refusal("BENCH-MEDIUM", index_dir=settings.index_dir) is not None
    assert frozen_index_refusal("BENCH-MEDIUM", index_dir=tmp_path / "absent") is not None


def test_open_training_index_refuses_a_frozen_directory_before_reading_it(tmp_path: Path) -> None:
    settings = _settings_with_frozen_index(tmp_path)
    (settings.index_dir / "innocent").symlink_to(
        settings.index_dir / "bench-medium", target_is_directory=True
    )
    for name in ("bench-medium", "BENCH-MEDIUM", "innocent"):
        with pytest.raises(ValueError, match="frozen"), open_training_index(settings, name):
            pass


def test_legitimate_index_names_are_not_refused(tmp_path: Path) -> None:
    settings = _settings_with_frozen_index(tmp_path)
    (settings.index_dir / "default").mkdir()
    for name in ("bench-medium-i2", "default", "bench-medium-i3", "bench-small"):
        assert frozen_index_refusal(name) is None
        assert frozen_index_refusal(name, index_dir=settings.index_dir) is None
