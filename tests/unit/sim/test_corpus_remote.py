"""``sim.corpus`` and a non-default lake (ADR-0015): a remote lake is refused, never replaced by
the local one; a ``file://`` lake elsewhere works. Hermetic (fake Pass 1 / Pass 2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Settings
from robosearch.sim.corpus import (
    CorpusError,
    build_corpus,
    corpus_fingerprint,
    corpus_manifest_path,
)
from tests.unit.sim.test_corpus import (
    Fakes,
    fake_corpus_config,
    fakes,
    template,
)

pytestmark = pytest.mark.unit

__all__ = ["fakes", "template"]

REMOTE = "s3://some-bucket/lake"


def _remote(data_dir: Path) -> Settings:
    return Settings(data_dir=data_dir, lake_uri=REMOTE, s3_endpoint_url="http://127.0.0.1:1")


def test_build_and_fingerprint_refuse_a_remote_lake_before_touching_anything(
    tmp_path: Path, fakes: Fakes
) -> None:
    settings = _remote(tmp_path / "data")
    config = fake_corpus_config(tmp_path, n_episodes=4, render_count=1)
    with pytest.raises(CorpusError, match="ADR-0015"):
        build_corpus(config, settings=settings)
    with pytest.raises(CorpusError, match="ADR-0015"):
        corpus_fingerprint("bench-fake", settings)
    assert fakes.calls == []
    assert not settings.lake_dir.exists() and not settings.runs_dir.exists()
    assert not corpus_manifest_path("bench-fake", settings).exists()


def test_a_corpus_built_locally_is_not_reported_for_a_remote_lake(
    tmp_path: Path, fakes: Fakes
) -> None:
    """The stored report describes the local lake: handing it out would silently use it."""
    local = Settings(data_dir=tmp_path / "data")
    config = fake_corpus_config(tmp_path, n_episodes=4, render_count=1)
    build_corpus(config, settings=local)
    for call in (
        lambda: build_corpus(config, settings=_remote(tmp_path / "data")),
        lambda: corpus_fingerprint("bench-fake", _remote(tmp_path / "data")),
    ):
        with pytest.raises(CorpusError, match="ADR-0015"):
            call()


def test_a_file_lake_elsewhere_gives_the_same_fingerprint(
    tmp_path: Path, template: EpisodeRecord, fakes: Fakes
) -> None:
    config = fake_corpus_config(tmp_path, n_episodes=4, render_count=1)
    default = build_corpus(config, settings=Settings(data_dir=tmp_path / "a"))
    moved = Settings(data_dir=tmp_path / "b", lake_uri=uri_from_local_path(tmp_path / "moved"))
    report = build_corpus(config, settings=moved)
    assert report.fingerprint == default.fingerprint
    assert (tmp_path / "moved" / "catalog" / "episodes.parquet").is_file()
    assert not moved.lake_dir.exists()
