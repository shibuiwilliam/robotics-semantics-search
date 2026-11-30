"""ADR-0015 data-lake binding of the annotate and index stage ledgers: the lake is that of the
STAGE's settings (never of the process-wide ones), and a mismatch is named for what it is."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from robosearch.pipeline._stage import open_stage_manifest
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import IndexBuildMismatchError, IndexReport, index_run
from robosearch.providers.base import Provider
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas import uri_from_local_path
from robosearch.settings import Settings, get_settings
from robosearch.storage.run_manifest import ConfigMismatchError, lake_identity, read_run_summary
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake

pytestmark = pytest.mark.unit

NAME = "lake-index"


def _other_lake(tmp_path: Path, tiny: TinyLake, data_dir: Path) -> Settings:
    """``data_dir`` using a lake that is not its default one (a copy of ``tiny``'s)."""
    copy = tmp_path / "second-lake"
    shutil.copytree(tiny.settings.lake_dir, copy)
    return Settings(data_dir=data_dir, lake_uri=uri_from_local_path(copy))


def _index(settings: Settings, **kwargs: Any) -> IndexReport:
    providers: dict[str, Provider] = {
        "text_embed": MockTextEmbedder(48),
        "ts_embed": MockTSEmbedder(32),
        "video_embed": MockImageTextEmbedder(64),
    }
    return index_run(RUN_ID, index_name=NAME, settings=settings, providers=providers, **kwargs)


def test_open_stage_manifest_binds_the_given_settings(tmp_path: Path) -> None:
    other = Settings(
        data_dir=tmp_path / "data", lake_uri=uri_from_local_path(tmp_path / "elsewhere")
    )
    assert lake_identity(other) is not None and lake_identity(get_settings()) is None
    open_stage_manifest(
        other.runs_dir, "s", "stage-x", {"k": 1}, max_attempts=2, settings=other
    ).close()
    meta = read_run_summary(other.runs_dir / "stage-x").meta
    assert meta.lake_sha256 == lake_identity(other)
    # re-opened under the same settings; refused under the process-wide (default) lake
    open_stage_manifest(
        other.runs_dir, "s", "stage-x", {"k": 1}, max_attempts=2, settings=other
    ).close()
    with pytest.raises(ConfigMismatchError, match="another data lake"):
        open_stage_manifest(other.runs_dir, "s", "stage-x", {"k": 1}, max_attempts=2)


def test_annotate_and_index_bind_their_ledgers_to_their_own_lake(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    settings = _other_lake(tmp_path, tiny, tmp_path / "other-data")
    first = annotate_run(RUN_ID, settings=settings)
    assert first.ok and first.annotated == 2
    ledgers = sorted(settings.runs_dir.glob(f"annotate-{RUN_ID}-*"))
    assert len(ledgers) == 1
    assert read_run_summary(ledgers[0]).meta.lake_sha256 == lake_identity(settings)
    assert annotate_run(RUN_ID, settings=settings).annotated == 0  # resumes under the same lake
    assert _index(settings).indexed == 2
    meta = read_run_summary(settings.runs_dir / f"index-{NAME}").meta
    assert meta.lake_sha256 == lake_identity(settings)
    assert _index(settings).skipped_done == 2


def test_another_lake_is_named_by_the_index_refusal_and_rebuild_accepts_it(
    tmp_path: Path,
) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    assert _index(tiny.settings).indexed == 2
    moved = _other_lake(tmp_path, tiny, tiny.settings.data_dir)
    with pytest.raises(IndexBuildMismatchError) as refused:
        _index(moved)
    message = str(refused.value)
    assert "another data lake" in message and "ROBOSEARCH_LAKE_URI" in message
    assert "embedding options" not in message and str(tmp_path) not in message
    assert isinstance(refused.value.__cause__, ConfigMismatchError)
    with pytest.raises(ConfigMismatchError, match="another data lake"):
        annotate_run(RUN_ID, settings=moved)
    rebuilt = _index(moved, rebuild=True)
    assert rebuilt.ok and rebuilt.indexed == 2


def test_a_changed_configuration_in_the_same_lake_is_still_reported_as_such(
    tmp_path: Path,
) -> None:
    from robosearch.pipeline._index.config import IndexerConfig, load_indexer_config

    tiny = make_lake(tmp_path, 2, rendered=())
    annotate_run(RUN_ID, settings=tiny.settings)
    assert _index(tiny.settings).ok
    base = load_indexer_config()
    changed: IndexerConfig = base.model_copy(update={"segment_types": base.segment_types[:1]})
    with pytest.raises(IndexBuildMismatchError, match="another configuration"):
        _index(tiny.settings, config=changed)
