"""``storage.catalog``: Parquet + DuckDB catalog of Tier-1 episodes and Tier-2 segments."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    FILTERABLE_FIELDS,
    EpisodeRecord,
    FailureMode,
    RangeFilter,
    SegmentDocument,
)
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.storage.catalog import (
    EPISODE_COLUMNS,
    SEGMENT_COLUMNS,
    Catalog,
    CatalogError,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import StorageError

pytestmark = pytest.mark.unit


def make_paths(tmp_path: Path, name: str = "lake") -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / name))


@pytest.fixture
def catalog(tmp_path: Path) -> Catalog:
    return Catalog(make_paths(tmp_path))


def clone_episode(base: EpisodeRecord, n: int, **updates: Any) -> EpisodeRecord:
    """A distinct valid episode: ULID ``...D{n:02d}`` (Crockford digits are valid)."""
    eid = f"{base.episode_id[:24]}{n:02d}"
    return EpisodeRecord.model_validate({**base.model_dump(), "episode_id": eid, **updates})


def in_filter(field: str, values: tuple[str | float, ...]) -> RangeFilter:
    """``RangeFilter`` with an ``in`` list (the alias is not a constructor keyword for pyright)."""
    return RangeFilter.model_validate({"field": field, "in": values})


def parquet_path(uri: str) -> Path:
    return local_path_from_uri(uri)


# ----------------------------------------------------------------------------- schema parity
def test_episode_columns_match_contract_row(fixture_episodes: list[EpisodeRecord]) -> None:
    assert set(EPISODE_COLUMNS) == set(fixture_episodes[0].to_catalog_row())
    assert len(set(EPISODE_COLUMNS)) == len(EPISODE_COLUMNS)


def test_segment_columns_cover_filter_whitelist() -> None:
    assert set(FILTERABLE_FIELDS) < set(SEGMENT_COLUMNS)
    assert "document_json" in SEGMENT_COLUMNS


# ----------------------------------------------------------------------------- empty catalog
def test_empty_catalog_reads_without_files(catalog: Catalog, tmp_path: Path) -> None:
    assert catalog.count_episodes() == 0
    assert catalog.count_segments() == 0
    assert catalog.query_episodes() == []
    assert catalog.query_segments() == []
    assert catalog.get_episode("01JDK3M9Q2R7T5V8X1ZB4C6D0A") is None
    assert catalog.get_segment("nope") is None
    assert not (tmp_path / "lake").exists()  # reading never creates anything


# ----------------------------------------------------------------------------- episodes
def test_append_and_roundtrip_episodes(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    assert catalog.append_episodes(fixture_episodes) == 3
    got = catalog.query_episodes()
    assert got == sorted(fixture_episodes, key=lambda e: e.episode_id)
    assert catalog.count_episodes() == 3
    for ep in fixture_episodes:
        assert catalog.get_episode(ep.episode_id) == ep
    assert parquet_path(catalog.paths.catalog_episodes()).is_file()


def test_episode_controller_params_roundtrip(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    ep = clone_episode(
        fixture_episodes[0],
        1,
        controller_params={"kp": 12.5, "waypoints": [[0.1, 0.2], [0.3, 0.4]], "tag": "x"},
        policy_checkpoint_uri=None,
    )
    catalog.append_episodes([ep])
    back = catalog.get_episode(ep.episode_id)
    assert back == ep
    assert back is not None and back.controller_params["waypoints"] == [[0.1, 0.2], [0.3, 0.4]]


def test_upsert_is_idempotent_and_last_write_wins(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog.append_episodes(fixture_episodes)
    catalog.append_episodes(fixture_episodes)  # exact re-append
    catalog.append_episodes(fixture_episodes[:1])
    assert catalog.count_episodes() == 3
    assert catalog.query_episodes() == sorted(fixture_episodes, key=lambda e: e.episode_id)

    changed = fixture_episodes[0].model_copy(update={"rendered": True, "total_energy_j": 123.5})
    catalog.append_episodes([changed])
    assert catalog.count_episodes() == 3
    assert catalog.get_episode(changed.episode_id) == changed


def test_duplicates_inside_one_batch_last_wins(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    first = fixture_episodes[0]
    second = first.model_copy(update={"total_energy_j": 999.0})
    assert catalog.append_episodes([first, second]) == 1
    assert catalog.count_episodes() == 1
    got = catalog.get_episode(first.episode_id)
    assert got is not None and got.total_energy_j == 999.0


def test_rows_are_ordered_by_id_regardless_of_insert_order(
    tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    a = Catalog(make_paths(tmp_path, "a"))
    b = Catalog(make_paths(tmp_path, "b"))
    a.append_episodes(fixture_episodes)
    for ep in reversed(fixture_episodes):
        b.append_episodes([ep])
    ids_a = [e.episode_id for e in a.query_episodes()]
    assert ids_a == sorted(ids_a)
    assert ids_a == [e.episode_id for e in b.query_episodes()]
    # physical row order in the Parquet file is the id order too (deterministic file content)
    with duckdb.connect(":memory:") as con:
        rows = con.execute(
            "SELECT episode_id FROM read_parquet(?)",
            [str(parquet_path(a.paths.catalog_episodes()))],
        ).fetchall()
    assert [r[0] for r in rows] == ids_a


def test_invalid_episode_rows_are_refused_and_nothing_written(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord], tmp_path: Path
) -> None:
    catalog.append_episodes(fixture_episodes[:1])
    before = parquet_path(catalog.paths.catalog_episodes()).read_bytes()
    bad = fixture_episodes[1].model_dump()
    bad["object_mass_kg"] = -1.0
    with pytest.raises(ValidationError):
        catalog.append_episodes([fixture_episodes[2], bad])  # one good row + one bad dict
    with pytest.raises(ValidationError):
        catalog.append_episodes([{"episode_id": "x"}])
    # bypassing validation with model_construct is caught too (rows are re-validated)
    constructed = fixture_episodes[1].model_copy(update={"run_id": ""})  # copy skips validation
    with pytest.raises(ValidationError):
        catalog.append_episodes([constructed])
    assert parquet_path(catalog.paths.catalog_episodes()).read_bytes() == before
    assert catalog.count_episodes() == 1


def test_dict_rows_are_validated_and_accepted(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog.append_episodes([fixture_episodes[0].model_dump()])
    assert catalog.get_episode(fixture_episodes[0].episode_id) == fixture_episodes[0]


def test_episode_filters_exact(catalog: Catalog, fixture_episodes: list[EpisodeRecord]) -> None:
    base = fixture_episodes[0]
    masses = [0.1, 0.5, 0.5000000001, 1.0, 2.0]
    eps = [
        clone_episode(
            base,
            i,
            object_mass_kg=m,
            robot_model="franka" if i % 2 == 0 else "ur5e",
            task_success=False,
            failure_mode=FailureMode.slip if i < 3 else FailureMode.drop,
            rendered=i == 4,
        )
        for i, m in enumerate(masses)
    ]
    catalog.append_episodes(eps)

    def ids(*filters: RangeFilter, **kw: Any) -> list[int]:
        return [int(e.episode_id[-2:]) for e in catalog.query_episodes(filters, **kw)]

    assert ids(RangeFilter(field="params.object_mass_kg", gte=0.5, lte=1.0)) == [1, 2, 3]
    assert ids(RangeFilter(field="params.object_mass_kg", gte=0.5000000001)) == [2, 3, 4]
    assert ids(RangeFilter(field="params.object_mass_kg", lte=0.5)) == [0, 1]
    assert ids(RangeFilter(field="params.object_mass_kg", eq=0.5)) == [1]
    assert ids(in_filter("params.object_mass_kg", (0.1, 2.0))) == [0, 4]
    assert ids(RangeFilter(field="params.robot_model", eq="ur5e")) == [1, 3]
    assert ids(in_filter("params.failure_mode", ("drop",))) == [3, 4]
    assert ids(
        RangeFilter(field="params.robot_model", eq="franka"),
        RangeFilter(field="params.failure_mode", eq="slip"),
    ) == [0, 2]
    assert ids(RangeFilter(field="params.task_success", eq=True)) == []
    assert ids(RangeFilter(field="params.task_success", eq=False)) == [0, 1, 2, 3, 4]
    assert ids(RangeFilter(field="episode_id", eq=eps[2].episode_id)) == [2]
    assert ids(rendered=True) == [4]
    assert ids(rendered=False, run_id=base.run_id) == [0, 1, 2, 3]
    assert ids(run_id="no-such-run") == []
    assert [e.episode_id for e in catalog.query_episodes(limit=2)] == [
        e.episode_id for e in eps[:2]
    ]
    assert catalog.count_episodes([RangeFilter(field="params.object_mass_kg", gte=1.0)]) == 2


def test_episode_filter_unknown_for_episodes_raises(catalog: Catalog) -> None:
    with pytest.raises(ValueError, match="episode"):
        catalog.query_episodes([RangeFilter(field="start_sec", gte=0.0)])
    with pytest.raises(ValueError, match="episode"):
        catalog.query_episodes([RangeFilter(field="sensor_stats.anomaly_score", gte=0.0)])
    with pytest.raises(ValueError):
        catalog.count_episodes([RangeFilter(field="phase_label", eq="APPROACH")])


def test_unknown_filter_field_raises_even_if_validation_bypassed(catalog: Catalog) -> None:
    rogue = RangeFilter.model_construct(field="params.x; DROP TABLE y", gte=1.0)
    with pytest.raises(ValueError, match="unknown filter field"):
        catalog.query_segments([rogue])
    with pytest.raises(ValueError, match="unknown filter field"):
        catalog.query_episodes([rogue])
    with pytest.raises(ValidationError):
        RangeFilter(field="params.nope", gte=1.0)


def test_delete_episode_removes_segments_too(
    catalog: Catalog,
    fixture_episodes: list[EpisodeRecord],
    fixture_segments: list[SegmentDocument],
) -> None:
    catalog.append_episodes(fixture_episodes)
    catalog.append_segments(fixture_segments)
    victim = fixture_episodes[0].episode_id
    n_seg = sum(1 for s in fixture_segments if s.episode_id == victim)
    assert n_seg > 0
    assert catalog.delete_episode(victim) == (1, n_seg)
    assert catalog.get_episode(victim) is None
    assert catalog.count_episodes() == 2
    assert catalog.count_segments() == len(fixture_segments) - n_seg
    assert catalog.segments_of(victim) == []
    assert catalog.delete_episode(victim) == (0, 0)  # idempotent
    with pytest.raises(ValueError, match="ULID"):
        catalog.delete_episode("not-a-ulid")


# ----------------------------------------------------------------------------- segments
def test_append_and_roundtrip_segments(
    catalog: Catalog, fixture_segments: list[SegmentDocument]
) -> None:
    assert catalog.append_segments(fixture_segments) == len(fixture_segments)
    got = catalog.query_segments()
    assert got == sorted(fixture_segments, key=lambda s: s.segment_id)
    one = fixture_segments[7]
    assert catalog.get_segment(one.segment_id) == one
    assert catalog.count_segments() == len(fixture_segments)


def test_segment_upsert_idempotent(
    catalog: Catalog, fixture_segments: list[SegmentDocument]
) -> None:
    catalog.append_segments(fixture_segments)
    catalog.append_segments(fixture_segments[:5])
    catalog.append_segments(fixture_segments)
    assert catalog.count_segments() == len(fixture_segments)
    edited = fixture_segments[0].model_copy(update={"auto_caption_en": "edited caption"})
    catalog.append_segments([edited])
    assert catalog.count_segments() == len(fixture_segments)
    got = catalog.get_segment(edited.segment_id)
    assert got is not None and got.auto_caption_en == "edited caption"


def test_segment_filters_match_python_reference(
    catalog: Catalog, fixture_segments: list[SegmentDocument]
) -> None:
    catalog.append_segments(fixture_segments)

    def ref(pred: Callable[[SegmentDocument], bool]) -> list[str]:
        return sorted(s.segment_id for s in fixture_segments if pred(s))

    def ids(*filters: RangeFilter) -> list[str]:
        return [s.segment_id for s in catalog.query_segments(filters)]

    f_force = RangeFilter(field="sensor_stats.peak_contact_force_n", gte=40.0)
    assert ids(f_force) == ref(lambda s: s.sensor_stats.peak_contact_force_n >= 40.0)

    # exact boundary semantics: a threshold equal to a stored value includes that row
    pivot = sorted(s.sensor_stats.peak_contact_force_n for s in fixture_segments)[10]
    assert ids(RangeFilter(field="sensor_stats.peak_contact_force_n", lte=pivot)) == ref(
        lambda s: s.sensor_stats.peak_contact_force_n <= pivot
    )
    assert ids(RangeFilter(field="sensor_stats.peak_contact_force_n", gte=pivot)) == ref(
        lambda s: s.sensor_stats.peak_contact_force_n >= pivot
    )

    assert ids(RangeFilter(field="params.failure_mode", eq="slip")) == ref(
        lambda s: s.params.failure_mode is FailureMode.slip
    )
    assert ids(in_filter("segment_type", ("sliding_2s", "event_phase"))) == ref(
        lambda s: s.segment_type.value in ("sliding_2s", "event_phase")
    )
    assert ids(RangeFilter(field="params.task_success", eq=False)) == ref(
        lambda s: not s.params.task_success
    )
    both = (
        RangeFilter(field="params.robot_model", eq="franka"),
        RangeFilter(field="start_sec", gte=1.0, lte=2.0),
    )
    assert ids(*both) == ref(
        lambda s: s.params.robot_model == "franka" and 1.0 <= s.start_sec <= 2.0
    )
    assert ids(RangeFilter(field="phase_label", eq="CONTACT")) == ref(
        lambda s: s.phase_label is not None and s.phase_label.value == "CONTACT"
    )
    assert ids(RangeFilter(field="episode_id", eq="01JDK3M9Q2R7T5V8X1ZB4C6D0A")) == ref(
        lambda s: s.episode_id == "01JDK3M9Q2R7T5V8X1ZB4C6D0A"
    )
    assert catalog.count_segments([f_force]) == len(ids(f_force))
    assert [s.segment_id for s in catalog.query_segments([f_force], limit=1)] == ids(f_force)[:1]
    assert len(ids(f_force)) > 0  # the query is not vacuous


def test_segments_of_episode(catalog: Catalog, fixture_segments: list[SegmentDocument]) -> None:
    catalog.append_segments(fixture_segments)
    eid = fixture_segments[0].episode_id
    got = catalog.segments_of(eid)
    assert [s.segment_id for s in got] == sorted(
        s.segment_id for s in fixture_segments if s.episode_id == eid
    )


def test_invalid_segment_rows_refused(
    catalog: Catalog, fixture_segments: list[SegmentDocument]
) -> None:
    catalog.append_segments(fixture_segments[:3])
    path = parquet_path(catalog.paths.catalog_segments())
    before = path.read_bytes()
    bad = fixture_segments[5].model_dump()
    bad["end_sec"] = bad["start_sec"]  # interval must be non-empty
    with pytest.raises(ValidationError):
        catalog.append_segments([fixture_segments[4], bad])
    constructed = fixture_segments[5].model_copy(update={"auto_caption_en": ""})
    with pytest.raises(ValidationError):
        catalog.append_segments([constructed])
    assert path.read_bytes() == before
    assert catalog.count_segments() == 3


# ----------------------------------------------------------------------------- files & locks
def test_atomic_replace_leaves_no_temp_files(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog.append_episodes(fixture_episodes)
    catalog.append_episodes(fixture_episodes[:1])
    names = sorted(p.name for p in parquet_path(catalog.paths.catalog_root()).iterdir())
    assert "episodes.parquet" in names
    assert not [n for n in names if n.endswith(".tmp")], names


def test_failed_write_keeps_previous_file_and_cleans_temp(
    catalog: Catalog,
    fixture_episodes: list[EpisodeRecord],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog.append_episodes(fixture_episodes[:2])
    path = parquet_path(catalog.paths.catalog_episodes())
    before = path.read_bytes()

    def boom(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        catalog.append_episodes(fixture_episodes[2:])
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert not [p for p in path.parent.iterdir() if p.name.endswith(".tmp")]
    assert catalog.count_episodes() == 2


def test_corrupt_parquet_is_a_catalog_error_not_silent_loss(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog.append_episodes(fixture_episodes[:1])
    path = parquet_path(catalog.paths.catalog_episodes())
    path.write_bytes(b"not a parquet file")
    with pytest.raises(CatalogError, match=r"episodes\.parquet"):
        catalog.count_episodes()
    with pytest.raises(CatalogError):
        catalog.append_episodes(fixture_episodes[1:2])
    assert path.read_bytes() == b"not a parquet file"  # never overwritten blindly


def test_foreign_schema_parquet_is_refused(
    catalog: Catalog, fixture_episodes: list[EpisodeRecord]
) -> None:
    path = parquet_path(catalog.paths.catalog_episodes())
    path.parent.mkdir(parents=True)
    with duckdb.connect(":memory:") as con:
        con.execute("CREATE TABLE t AS SELECT 1 AS episode_id")
        con.execute(f"COPY t TO '{path}' (FORMAT PARQUET)")
    with pytest.raises(CatalogError, match="columns"):
        catalog.append_episodes(fixture_episodes[:1])


def test_unsupported_catalog_scheme_is_a_storage_error() -> None:
    remote = LakePaths(root="gs://bucket/lake")
    with pytest.raises(StorageError, match="not supported"):
        Catalog(remote).count_episodes()


def test_catalog_path_with_spaces(tmp_path: Path, fixture_episodes: list[EpisodeRecord]) -> None:
    cat = Catalog(make_paths(tmp_path, "my lake é 'q'"))
    cat.append_episodes(fixture_episodes)
    assert cat.count_episodes() == 3


def test_two_catalog_handles_see_each_others_writes(
    tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    a = Catalog(make_paths(tmp_path))
    b = Catalog(make_paths(tmp_path))
    a.append_episodes(fixture_episodes[:1])
    b.append_episodes(fixture_episodes[1:])
    assert a.count_episodes() == 3
    assert b.count_episodes() == 3


# ----------------------------------------------------------------------------- concurrency
def _worker(args: tuple[str, str, list[int]]) -> int:
    """Child process: append one episode at a time (maximum lock contention)."""
    root_uri, base_json, numbers = args
    base = EpisodeRecord.model_validate_json(base_json)
    cat = Catalog(LakePaths(root=root_uri))
    written = 0
    for n in numbers:
        written += cat.append_episodes([clone_episode(base, n)])
    # every process also upserts the SAME id: last write wins, still exactly one row
    shared = clone_episode(base, 99, total_energy_j=float(numbers[0]))
    cat.append_episodes([shared])
    return written


def test_concurrent_append_from_four_processes_keeps_all_rows(
    tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    paths = make_paths(tmp_path)
    base_json = fixture_episodes[0].model_dump_json()
    jobs = [(paths.root, base_json, list(range(w * 10, w * 10 + 10))) for w in range(4)]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        written = list(pool.map(_worker, jobs))
    assert written == [10, 10, 10, 10]
    cat = Catalog(paths)
    ids = [e.episode_id[-2:] for e in cat.query_episodes()]
    assert len(ids) == 41  # 40 distinct + the shared one, no duplicates, none lost
    assert ids == sorted({f"{n:02d}" for n in [*range(40), 99]})
    shared = cat.get_episode(clone_episode(fixture_episodes[0], 99).episode_id)
    assert shared is not None and shared.total_energy_j in (0.0, 10.0, 20.0, 30.0)
    assert not [p for p in parquet_path(paths.catalog_root()).iterdir() if p.name.endswith(".tmp")]
