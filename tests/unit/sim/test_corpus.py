"""Tests of ``sim.corpus`` (P1-12): benchmark corpus configs, fingerprint, resumable build.

Hermetic by construction: the build-orchestration tests replace ``run_pass1`` / ``run_pass2`` in
the ``corpus`` module with fakes that write a small synthetic lake (catalog rows + a few files per
episode) into ``tmp_path``. The single real end-to-end test (marker ``sim``: it spawns Pass 1
workers and renders through a real GL context) builds a 4-episode corpus twice into two fresh
data dirs and compares fingerprints; run it under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py -- \\
        uv run --no-sync pytest tests/unit/sim/test_corpus.py -q -p no:cacheprovider -m sim
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import pytest
import yaml
from pydantic import ValidationError

from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings
from robosearch.sim import corpus
from robosearch.sim.corpus import (
    DERIVED_EPISODE_DIRS,
    CorpusConfig,
    CorpusError,
    CorpusMismatchError,
    CorpusReport,
    build_corpus,
    check_balance,
    corpus_fingerprint,
    corpus_manifest_path,
    load_corpus_config,
)
from robosearch.sim.episode_ids import episode_id_for
from robosearch.sim.pass1_physics import Pass1Config, Pass1Summary
from robosearch.sim.pass2_render import Pass2Config, Pass2Summary
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths

pytestmark = pytest.mark.unit

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
CONFIG_DIR: Final[Path] = REPO_ROOT / "configs" / "sim"
BENCH: Final[tuple[tuple[str, int, int], ...]] = (
    ("bench-tiny", 20, 2),
    ("bench-small", 200, 20),
    ("bench-medium", 2000, 200),
)
ROBOTS: Final[tuple[str, ...]] = ("franka_panda", "ur5e_2f85")
TASKS: Final[tuple[str, ...]] = ("pick_and_place", "lift_and_hold_with_disturbance")


def _config_dict(
    name: str = "bench-test",
    *,
    n_episodes: int = 10,
    seed: int = 5,
    render_count: int | None = 2,
) -> dict[str, Any]:
    selection: dict[str, Any] = {"seed": 0}
    if render_count is None:
        selection["render_fraction"] = 0.10
    else:
        selection["render_count"] = render_count
    return {
        "name": name,
        "description": "unit-test corpus",
        "pass1": {
            "dr_spec": "configs/sim/dr/default.yaml",
            "robot_models": list(ROBOTS),
            "task_types": list(TASKS),
            "n_episodes": n_episodes,
            "run_seed": seed,
            "shard_size": 2,
            "catalog_batch_size": 4,
        },
        "pass2": {"selection": selection, "render": {"shard_episodes": 2}},
    }


def _write_config(directory: Path, data: Mapping[str, Any], file_name: str | None = None) -> Path:
    path = directory / (file_name or f"{data['name']}.yaml")
    path.write_text(yaml.safe_dump(dict(data)), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return path


# ------------------------------------------------------------------------------ bench configs
@pytest.mark.parametrize(("name", "n_episodes", "n_rendered"), BENCH)
def test_bench_configs_are_valid_seed_pinned_and_sized(
    name: str, n_episodes: int, n_rendered: int
) -> None:
    cfg = load_corpus_config(name)
    assert cfg.name == name
    assert cfg.description
    assert cfg.pass1.n_episodes == n_episodes
    assert cfg.pass1.robot_models == ROBOTS
    assert cfg.pass1.task_types == TASKS
    assert cfg.pass1.dr_spec_path().is_file()
    assert cfg.pass2.selection.render_fraction == pytest.approx(0.10)
    assert cfg.pass2.selection.render_count is None
    assert cfg.render_budget() == n_rendered
    raw = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw["pass1"]["run_seed"], int)  # pinned explicitly, not by a default


def test_bench_configs_have_distinct_seeds_and_hashes() -> None:
    cfgs = [load_corpus_config(n) for n, _, _ in BENCH]
    assert len({c.pass1.run_seed for c in cfgs}) == len(cfgs)
    assert len({c.config_sha256() for c in cfgs}) == len(cfgs)


@pytest.mark.parametrize(("name", "_n", "_r"), BENCH)
def test_bench_configs_are_pure_data(name: str, _n: int, _r: int) -> None:
    text = (CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8")
    assert "!!python" not in text and "!!" not in text
    loaded: object = yaml.safe_load(text)
    assert isinstance(loaded, dict)
    assert set(loaded) == {"name", "description", "pass1", "pass2"}  # type: ignore[arg-type]


def test_bench_corpus_configs_embed_the_existing_pass_models() -> None:
    cfg = load_corpus_config("bench-tiny")
    assert isinstance(cfg.pass1, Pass1Config)
    assert isinstance(cfg.pass2, Pass2Config)
    assert cfg.pass2.render.cameras == ("wrist_cam", "third_person_cam")
    assert cfg.pass2.render.fps == pytest.approx(30.0)


# ------------------------------------------------------------------------ name resolution
def test_name_and_path_resolve_to_the_same_config() -> None:
    by_name = load_corpus_config("bench-tiny")
    by_str = load_corpus_config(str(CONFIG_DIR / "bench-tiny.yaml"))
    by_path = load_corpus_config(CONFIG_DIR / "bench-tiny.yaml")
    assert by_name == by_str == by_path


def test_path_loading_uses_the_file_name_field(tmp_path: Path) -> None:
    path = _write_config(tmp_path, _config_dict("my-corpus"), "anything.yaml")
    assert load_corpus_config(path).name == "my-corpus"


def test_unknown_name_is_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        load_corpus_config("bench-nonexistent")


@pytest.mark.parametrize("bad", ["../bench-tiny", "bench tiny", "Bench-Tiny", "", "a/b", ".."])
def test_unsafe_names_are_rejected_not_resolved(bad: str) -> None:
    with pytest.raises((ValueError, FileNotFoundError)):
        load_corpus_config(bad)


def test_requested_name_must_match_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A corpus is its name: a "bench-x" file must not describe another corpus.
    monkeypatch.setattr(corpus, "CORPUS_CONFIG_DIR", tmp_path)
    _write_config(tmp_path, _config_dict("other-name"), "bench-x.yaml")
    with pytest.raises(ValueError, match="bench-x"):
        load_corpus_config("bench-x")
    _write_config(tmp_path, _config_dict("bench-y"), "bench-y.yaml")
    assert load_corpus_config("bench-y").name == "bench-y"  # names resolve in the config dir


# --------------------------------------------------------------------------- invalid configs
_DELETE: Final[object] = object()
INVALID_PATCHES: Final[tuple[tuple[str, tuple[str, ...], object], ...]] = (
    ("extra-key", ("extra_key",), 1),
    ("no-pass1", ("pass1",), _DELETE),
    ("no-pass2", ("pass2",), _DELETE),
    ("uppercase-name", ("name",), "Upper"),
    ("reserved-name", ("name",), "latest"),
    ("space-in-name", ("name",), "has space"),
    ("long-name", ("name",), "x" * 80),
    ("zero-episodes", ("pass1", "n_episodes"), 0),
    ("unknown-pass1-field", ("pass1", "bogus"), True),
    ("negative-seed", ("pass1", "run_seed"), -1),
    ("unknown-pass2-section", ("pass2", "bogus"), {}),
    ("fraction-and-count", ("pass2", "selection", "render_fraction"), 0.1),
    ("odd-width", ("pass2", "render", "width"), 321),
    ("no-selection", ("pass2", "selection"), _DELETE),
)


def _patch(data: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    node = data
    for key in path[:-1]:
        node = node[key]
    if value is _DELETE:
        del node[path[-1]]
    else:
        node[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [pytest.param(path, value, id=case) for case, path, value in INVALID_PATCHES],
)
def test_invalid_configs_are_rejected(tmp_path: Path, path: tuple[str, ...], value: object) -> None:
    data = _config_dict()  # render_count=2 present: the fraction patch makes both set
    _patch(data, path, value)
    with pytest.raises((ValueError, ValidationError)):
        load_corpus_config(_write_config(tmp_path, data, "bad.yaml"))


def test_non_mapping_yaml_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_corpus_config(path)


def test_config_is_frozen() -> None:
    cfg = load_corpus_config("bench-tiny")
    with pytest.raises(ValidationError):
        cfg.name = "other"  # type: ignore[misc]


# ------------------------------------------------------------------------------ config hash
def test_config_hash_tracks_what_is_generated_not_how(tmp_path: Path) -> None:
    base = load_corpus_config(_write_config(tmp_path, _config_dict()))
    again = load_corpus_config(_write_config(tmp_path, _config_dict()))
    assert base.config_sha256() == again.config_sha256()
    assert len(base.config_sha256()) == 64

    # what: seed, size, render budget, resolution
    for changed in (
        _config_dict(seed=6),
        _config_dict(n_episodes=11),
        _config_dict(render_count=3),
        _config_dict("bench-other"),
    ):
        assert load_corpus_config(_write_config(tmp_path, changed)).config_sha256() != (
            base.config_sha256()
        )
    wide = _config_dict()
    wide["pass2"]["render"]["width"] = 640
    assert load_corpus_config(_write_config(tmp_path, wide)).config_sha256() != base.config_sha256()

    # how: worker counts and batch sizes only
    how = _config_dict()
    how["pass1"]["workers"] = 3
    how["pass1"]["catalog_batch_size"] = 7
    how["pass2"]["render"]["workers"] = 2
    how["pass2"]["render"]["max_workers"] = 4
    assert load_corpus_config(_write_config(tmp_path, how)).config_sha256() == base.config_sha256()


# --------------------------------------------------------------------------- balance logic
@pytest.mark.parametrize(
    ("n", "successes", "modes", "expected"),
    [
        (100, 55, {"none": 55, "slip": 20, "drop": 10, "collision": 10, "timeout": 5}, True),
        (100, 30, {"none": 30, "slip": 30, "drop": 20, "collision": 20}, True),  # lower bound
        (100, 80, {"none": 80, "slip": 5, "drop": 5, "collision": 10}, True),  # upper + 5% bounds
        (100, 29, {"none": 29, "slip": 40, "drop": 31}, False),  # success too low
        (100, 81, {"none": 81, "slip": 9, "drop": 10}, False),  # success too high
        (100, 55, {"none": 55, "slip": 4, "drop": 30, "collision": 11}, False),  # slip < 5%
        (100, 55, {"none": 55, "slip": 30, "drop": 4, "collision": 11}, False),  # drop < 5%
        (100, 55, {"none": 55, "slip": 20, "drop": 10, "divergence": 1, "collision": 14}, False),
        (100, 55, {"none": 55, "slip": 45}, False),  # no drop at all
        (0, 0, {}, False),  # empty corpus is never "balanced"
        (20, 11, {"none": 11, "slip": 5, "drop": 4}, True),
        (20, 11, {"none": 11, "slip": 9}, False),
    ],
)
def test_check_balance(n: int, successes: int, modes: Mapping[str, int], expected: bool) -> None:
    assert check_balance(n, successes, modes) is expected


# ------------------------------------------------------------------------- synthetic lake
def _settings(tmp_path: Path, name: str = "data") -> Settings:
    return Settings(data_dir=tmp_path / name, workers=1)


_MODES: Final[tuple[tuple[bool, FailureMode], ...]] = (
    (True, FailureMode.none),
    (False, FailureMode.slip),
    (True, FailureMode.none),
    (False, FailureMode.drop),
    (True, FailureMode.none),
    (False, FailureMode.collision),
)


def make_records(
    template: EpisodeRecord, run_id: str, n: int, seed: int, paths: LakePaths
) -> list[EpisodeRecord]:
    out: list[EpisodeRecord] = []
    for i in range(n):
        eid = episode_id_for(seed, i, 1_764_288_000_000)
        success, mode = _MODES[i % len(_MODES)]
        out.append(
            template.model_copy(
                update={
                    "episode_id": eid,
                    "run_id": run_id,
                    "random_seed": seed * 1000 + i,
                    "mjcf_uri": paths.mjcf(eid),
                    "task_success": success,
                    "failure_mode": mode,
                    "rendered": False,
                    "object_mass_kg": 0.1 + 0.01 * i,
                }
            )
        )
    return out


def write_episode_files(
    paths: LakePaths, record: EpisodeRecord, *, rendered_files: bool = False
) -> None:
    base = local_path_from_uri(paths.episode_dir(record.episode_id))
    (base / "telemetry.zarr" / "qpos").mkdir(parents=True, exist_ok=True)
    salt = record.episode_id.encode()
    (base / "telemetry.zarr" / ".zgroup").write_bytes(b'{"zarr_format": 2}')
    (base / "telemetry.zarr" / "qpos" / ".zarray").write_bytes(b"zarray" + salt)
    (base / "telemetry.zarr" / "qpos" / "0.0").write_bytes(salt * 40)
    (base / "model.xml").write_bytes(b"<mujoco/>" + salt)
    (base / "ground_truth.json").write_bytes(b'{"events": []}')
    if rendered_files:
        (base / "wrist_cam.mp4").write_bytes(b"mp4" + salt * 10)
        (base / "wrist_cam_depth.zarr").mkdir(exist_ok=True)
        (base / "wrist_cam_depth.zarr" / "0").write_bytes(b"d" * 30)
        (base / "wrist_cam_seg.zarr").mkdir(exist_ok=True)
        (base / "wrist_cam_seg.zarr" / "0").write_bytes(b"s" * 20)


@pytest.fixture
def template(fixture_episodes: list[EpisodeRecord]) -> EpisodeRecord:
    return fixture_episodes[0]


def seed_lake(
    settings: Settings, template: EpisodeRecord, run_id: str = "bench-fp", n: int = 3
) -> list[EpisodeRecord]:
    paths = LakePaths.from_settings(settings)
    records = make_records(template, run_id, n, 11, paths)
    Catalog(paths).append_episodes(records)
    for rec in records:
        write_episode_files(paths, rec)
    return records


# ------------------------------------------------------------------------------ fingerprint
def test_fingerprint_is_stable_and_hex(tmp_path: Path, template: EpisodeRecord) -> None:
    st = _settings(tmp_path)
    seed_lake(st, template)
    first = corpus_fingerprint("bench-fp", st)
    assert len(first) == 64 and int(first, 16) >= 0
    assert corpus_fingerprint("bench-fp", st) == first


def test_fingerprint_ignores_the_data_dir_location(tmp_path: Path, template: EpisodeRecord) -> None:
    a, b = _settings(tmp_path, "data-a"), _settings(tmp_path / "deeper", "data-b")
    seed_lake(a, template)
    seed_lake(b, template)
    rows_a = Catalog(LakePaths.from_settings(a)).query_episodes(run_id="bench-fp")
    rows_b = Catalog(LakePaths.from_settings(b)).query_episodes(run_id="bench-fp")
    assert rows_a[0].mjcf_uri != rows_b[0].mjcf_uri  # the raw rows legitimately differ (B-12)
    assert corpus_fingerprint("bench-fp", a) == corpus_fingerprint("bench-fp", b)


def test_fingerprint_changes_when_a_stored_byte_flips(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    before = corpus_fingerprint("bench-fp", st)
    paths = LakePaths.from_settings(st)
    chunk = local_path_from_uri(paths.telemetry_zarr(records[1].episode_id)) / "qpos" / "0.0"
    data = bytearray(chunk.read_bytes())
    data[7] ^= 0x01
    chunk.write_bytes(bytes(data))
    assert corpus_fingerprint("bench-fp", st) != before


def test_fingerprint_changes_when_a_row_changes(tmp_path: Path, template: EpisodeRecord) -> None:
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    before = corpus_fingerprint("bench-fp", st)
    changed = records[0].model_copy(update={"object_mass_kg": records[0].object_mass_kg + 0.5})
    Catalog(LakePaths.from_settings(st)).append_episodes([changed])
    assert corpus_fingerprint("bench-fp", st) != before


def test_fingerprint_changes_when_the_rendered_flag_flips(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    before = corpus_fingerprint("bench-fp", st)
    Catalog(LakePaths.from_settings(st)).append_episodes(
        [records[0].model_copy(update={"rendered": True})]
    )
    assert corpus_fingerprint("bench-fp", st) != before


def test_fingerprint_sees_added_removed_and_renamed_files(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    base = corpus_fingerprint("bench-fp", st)
    ep_dir = local_path_from_uri(LakePaths.from_settings(st).episode_dir(records[2].episode_id))

    extra = ep_dir / "wrist_cam.mp4"
    extra.write_bytes(b"video")
    added = corpus_fingerprint("bench-fp", st)
    assert added != base

    renamed = ep_dir / "third_person_cam.mp4"
    extra.rename(renamed)
    assert corpus_fingerprint("bench-fp", st) not in {base, added}

    renamed.unlink()
    assert corpus_fingerprint("bench-fp", st) == base


def test_fingerprint_is_independent_of_row_insertion_order(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    a, b = _settings(tmp_path, "data-a"), _settings(tmp_path, "data-b")
    seed_lake(a, template)
    paths_b = LakePaths.from_settings(b)
    records = make_records(template, "bench-fp", 3, 11, paths_b)
    cat = Catalog(paths_b)
    for rec in reversed(records):
        cat.append_episodes([rec])
        write_episode_files(paths_b, rec)
    assert corpus_fingerprint("bench-fp", a) == corpus_fingerprint("bench-fp", b)


def _v3_layout(st: Settings, records: list[EpisodeRecord]) -> Path:
    """Add the real Zarr v3 files (``zarr.json``, ``c/0/0`` chunks) to the first episode."""
    base = local_path_from_uri(LakePaths.from_settings(st).telemetry_zarr(records[0].episode_id))
    (base / "qpos" / "c" / "0").mkdir(parents=True, exist_ok=True)
    (base / "qpos" / "c" / "0" / "0").write_bytes(b"\x01" * 64)
    (base / "qpos" / "zarr.json").write_bytes(b'{"zarr_format": 3, "node_type": "array"}')
    (base / "zarr.json").write_bytes(b'{"zarr_format": 3, "node_type": "group"}')
    return base


@pytest.mark.parametrize(
    "relative", ["qpos/c/0/0", "qpos/zarr.json", "zarr.json", "../ground_truth.json"]
)
def test_fingerprint_sees_a_flipped_byte_in_every_kind_of_stored_file(
    tmp_path: Path, template: EpisodeRecord, relative: str
) -> None:
    """Kills: ignoring all telemetry chunk files (M7) or all ``*.json`` files (M2)."""
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    base = _v3_layout(st, records)
    before = corpus_fingerprint("bench-fp", st)
    target = (base / relative).resolve()
    data = bytearray(target.read_bytes())
    data[3] ^= 0x01
    target.write_bytes(bytes(data))
    assert corpus_fingerprint("bench-fp", st) != before


def test_fingerprint_changes_when_task_success_flips(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    """Kills: dropping ``task_success`` from the hashed catalog row (M6)."""
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    before = corpus_fingerprint("bench-fp", st)
    Catalog(LakePaths.from_settings(st)).append_episodes(
        [records[0].model_copy(update={"task_success": not records[0].task_success})]
    )
    assert corpus_fingerprint("bench-fp", st) != before


def test_fingerprint_ignores_temp_directories_and_files_of_killed_workers(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    """A resumed build (leftover ``.<8 hex>.tmp`` dirs) fingerprints like a clean one."""
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    base = corpus_fingerprint("bench-fp", st)
    ep_dir = local_path_from_uri(LakePaths.from_settings(st).episode_dir(records[1].episode_id))
    for host in (ep_dir, ep_dir / "telemetry.zarr", ep_dir / "telemetry.zarr" / "qpos"):
        stale = host / ".deadbeef.tmp"
        stale.mkdir()
        (stale / "zarr.json").write_bytes(b"partial")
        (stale / "c").mkdir()
        (stale / "c" / "0").write_bytes(b"x")
        (host / ".cafe0123.tmp").write_bytes(b"temp file")
    assert corpus_fingerprint("bench-fp", st) == base


def _add_derived_data(ep_dir: Path) -> None:
    (ep_dir / "er").mkdir()
    (ep_dir / "er" / "x.json").write_bytes(b'{"partition": "p"}')
    (ep_dir / "er_frames" / "cam" / "deep").mkdir(parents=True)
    (ep_dir / "er_frames" / "cam" / "meta.json").write_bytes(b"{}")
    (ep_dir / "er_frames" / "cam" / "deep" / "0.jpg").write_bytes(b"jpeg")


def test_fingerprint_and_bytes_ignore_the_derived_er_entries(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    """ER records and keyframe sets (ADR-0023 D-5) never change a legacy corpus fingerprint."""
    assert frozenset({"er", "er_frames"}) == DERIVED_EPISODE_DIRS
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    paths = LakePaths.from_settings(st)
    base = corpus_fingerprint("bench-fp", st)
    ep_dir = local_path_from_uri(paths.episode_dir(records[1].episode_id))
    bytes_before = corpus._episode_bytes(paths, records[1].episode_id)  # pyright: ignore[reportPrivateUsage]
    _add_derived_data(ep_dir)
    assert corpus_fingerprint("bench-fp", st) == base
    assert corpus._episode_bytes(paths, records[1].episode_id) == bytes_before  # pyright: ignore[reportPrivateUsage]
    # also when every episode has them
    for rec in records:
        other = local_path_from_uri(paths.episode_dir(rec.episode_id))
        if not (other / "er").exists():
            _add_derived_data(other)
    assert corpus_fingerprint("bench-fp", st) == base


def test_fingerprint_still_hashes_er_named_entries_below_the_top_level(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    paths = LakePaths.from_settings(st)
    base = corpus_fingerprint("bench-fp", st)
    ep_dir = local_path_from_uri(paths.episode_dir(records[0].episode_id))
    nested = ep_dir / "video" / "er"
    nested.mkdir(parents=True)
    (nested / "a.bin").write_bytes(b"a")
    with_nested = corpus_fingerprint("bench-fp", st)
    assert with_nested != base
    deeper = ep_dir / "telemetry.zarr" / "er_frames"
    deeper.mkdir()
    (deeper / "b.bin").write_bytes(b"b")
    assert corpus_fingerprint("bench-fp", st) not in {base, with_nested}
    # byte accounting of a stored array tree named "er" is not skipped either
    sizes = corpus._episode_bytes(paths, records[0].episode_id)  # pyright: ignore[reportPrivateUsage]
    assert sizes["telemetry"] >= len(b"b")


def test_derived_dirs_do_not_change_the_temp_entry_rules(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    st = _settings(tmp_path)
    records = seed_lake(st, template)
    base = corpus_fingerprint("bench-fp", st)
    ep_dir = local_path_from_uri(LakePaths.from_settings(st).episode_dir(records[2].episode_id))
    _add_derived_data(ep_dir)
    (ep_dir / ".deadbeef.tmp").mkdir()
    (ep_dir / ".deadbeef.tmp" / "x").write_bytes(b"x")
    (ep_dir / ".cafe0123.tmp").write_bytes(b"t")
    (ep_dir / ".DS_Store").write_bytes(b"ds")
    assert corpus_fingerprint("bench-fp", st) == base
    (ep_dir / "notes.tmp").write_bytes(b"not an atomic temp name")  # still hashed
    assert corpus_fingerprint("bench-fp", st) != base


def test_fingerprint_ignores_other_runs_and_temp_files(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    st = _settings(tmp_path)
    seed_lake(st, template)
    base = corpus_fingerprint("bench-fp", st)
    paths = LakePaths.from_settings(st)
    other = make_records(template, "other-run", 2, 99, paths)
    Catalog(paths).append_episodes(other)
    for rec in other:
        write_episode_files(paths, rec)
    assert corpus_fingerprint("bench-fp", st) == base


def test_fingerprint_without_episodes_or_with_missing_files_raises(
    tmp_path: Path, template: EpisodeRecord
) -> None:
    st = _settings(tmp_path)
    with pytest.raises(CorpusError, match="no episodes"):
        corpus_fingerprint("bench-fp", st)
    records = seed_lake(st, template)
    ep_dir = local_path_from_uri(LakePaths.from_settings(st).episode_dir(records[0].episode_id))
    for child in sorted(ep_dir.rglob("*"), reverse=True):
        child.unlink() if child.is_file() else child.rmdir()
    ep_dir.rmdir()
    with pytest.raises(CorpusError, match="missing"):
        corpus_fingerprint("bench-fp", st)


def test_fingerprint_rejects_unsafe_names(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        corpus_fingerprint("../x", _settings(tmp_path))


# ---------------------------------------------------------------------- fake build harness
class Fakes:
    """Replacement stages: Pass 1 seeds the synthetic lake, Pass 2 marks ``render_count`` rows."""

    def __init__(self, template: EpisodeRecord) -> None:
        self.template = template
        self.calls: list[str] = []
        self.pass1_fail = False
        self.pass2_fail = False

    def run_pass1(
        self,
        config: Pass1Config,
        *,
        run_id: str | None = None,
        settings: Settings | None = None,
        progress: Any = None,
        **_: Any,
    ) -> Pass1Summary:
        assert run_id is not None and settings is not None
        self.calls.append("pass1")
        paths = LakePaths.from_settings(settings)
        records = make_records(self.template, run_id, config.n_episodes, config.run_seed, paths)
        if self.pass1_fail:
            return self._summary1(config, run_id, done=0, failed=["shard-000000"])
        Catalog(paths).append_episodes(records)
        for rec in records:
            write_episode_files(paths, rec)
        if progress is not None:
            from robosearch.sim.pass1_physics import Pass1Progress

            progress(
                Pass1Progress(
                    shards_total=1,
                    shards_done=1,
                    shards_failed=0,
                    episodes_done=len(records),
                    last_shard_id="shard-000000",
                )
            )
        return self._summary1(config, run_id, done=len(records), failed=[])

    @staticmethod
    def _summary1(
        config: Pass1Config, run_id: str, *, done: int, failed: list[str]
    ) -> Pass1Summary:
        return Pass1Summary(
            run_id=run_id,
            n_episodes=config.n_episodes,
            shards_total=1,
            shards_done=1 - len(failed),
            failed_shards=failed,
            skipped_shards=[],
            episodes_done=done,
            episodes_run=done,
            episodes_recovered=0,
            failures_by_mode={},
            bytes_written=0,
            wall_sec=0.25,
            sec_per_episode=None,
            episodes_per_hour=None,
            workers=1,
        )

    def run_pass2(
        self,
        config: Pass2Config,
        *,
        run_id: str,
        settings: Settings | None = None,
        **_: Any,
    ) -> Pass2Summary:
        assert settings is not None
        self.calls.append("pass2")
        paths = LakePaths.from_settings(settings)
        cat = Catalog(paths)
        rows = cat.query_episodes(run_id=run_id)
        assert len(rows) > 0, "Pass 2 must run after Pass 1's catalog append"
        want = config.selection.render_count or 0
        already = [r for r in rows if r.rendered]
        todo = [r for r in rows if not r.rendered][: max(0, want - len(already))]
        rendered: list[str] = []
        failed: dict[str, str] = {}
        for rec in todo:
            if self.pass2_fail:
                failed[rec.episode_id] = "boom"
                continue
            write_episode_files(paths, rec, rendered_files=True)
            cat.append_episodes([rec.model_copy(update={"rendered": True})])
            rendered.append(rec.episode_id)
        return Pass2Summary(
            run_id=run_id,
            selected=len(todo),
            rendered=tuple(rendered),
            skipped_rendered=len(already),
            skipped_diverged=0,
            skipped_missing=0,
            skipped_not_claimable=0,
            failed=failed,
            unprocessed=(),
            shard_reports=(),
            workers=1,
            n_shards=1,
            frames=0,
            wall_sec=0.5,
            mp4_bytes=0,
            depth_bytes=0,
            seg_bytes=0,
            max_ts_error_sec=0.0,
        )


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch, template: EpisodeRecord) -> Fakes:
    f = Fakes(template)
    monkeypatch.setattr(corpus, "run_pass1", f.run_pass1)
    monkeypatch.setattr(corpus, "run_pass2", f.run_pass2)
    return f


def tree_digest(root: Path) -> str:
    """sha256 over (relative path, bytes) of every file below ``root``."""
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(str(path.relative_to(root)).encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def fake_corpus_config(tmp_path: Path, **kwargs: Any) -> Path:
    return _write_config(tmp_path, _config_dict("bench-fake", **kwargs))


# -------------------------------------------------------------------------------- build flow
def test_build_runs_pass1_then_pass2_and_reports(
    tmp_path: Path, fakes: Fakes, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = fake_corpus_config(tmp_path, n_episodes=12, render_count=3)
    st = _settings(tmp_path)
    messages: list[str] = []
    report = build_corpus(cfg_path, settings=st, progress=messages.append)

    assert fakes.calls == ["pass1", "pass2"]
    assert messages and all(isinstance(m, str) for m in messages)
    assert report.name == "bench-fake"
    assert report.n_episodes == 12
    assert report.n_rendered == 3
    assert report.n_success == 6  # every other episode succeeds in the fake outcome cycle
    assert report.success_rate == pytest.approx(0.5)
    assert report.failure_modes == {"collision": 2, "drop": 2, "none": 6, "slip": 2}
    assert report.balance_ok is True
    assert report.pass1_wall_sec == pytest.approx(0.25)
    assert report.pass2_wall_sec == pytest.approx(0.5)
    assert report.telemetry_bytes > 0
    assert report.video_bytes > 0 and report.depth_bytes > 0 and report.seg_bytes > 0
    assert report.telemetry_bytes_per_episode == pytest.approx(report.telemetry_bytes / 12)
    assert report.video_bytes_per_rendered_episode == pytest.approx(report.video_bytes / 3)
    assert report.fingerprint == corpus_fingerprint("bench-fake", st)
    assert report.config_sha256 == load_corpus_config(cfg_path).config_sha256()
    assert corpus_manifest_path("bench-fake", st).is_file()
    # the corpus name is the Pass 1 run id and the identity of the catalog rows
    rows = Catalog(LakePaths.from_settings(st)).query_episodes(run_id="bench-fake")
    assert len(rows) == 12


def test_second_build_is_a_noop_and_changes_no_bytes(tmp_path: Path, fakes: Fakes) -> None:
    cfg_path = fake_corpus_config(tmp_path, n_episodes=12, render_count=3)
    st = _settings(tmp_path)
    first = build_corpus(cfg_path, settings=st)
    before = tree_digest(st.data_dir)
    manifest_bytes = corpus_manifest_path("bench-fake", st).read_bytes()
    fakes.calls.clear()

    second = build_corpus(cfg_path, settings=st)

    assert fakes.calls == []  # neither stage ran
    assert second == first
    assert tree_digest(st.data_dir) == before
    assert corpus_manifest_path("bench-fake", st).read_bytes() == manifest_bytes


def test_build_resumes_when_the_manifest_is_missing_or_the_lake_incomplete(
    tmp_path: Path, fakes: Fakes
) -> None:
    cfg_path = fake_corpus_config(tmp_path, n_episodes=12, render_count=3)
    st = _settings(tmp_path)
    first = build_corpus(cfg_path, settings=st)
    fingerprint = first.fingerprint

    # interrupted before the manifest was written: stages run again (no-ops in a real lake)
    corpus_manifest_path("bench-fake", st).unlink()
    fakes.calls.clear()
    again = build_corpus(cfg_path, settings=st)
    assert fakes.calls == ["pass1", "pass2"]
    assert again.fingerprint == fingerprint

    # catalog lost a render flag after the manifest was written: the manifest no longer proves it
    cat = Catalog(LakePaths.from_settings(st))
    rec = cat.query_episodes(run_id="bench-fake", rendered=True)[0]
    cat.append_episodes([rec.model_copy(update={"rendered": False})])
    fakes.calls.clear()
    build_corpus(cfg_path, settings=st)
    assert fakes.calls == ["pass1", "pass2"]


def test_build_with_a_changed_config_is_refused(tmp_path: Path, fakes: Fakes) -> None:
    st = _settings(tmp_path)
    build_corpus(fake_corpus_config(tmp_path, n_episodes=12, render_count=3), settings=st)
    fakes.calls.clear()
    other = fake_corpus_config(tmp_path, n_episodes=12, render_count=3, seed=6)
    with pytest.raises(CorpusMismatchError):
        build_corpus(other, settings=st)
    assert fakes.calls == []


def test_failed_pass1_raises_and_writes_no_manifest(tmp_path: Path, fakes: Fakes) -> None:
    fakes.pass1_fail = True
    st = _settings(tmp_path)
    with pytest.raises(CorpusError, match="Pass 1"):
        build_corpus(fake_corpus_config(tmp_path, n_episodes=4, render_count=1), settings=st)
    assert fakes.calls == ["pass1"]  # Pass 2 never starts on a broken Pass 1
    assert not corpus_manifest_path("bench-fake", st).exists()


def test_failed_pass2_raises_and_writes_no_manifest(tmp_path: Path, fakes: Fakes) -> None:
    fakes.pass2_fail = True
    st = _settings(tmp_path)
    with pytest.raises(CorpusError, match="Pass 2"):
        build_corpus(fake_corpus_config(tmp_path, n_episodes=4, render_count=1), settings=st)
    assert not corpus_manifest_path("bench-fake", st).exists()
    fakes.pass2_fail = False  # a retry resumes and completes
    report = build_corpus(fake_corpus_config(tmp_path, n_episodes=4, render_count=1), settings=st)
    assert report.n_rendered == 1


def test_unbalanced_corpus_is_reported_not_raised(
    tmp_path: Path, fakes: Fakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(globals(), "_MODES", ((True, FailureMode.none), (False, FailureMode.slip)))
    report = build_corpus(
        fake_corpus_config(tmp_path, n_episodes=10, render_count=1), settings=_settings(tmp_path)
    )
    assert report.balance_ok is False  # no drops
    assert report.success_rate == pytest.approx(0.5)


# -------------------------------------------------------------------------- report / manifest
def _assert_no_absolute_paths(blob: str, *roots: Path) -> None:
    assert "file://" not in blob
    assert os.path.expanduser("~") not in blob
    for root in roots:
        assert str(root) not in blob
    assert '"/' not in blob


def test_manifest_and_report_serialise_without_absolute_paths(tmp_path: Path, fakes: Fakes) -> None:
    st = _settings(tmp_path)
    report = build_corpus(fake_corpus_config(tmp_path, n_episodes=6, render_count=1), settings=st)
    manifest_text = corpus_manifest_path("bench-fake", st).read_text(encoding="utf-8")
    _assert_no_absolute_paths(manifest_text, tmp_path, st.data_dir)
    manifest = json.loads(manifest_text)
    assert manifest["name"] == "bench-fake"
    assert manifest["config_sha256"] == report.config_sha256
    assert CorpusReport.model_validate(manifest["report"]) == report
    blob = report.model_dump_json()
    _assert_no_absolute_paths(blob, tmp_path, st.data_dir)
    assert CorpusReport.model_validate_json(blob) == report


def test_manifest_lives_under_the_data_dir(tmp_path: Path) -> None:
    st = _settings(tmp_path)
    path = corpus_manifest_path("bench-tiny", st)
    assert path == st.data_dir / "corpora" / "bench-tiny.json"
    with pytest.raises(ValueError):
        corpus_manifest_path("../escape", st)


def test_report_is_frozen_and_strict() -> None:
    kwargs: dict[str, Any] = {
        "name": "bench-x",
        "n_episodes": 2,
        "n_rendered": 1,
        "n_success": 1,
        "success_rate": 0.5,
        "failure_modes": {"none": 1, "slip": 1},
        "balance_ok": False,
        "pass1_wall_sec": 1.0,
        "pass2_wall_sec": 2.0,
        "telemetry_bytes": 10,
        "video_bytes": 4,
        "depth_bytes": 3,
        "seg_bytes": 2,
        "total_bytes": 25,
        "telemetry_bytes_per_episode": 5.0,
        "video_bytes_per_rendered_episode": 4.0,
        "depth_bytes_per_rendered_episode": 3.0,
        "seg_bytes_per_rendered_episode": 2.0,
        "total_bytes_per_episode": 12.5,
        "fingerprint": "0" * 64,
        "config_sha256": "1" * 64,
    }
    report = CorpusReport.model_validate(kwargs)
    with pytest.raises(ValidationError):
        report.name = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        CorpusReport.model_validate({**kwargs, "unknown": 1})
    with pytest.raises(ValidationError):
        CorpusReport.model_validate({**kwargs, "fingerprint": "xyz"})
    assert math.isfinite(report.success_rate)


def test_public_api_is_exported() -> None:
    for name in ("build_corpus", "corpus_fingerprint", "load_corpus_config", "CorpusReport"):
        assert name in corpus.__all__
    assert issubclass(CorpusConfig, object)


# ----------------------------------------------------------------------------- real end to end
@pytest.mark.sim
def test_real_four_episode_corpus_rebuilds_with_identical_fingerprint(tmp_path: Path) -> None:
    """Pass 1 (2 spawned workers) + one rendered episode through the real Pass 2, twice, into two
    fresh data dirs: equal fingerprints (catalog rows modulo ``mjcf_uri`` + every lake file)."""
    data = _config_dict("bench-e2e", n_episodes=4, seed=7, render_count=1)
    cfg_path = _write_config(tmp_path, data)
    reports: list[CorpusReport] = []
    for label in ("a", "b"):
        st = Settings(data_dir=tmp_path / f"data-{label}", workers=2)
        reports.append(build_corpus(cfg_path, settings=st))

    first, second = reports
    assert first.n_episodes == 4 and first.n_rendered == 1
    assert first.video_bytes > 0 and first.depth_bytes > 0 and first.seg_bytes > 0
    assert first.telemetry_bytes > 0
    assert first.fingerprint == second.fingerprint
    assert first.config_sha256 == second.config_sha256
    assert first.failure_modes == second.failure_modes

    # idempotent rebuild into the first data dir changes no byte
    st_a = Settings(data_dir=tmp_path / "data-a", workers=2)
    before = tree_digest(st_a.data_dir)
    again = build_corpus(cfg_path, settings=st_a)
    assert again == first
    assert tree_digest(st_a.data_dir) == before
    assert corpus_fingerprint("bench-e2e", st_a) == first.fingerprint
