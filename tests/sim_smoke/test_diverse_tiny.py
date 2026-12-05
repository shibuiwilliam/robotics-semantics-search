"""``bench-diverse-tiny`` (ADR-0021 D-7, task P6-F1): build time, pinned identity, reproducibility.

The CI-scale Phase 6 corpus is built once per module with the production ``build_corpus`` (Pass 1
for 30 scenario episodes, then Pass 2 for 3 of them) into a temporary data dir
(:func:`build_diverse_tiny`, also used by ``tests/integration/test_diverse_tiny_search.py`` for its
own copy). Checked here:

* the whole build (Pass 1 + Pass 2 + fingerprint) takes < 2 min (D-7 budget);
* the corpus identity (``config_sha256``: config, scenario specs and library files) and the
  corpus fingerprint (catalog rows + every stored byte) equal the pins. The fingerprint is
  platform-bound (CLAUDE.md 1.3): it is pinned per ``(platform, mujoco, ffmpeg)`` and the check is
  SKIPPED (with the measured value) on a combination without a pin;
* reproducibility: one episode of every scenario plus one member of every family kind is re-run
  inline (another process model, another data dir) and reproduces ``model.xml``,
  ``ground_truth.json`` and the telemetry arrays bit for bit (hence ``qpos`` within 1e-6);
* the coverage D-7 requires of the tiny corpus: every scenario on both robots, every target shape,
  every material class and controller style, every environment part (``bin``, ``shelf_board``,
  ``obstacle_<n>`` >= 1, ``distractor_<n>`` >= 2, ``stack_base_<n>``) and every family kind
  (twin and the four sweeps), each family complete with the D-6 member rule;
* the rendered episodes keep the video-physics sync SLA (CLAUDE.md 1.3).

Run under the heavy lock (renders; about 20-40 s of build with 2-4 workers)::

    uv run --no-sync python scripts/heavy_lock.py --label p6-f1 -- env OMP_NUM_THREADS=1 \\
        ROBOSEARCH_WORKERS=4 uv run --no-sync pytest -q -s -p no:cacheprovider \\
        tests/sim_smoke/test_diverse_tiny.py

``ROBOSEARCH_WORKERS`` is read when the module is imported (the autouse fixture strips
``ROBOSEARCH_*`` per test); default 2, clamped to 1..8.
"""

from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import imageio_ffmpeg  # pyright: ignore[reportMissingTypeStubs]
import numpy as np
import pytest

from robosearch.schemas.episode import EpisodeRecord, FailureMode, platform_token
from robosearch.settings import Settings, settings_override
from robosearch.sim.corpus import (
    CorpusConfig,
    CorpusReport,
    build_corpus,
    corpus_fingerprint,
    load_corpus_config,
)
from robosearch.sim.pass1_physics import episode_jobs, run_episode
from robosearch.sim.scenario import (
    CONTROLLER_STYLES,
    MATERIAL_CLASSES,
    SCENARIO_SHAPES,
    SCENARIO_TASK_TYPES,
    SweepFamily,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry

pytestmark = [pytest.mark.sim, pytest.mark.timeout(900)]

CORPUS: Final[str] = "bench-diverse-tiny"
N_EPISODES: Final[int] = 30
N_RENDERED: Final[int] = 3
ROBOTS: Final[tuple[str, ...]] = ("franka_panda", "ur5e_2f85")
BUILD_BUDGET_SEC: Final[float] = 120.0  # ADR-0021 D-7: build < 2 min (CI)

CONFIG_SHA256: Final[str] = "237f126ae205c4499db95fccc009651abf8aa78b54b75ba1e8a285e4ff885c20"
"""``load_corpus_config("bench-diverse-tiny").config_sha256()``: the config file, the seven scenario
specs (sha256) and ``configs/sim/library/*.yaml`` (``scenario_library_sha256``). Any edit of those
files changes the corpus identity and must re-pin this value and the fingerprints below."""

FINGERPRINTS: Final[dict[tuple[str, str, str], str]] = {
    # measured 2026-12-05 on the reference machine (Apple M5 Max), heavy lock, 4 and 2 workers
    ("darwin-arm64", "4.0.1", "9.0"): (
        "977c1cf1168d6c099ea51ae13a3a30f51c7ca09d0e5597440f56b95515676b4f"
    ),
}
"""``corpus_fingerprint`` per ``(platform_token(), mujoco version, imageio-ffmpeg version)``:
bit-exactness is per platform (CLAUDE.md 1.3) and the mp4 bytes depend on the encoder build."""

FAMILY_SIZES: Final[dict[str, int]] = {
    "robot_model": 2,
    "surface_friction": 3,
    "object_mass_kg": 3,
    "target_object": 5,
    "controller_style": 3,
}
"""Members per family of the tiny corpus, by axis (ADR-0021 D-7: one base per family)."""

ENV_PARTS: Final[dict[str, tuple[str, ...]]] = {
    "bin_place": ("bin",),
    "shelf_place": ("shelf_board",),
    "stack": ("stack_base_1",),
    "cluttered_pick": ("obstacle_1", "distractor_1", "distractor_2"),
}
"""Environment bodies every episode of a task type must contain (D-3; D-2 ranges: obstacles >= 1,
distractors >= 2, stack bases >= 1)."""

_PART_PREFIXES: Final[tuple[str, ...]] = (
    "bin",
    "shelf_board",
    "obstacle_",
    "distractor_",
    "stack_",
)


def _workers() -> int:
    raw = os.environ.get("ROBOSEARCH_WORKERS", "2")
    try:
        return min(8, max(1, int(raw)))
    except ValueError:
        return 2


WORKERS: Final[int] = _workers()


# ------------------------------------------------------------------------------- the build
@dataclass(frozen=True)
class DiverseTiny:
    """The built corpus: its data dir, settings (data dir only), report and catalog rows."""

    data_dir: Path
    settings: Settings
    paths: LakePaths
    config: CorpusConfig
    report: CorpusReport
    build_sec: float
    records: tuple[EpisodeRecord, ...]

    def by_id(self) -> dict[str, EpisodeRecord]:
        return {r.episode_id: r for r in self.records}


def build_diverse_tiny(data_dir: Path) -> DiverseTiny:
    """Build ``bench-diverse-tiny`` into ``data_dir`` (``build_corpus``, ``WORKERS`` workers).

    The integration suite builds its own copy: annotating writes ``annotation.json`` beside every
    episode, which would change the fingerprint of a shared lake.
    """
    with settings_override(data_dir=data_dir, workers=WORKERS) as settings:
        started = time.perf_counter()
        report = build_corpus(CORPUS, settings=settings)
        build_sec = time.perf_counter() - started
        paths = LakePaths.from_settings(settings)
        records = tuple(
            sorted(Catalog(paths).query_episodes(run_id=CORPUS), key=lambda r: r.episode_id)
        )
    return DiverseTiny(
        data_dir=data_dir,
        settings=settings,
        paths=paths,
        config=load_corpus_config(CORPUS),
        report=report,
        build_sec=build_sec,
        records=records,
    )


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> DiverseTiny:
    return build_diverse_tiny(tmp_path_factory.mktemp("diverse_tiny"))


def _params(rec: EpisodeRecord) -> dict[str, Any]:
    return dict(rec.controller_params)


def _body_names(paths: LakePaths, episode_id: str) -> set[str]:
    root = ET.fromstring(read_bytes(paths.mjcf(episode_id)))
    return {str(b.get("name")) for b in root.iter("body") if b.get("name")}


# ------------------------------------------------------------------------------- build + pins
def test_build_completes_within_budget(tiny: DiverseTiny) -> None:
    rep = tiny.report
    print(
        f"\n{CORPUS}: build {tiny.build_sec:.1f} s with {WORKERS} workers "
        f"(pass1 {rep.pass1_wall_sec:.1f} s, pass2 {rep.pass2_wall_sec:.1f} s), "
        f"{rep.n_episodes} episodes, {rep.n_rendered} rendered, success {rep.n_success}, "
        f"modes {rep.failure_modes}, {rep.total_bytes / 1e6:.1f} MB, "
        f"fingerprint {rep.fingerprint}"
    )
    assert rep.n_episodes == len(tiny.records) == N_EPISODES
    assert rep.n_rendered == N_RENDERED == tiny.config.render_budget()
    assert tiny.build_sec < BUILD_BUDGET_SEC, f"build took {tiny.build_sec:.1f} s"


def test_corpus_identity_is_pinned(tiny: DiverseTiny) -> None:
    assert tiny.config.config_sha256() == CONFIG_SHA256
    assert tiny.report.config_sha256 == CONFIG_SHA256
    assert tiny.config.pass1.run_seed == 6101
    assert tiny.config.pass1.n_episodes == N_EPISODES


def test_fingerprint_is_pinned_for_this_platform(tiny: DiverseTiny) -> None:
    # the fingerprint is a pure function of the lake: reading it again gives the stored value
    assert corpus_fingerprint(CORPUS, tiny.settings) == tiny.report.fingerprint
    key = (
        platform_token(),
        tiny.records[0].mujoco_version,
        str(imageio_ffmpeg.get_ffmpeg_version()),  # pyright: ignore[reportUnknownArgumentType]
    )
    pinned = FINGERPRINTS.get(key)
    if pinned is None:
        pytest.skip(f"no pinned fingerprint for {key}; measured {tiny.report.fingerprint}")
    assert tiny.report.fingerprint == pinned


def test_rebuild_into_the_same_data_dir_is_a_no_op(tiny: DiverseTiny) -> None:
    with settings_override(data_dir=tiny.data_dir, workers=WORKERS) as settings:
        again = build_corpus(CORPUS, settings=settings)
    assert again == tiny.report


def test_rerunning_a_subset_reproduces_it_bit_for_bit(tiny: DiverseTiny, tmp_path: Path) -> None:
    """First episode of every scenario-mix entry and member 1 of every family, re-run inline."""
    config = tiny.config.pass1
    jobs = episode_jobs(config)
    assert {j.episode_id for j in jobs} == {r.episode_id for r in tiny.records}
    picked: dict[str, int] = {}
    for job in jobs:
        params = job.params
        axis = params.get("variation_axis")
        key = f"family:{axis}" if axis is not None else f"mix:{params['task_type']}"
        member = params.get("variation_member")
        if key not in picked and (axis is None or member == 1):
            picked[key] = job.index
    assert len(picked) == len(SCENARIO_TASK_TYPES) + len(FAMILY_SIZES)
    rerun = LakePaths.from_settings(
        Settings(_env_file=None, data_dir=tmp_path)  # pyright: ignore[reportCallIssue]
    )
    problems: list[str] = []
    for key, index in sorted(picked.items()):
        job = jobs[index]
        eid = job.episode_id
        run_episode(job, config, rerun, run_id=CORPUS)
        for name, uri_a, uri_b in (
            ("model.xml", tiny.paths.mjcf(eid), rerun.mjcf(eid)),
            ("ground_truth.json", tiny.paths.ground_truth(eid), rerun.ground_truth(eid)),
        ):
            if read_bytes(uri_a) != read_bytes(uri_b):
                problems.append(f"{key} {eid}: {name} differs")
        with (
            open_telemetry(tiny.paths.telemetry_zarr(eid)) as a,
            open_telemetry(rerun.telemetry_zarr(eid)) as b,
        ):
            for name in ("time", "qpos", "qvel", "ctrl", "canonical", "contact_summary"):
                xa, xb = a.read_array(name), b.read_array(name)
                if xa.shape != xb.shape or not np.array_equal(xa, xb):
                    problems.append(f"{key} {eid}: {name} differs")
    assert not problems, "\n".join(problems)


# ------------------------------------------------------------------------------- coverage
def test_every_scenario_runs_on_both_robots(tiny: DiverseTiny) -> None:
    combos = Counter((r.task_type, r.robot_model) for r in tiny.records)
    for task in SCENARIO_TASK_TYPES:
        for robot in ROBOTS:
            assert combos[(task, robot)] >= 1, (task, robot, dict(combos))
    assert {r.task_type for r in tiny.records} == set(SCENARIO_TASK_TYPES)


def test_every_shape_material_and_style_occurs(tiny: DiverseTiny) -> None:
    shapes = Counter(str(_params(r)["target_object"]) for r in tiny.records)
    materials = Counter(_params(r).get("material_class") for r in tiny.records)
    styles = Counter(str(_params(r)["controller_style"]) for r in tiny.records)
    assert set(shapes) == set(SCENARIO_SHAPES), shapes
    assert set(MATERIAL_CLASSES) <= set(materials), materials
    assert set(styles) == set(CONTROLLER_STYLES), styles
    for rec in tiny.records:
        if rec.task_type == "stack":
            assert _params(rec)["target_object"] in ("box", "cylinder"), rec.episode_id


def test_every_environment_part_and_one_target_body_per_episode(tiny: DiverseTiny) -> None:
    seen: set[str] = set()
    problems: list[str] = []
    for rec in tiny.records:
        params = _params(rec)
        bodies = _body_names(tiny.paths, rec.episode_id)
        seen |= bodies
        targets = sorted(b for b in bodies if b.startswith("object_"))
        if targets != [f"object_{params['target_object']}"]:
            problems.append(f"{rec.episode_id}: target bodies {targets}")
        parts = {b for b in bodies if b.startswith(_PART_PREFIXES)}
        required = set(ENV_PARTS.get(rec.task_type, ()))
        if not required <= parts:
            problems.append(f"{rec.episode_id} {rec.task_type}: parts {sorted(parts)}")
        if rec.task_type not in ENV_PARTS and parts:
            problems.append(f"{rec.episode_id} {rec.task_type}: unexpected parts {sorted(parts)}")
        n_dist = sum(b.startswith("distractor_") for b in bodies)
        n_obst = sum(b.startswith("obstacle_") for b in bodies)
        if (n_dist, n_obst) != (params["n_distractors"], params["n_obstacles"]):
            problems.append(f"{rec.episode_id}: {n_dist} distractors / {n_obst} obstacles")
        if rec.task_type == "stack":
            n_base = sum(b.startswith("stack_base_") for b in bodies)
            if n_base != params["n_stack_base"]:
                problems.append(f"{rec.episode_id}: {n_base} stack bases")
    assert not problems, "\n".join(problems)
    for parts in ENV_PARTS.values():
        assert set(parts) <= seen, (parts, sorted(seen))


def test_families_are_complete_and_follow_the_member_rule(tiny: DiverseTiny) -> None:
    families: dict[str, list[EpisodeRecord]] = defaultdict(list)
    for rec in tiny.records:
        fid = _params(rec).get("variation_family_id")
        if fid is not None:
            families[str(fid)].append(rec)
    entries = tiny.config.pass1.families or ()
    assert len(families) == len(entries) == len(FAMILY_SIZES)
    assert Counter(str(_params(m[0])["variation_axis"]) for m in families.values()) == Counter(
        FAMILY_SIZES.keys()
    )
    assert sum(len(m) for m in families.values()) + 2 * len(SCENARIO_TASK_TYPES) == N_EPISODES
    for entry_index, entry in enumerate(entries):
        fid = f"vf6101-{entry_index:02d}-0000"
        members = sorted(families[fid], key=lambda r: int(_params(r)["variation_member"]))
        axis = entry.axis
        values: tuple[object, ...] = entry.values if isinstance(entry, SweepFamily) else ROBOTS
        assert len(members) == FAMILY_SIZES[axis] == len(values), fid
        assert [_params(m)["variation_member"] for m in members] == list(range(len(values)))
        assert {m.task_type for m in members} == {entry.scenario}
        # D-6: the base's episode seed, so the controller's random draws are the base's
        assert len({m.random_seed for m in members}) == 1, fid
        for m, value in zip(members, values, strict=True):
            got: object = {
                "robot_model": m.robot_model,
                "surface_friction": m.surface_friction,
                "object_mass_kg": m.object_mass_kg,
            }.get(axis, _params(m).get(axis))
            assert got == value, (fid, axis, got, value)
        # everything not derived from the axis is the base's (G6-1, D-069 exemptions)
        shared = ["gravity_mps2", "lighting_preset", "ctrl_mode", "disturbance_force_n"]
        if axis != "robot_model":
            shared.append("robot_model")
        if axis != "surface_friction":
            shared.append("surface_friction")
        if axis not in ("object_mass_kg", "target_object"):
            shared.append("object_mass_kg")
        for name in shared:
            assert len({getattr(m, name) for m in members}) == 1, (fid, name)
        for key in ("target_object", "controller_style", "n_distractors", "n_obstacles"):
            if key != axis:
                assert len({_params(m)[key] for m in members}) == 1, (fid, key)


def test_outcomes_have_no_divergence_and_are_mixed(tiny: DiverseTiny) -> None:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in tiny.records:
        table[rec.task_type][rec.failure_mode.value] += 1
    print("\n" + "\n".join(f"{t:32s} {dict(sorted(c.items()))}" for t, c in sorted(table.items())))
    modes = Counter(r.failure_mode for r in tiny.records)
    assert modes[FailureMode.divergence] == 0, modes
    assert 0 < modes[FailureMode.none] < N_EPISODES, modes
    assert len(modes) >= 3, modes


def test_rendered_episodes_keep_the_sync_sla(tiny: DiverseTiny) -> None:
    rendered = [r for r in tiny.records if r.rendered]
    assert len(rendered) == N_RENDERED
    for rec in rendered:
        assert rec.failure_mode is not FailureMode.divergence
        with open_telemetry(tiny.paths.telemetry_zarr(rec.episode_id)) as reader:
            time_sec = np.asarray(reader.time, dtype=np.float64)
            timestep = float(np.median(np.diff(time_sec)))
            cameras = reader.camera_names()
            assert set(cameras) == set(tiny.config.pass2.render.cameras), cameras
            for cam in cameras:
                ts = np.asarray(reader.read_frame_timestamps(cam), dtype=np.float64)
                assert ts.size > 0 and bool(np.all(np.isin(ts, time_sec))), (rec.episode_id, cam)
                k = np.arange(ts.size, dtype=np.float64)
                err = np.abs(ts - k / tiny.config.pass2.render.fps)
                assert float(err.max()) <= timestep / 2 + 1e-12, (rec.episode_id, cam)


def test_catalog_rows_carry_the_scenario_keys(tiny: DiverseTiny) -> None:
    every = {"scenario_config_sha256", "controller_style", "n_distractors", "n_obstacles"}
    for rec in tiny.records:
        params = _params(rec)
        assert every <= set(params), rec.episode_id
        assert params["controller_id"] == f"scripted_ik_{rec.task_type}_{rec.robot_model}_v1"
        assert rec.run_id == CORPUS
    # the scenario block of ground_truth.json names the resolved scenario
    first = tiny.records[0]
    truth: dict[str, Any] = json.loads(read_bytes(tiny.paths.ground_truth(first.episode_id)))
    assert "scenario" in truth
