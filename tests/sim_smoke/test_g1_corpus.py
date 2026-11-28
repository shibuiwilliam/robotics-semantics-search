"""G1 bullet 2: at least 10 varied end-to-end episodes (Pass 1 for all, Pass 2 on a subset).

CLAUDE.md section 7 Phase 1 gate: ">= 10 varied episodes end-to-end" over both robots
(franka_panda, ur5e_2f85) and both tasks (pick_and_place, lift_and_hold_with_disturbance);
section 4.1 Tier 1 ``Episode`` fields.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pytest

from robosearch.schemas import EpisodeRecord
from robosearch.storage.catalog import Catalog
from robosearch.storage.zarr_store import open_telemetry
from tests.sim_smoke._g1_corpus import ROBOTS, TASKS, Corpus, local_path
from tests.sim_smoke._g1_corpus import g1_corpus as g1_corpus

pytestmark = pytest.mark.sim

ULID_RE = re.compile(r"^[0-9A-HJKMNP-TV-Z]{26}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
FAILURE_MODES = {"none", "slip", "drop", "collision", "timeout", "divergence"}


def test_pass1_completed_all_episodes(g1_corpus: Corpus) -> None:
    s = g1_corpus.pass1
    assert s.n_episodes == g1_corpus.config.n_episodes == 16
    assert s.failed_shards == []
    assert s.episodes_done == 16
    assert len(g1_corpus.episodes) == 16 >= 10
    assert Catalog(g1_corpus.paths).count_episodes(run_id=g1_corpus.run_id) == 16


def test_both_robots_and_both_tasks_are_covered(g1_corpus: Corpus) -> None:
    combos = Counter((e.robot_model, e.task_type) for e in g1_corpus.episodes)
    for robot in ROBOTS:
        for task in TASKS:
            assert combos[(robot, task)] >= 2, f"too few {robot}/{task} episodes: {combos}"
    assert {e.robot_model for e in g1_corpus.episodes} == set(ROBOTS)
    assert {e.task_type for e in g1_corpus.episodes} == set(TASKS)


def test_episode_rows_validate_against_the_contract(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    ids = [e.episode_id for e in g1_corpus.episodes]
    assert len(set(ids)) == len(ids), "episode ids must be unique"
    for e in g1_corpus.episodes:
        # Re-validation through the pydantic contract (rows are frozen models).
        EpisodeRecord.model_validate(e.model_dump())
        tag = e.episode_id
        if not ULID_RE.match(e.episode_id):
            problems.append(f"{tag}: episode_id is not a ULID")
        if e.run_id != g1_corpus.run_id:
            problems.append(f"{tag}: run_id {e.run_id!r}")
        for field in ("mjcf_sha256", "asset_manifest_sha256"):
            if not SHA_RE.match(getattr(e, field)):
                problems.append(f"{tag}: {field} is not a sha256 hex digest")
        if not e.menagerie_commit:
            problems.append(f"{tag}: empty menagerie_commit")
        if not e.mujoco_version:
            problems.append(f"{tag}: empty mujoco_version")
        if not e.platform:
            problems.append(f"{tag}: empty platform")
        if not e.controller_id:
            problems.append(f"{tag}: empty controller_id")
        if e.failure_mode.value not in FAILURE_MODES:
            problems.append(f"{tag}: unknown failure_mode {e.failure_mode}")
        if e.task_success and e.failure_mode.value != "none":
            problems.append(f"{tag}: successful episode with failure_mode={e.failure_mode.value}")
        if not 0.0 <= e.physics_stability_score <= 1.0:
            problems.append(f"{tag}: physics_stability_score {e.physics_stability_score}")
        if not np.isfinite(e.total_energy_j) or e.total_energy_j < 0.0:
            problems.append(f"{tag}: total_energy_j {e.total_energy_j}")
        if not (e.duration_sec > 0.0 and np.isfinite(e.duration_sec)):
            problems.append(f"{tag}: duration_sec {e.duration_sec}")
        if not (e.object_mass_kg > 0.0 and 0.0 < e.surface_friction < 10.0):
            problems.append(f"{tag}: mass/friction {e.object_mass_kg}/{e.surface_friction}")
        if e.gravity_mps2 <= 0.0:
            problems.append(f"{tag}: gravity_mps2 {e.gravity_mps2}")
        if e.disturbance_force_n < 0.0:
            problems.append(f"{tag}: disturbance_force_n {e.disturbance_force_n}")
        if not e.mjcf_uri.startswith("file://") or not local_path(e.mjcf_uri).is_file():
            problems.append(f"{tag}: mjcf_uri does not resolve to a stored file")
    assert not problems, "\n".join(problems)


def test_parameters_actually_vary(g1_corpus: Corpus) -> None:
    eps = g1_corpus.episodes
    distinct = {
        "object_mass_kg": len({e.object_mass_kg for e in eps}),
        "surface_friction": len({e.surface_friction for e in eps}),
        "gravity_mps2": len({e.gravity_mps2 for e in eps}),
        "random_seed": len({e.random_seed for e in eps}),
        "mjcf_sha256": len({e.mjcf_sha256 for e in eps}),
    }
    for name, count in distinct.items():
        assert count >= 8, f"{name} has only {count} distinct values over {len(eps)} episodes"
    assert len({e.lighting_preset for e in eps}) >= 2
    assert len({e.duration_sec for e in eps}) >= 4
    # lift-and-hold-with-disturbance episodes actually carry a disturbance
    disturbed = [e for e in eps if e.task_type == "lift_and_hold_with_disturbance"]
    assert any(e.disturbance_force_n > 0.0 for e in disturbed)
    assert len({e.disturbance_force_n for e in disturbed}) >= 3
    # the controller parameters are recorded and differ between episodes
    assert all(e.controller_params for e in eps)
    assert len({repr(sorted(e.controller_params.items())) for e in eps}) >= 8


def test_outcomes_are_present_and_mixed(g1_corpus: Corpus) -> None:
    modes = Counter(e.failure_mode.value for e in g1_corpus.episodes)
    successes = sum(e.task_success for e in g1_corpus.episodes)
    assert sum(modes.values()) == 16
    # a varied corpus: neither all successes nor all failures
    assert 0 < successes < 16, f"success count {successes}, modes {dict(modes)}"
    assert len(modes) >= 2, f"only one failure_mode present: {dict(modes)}"


def test_duration_matches_stored_time(g1_corpus: Corpus) -> None:
    for e in g1_corpus.episodes:
        with open_telemetry(g1_corpus.paths.telemetry_zarr(e.episode_id)) as reader:
            time = reader.read_array("time")
        assert abs(float(time[-1]) - e.duration_sec) <= 0.01, (
            f"{e.episode_id}: duration_sec={e.duration_sec} vs time[-1]={float(time[-1])}"
        )


def test_pass2_rendered_a_subset_of_every_combination(g1_corpus: Corpus) -> None:
    p2 = g1_corpus.pass2
    assert g1_corpus.pass2_error is None, f"Pass 2 failures: {g1_corpus.pass2_error}"
    assert p2.failed == {}
    assert len(g1_corpus.pass2_ids) == 4, "expected one render candidate per robot x task"
    assert set(p2.rendered) == set(g1_corpus.pass2_ids)
    rendered = {e.episode_id: e for e in g1_corpus.episodes if e.rendered}
    catalog_rendered = set(g1_corpus.rendered_ids)
    assert catalog_rendered == set(g1_corpus.pass2_ids), (
        f"catalog rendered={sorted(catalog_rendered)} expected={sorted(g1_corpus.pass2_ids)}"
    )
    assert set(rendered) == catalog_rendered  # rows were read back after Pass 2
    combos = {
        (e.robot_model, e.task_type) for e in Catalog(g1_corpus.paths).query_episodes(rendered=True)
    }
    assert len(combos) == 4
    # only a subset is rendered (CLAUDE.md 1.2: Pass 2 = selective rendering)
    assert len(catalog_rendered) < len(g1_corpus.episodes)
