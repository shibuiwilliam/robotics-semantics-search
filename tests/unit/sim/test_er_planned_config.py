"""The ER-planned corpus configs (ADR-0023 A-22): ``bench-erplan``, ``bench-erplan-ref``, the
scenario-spec variants and ``workspace.yaml``; and that legacy corpus identities did not move."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from robosearch.sim.controllers.workspace import WORKSPACE_PATH, load_workspace_library
from robosearch.sim.corpus import load_corpus_config
from robosearch.sim.episode_ids import DEFAULT_EPISODE_EPOCH_MS, ulid_timestamp_ms
from robosearch.sim.pass1_physics import episode_jobs
from robosearch.sim.robot_descriptor import repo_root
from robosearch.sim.scenario import SCENARIO_DIR

pytestmark = pytest.mark.unit

TASKS = ("bin_place", "shelf_place", "stack", "cluttered_pick")
ER_SPECS = repo_root() / "configs" / "sim" / "er_plan" / "scenarios"
LEGACY_CONFIG_SHA256 = {
    "bench-tiny": "eb8057502d6df04a",
    "bench-small": "ae1d5d8188e9bb0e",
}
"""Prefixes of ``CorpusConfig.config_sha256()`` before the Phase 7 E2 work; bench-small equals the
``config_sha256`` stored in the manifest of the built corpus."""


def _load(path: Path) -> dict[str, object]:
    raw: dict[str, object] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw


@pytest.mark.parametrize("task", TASKS)
def test_the_er_plan_specs_differ_from_bench_diverse_only_in_noise_and_jitter(task: str) -> None:
    mine, theirs = _load(ER_SPECS / f"{task}.yaml"), _load(SCENARIO_DIR / f"{task}.yaml")
    mine_params, theirs_params = dict(mine["params"]), dict(theirs["params"])  # type: ignore[arg-type]
    assert list(mine_params) == list(theirs_params)  # same declaration order
    changed = {k for k in mine_params if mine_params[k] != theirs_params[k]}
    assert changed == {"waypoint_jitter_m", "ctrl_noise_std"}
    for key in changed:
        assert mine_params[key] == {"kind": "constant", "value": 0.0}
    assert {k: v for k, v in mine.items() if k not in ("params", "description")} == {
        k: v for k, v in theirs.items() if k not in ("params", "description")
    }


def test_bench_erplan_is_400_slots_100_per_task_on_seed_7101() -> None:
    cfg = load_corpus_config("bench-erplan")
    p1 = cfg.pass1
    assert cfg.name == "bench-erplan" and p1.run_seed == 7101 and p1.n_episodes == 400
    assert p1.er_plan is not None and p1.er_plan.partition_id is None
    assert p1.families is None and p1.scenario_mix is not None
    assert [(m.spec.name, m.n_episodes) for m in p1.scenario_mix] == [
        (f"{t}.yaml", 100) for t in TASKS
    ]
    jobs = episode_jobs(p1)
    assert len(jobs) == 400
    assert Counter(str(j.params["task_type"]) for j in jobs) == dict.fromkeys(TASKS, 100)
    robots = Counter((str(j.params["task_type"]), str(j.params["robot_model"])) for j in jobs)
    assert set(robots.values()) == {50}  # robots balanced in every scenario
    shapes = {str(j.params["target_object"]) for j in jobs}
    assert shapes == {"box", "cylinder", "sphere", "capsule", "ellipsoid"}
    assert len({j.episode_id for j in jobs}) == 400
    # the plan, not noise, decides
    assert {float(j.params["waypoint_jitter_m"]) for j in jobs} == {0.0}  # type: ignore[arg-type]
    assert {float(j.params["ctrl_noise_std"]) for j in jobs} == {0.0}  # type: ignore[arg-type]
    # every executed episode is rendered
    assert cfg.render_budget() == 400


def test_the_reference_run_has_the_same_slots_under_other_ids() -> None:
    ref, planned = load_corpus_config("bench-erplan-ref"), load_corpus_config("bench-erplan")
    assert ref.name == "bench-erplan-ref" and ref.pass1.er_plan is None
    assert ref.pass1.run_seed == planned.pass1.run_seed == 7101
    assert ref.pass1.scenario_mix == planned.pass1.scenario_mix
    assert ref.render_budget() == 0  # Pass 1 physics only
    a, b = episode_jobs(planned.pass1), episode_jobs(ref.pass1)
    assert [(j.index, j.seed, j.params) for j in a] == [(j.index, j.seed, j.params) for j in b]
    assert not {j.episode_id for j in a} & {j.episode_id for j in b}  # they share the lake
    for x, y in zip(a, b, strict=True):  # the ULID timestamp field is the only difference
        assert ulid_timestamp_ms(x.episode_id) == DEFAULT_EPISODE_EPOCH_MS + x.index
        assert ulid_timestamp_ms(y.episode_id) - ulid_timestamp_ms(x.episode_id) == 10**9
        assert x.episode_id[10:] == y.episode_id[10:]  # the 80 random bits agree
    assert ref.config_sha256() != planned.config_sha256()


def test_the_er_plan_seed_is_distinct_from_every_other_corpus() -> None:
    seeds = {
        n: load_corpus_config(n).pass1.run_seed
        for n in (
            "bench-tiny",
            "bench-small",
            "bench-medium",
            "bench-diverse",
            "bench-diverse-tiny",
        )
    }
    assert 7101 not in seeds.values() and 7001 not in seeds.values()


@pytest.mark.parametrize("name", sorted(LEGACY_CONFIG_SHA256))
def test_legacy_corpus_identities_did_not_move(name: str) -> None:
    cfg = load_corpus_config(name)
    assert "er_plan" not in cfg.pass1.identity()
    assert cfg.config_sha256().startswith(LEGACY_CONFIG_SHA256[name])


def test_workspace_yaml_lists_both_robots_inside_the_table() -> None:
    library = load_workspace_library()
    assert WORKSPACE_PATH.is_file() and set(library.robots) == {"franka_panda", "ur5e_2f85"}
    env = _load(repo_root() / "configs" / "sim" / "library" / "environment.yaml")
    (x_lo, x_hi), (y_lo, y_hi) = env["table_xy_bounds_m"]  # type: ignore[misc]
    for box in library.robots.values():
        assert x_lo <= box.x_m[0] < box.x_m[1] <= x_hi
        assert y_lo <= box.y_m[0] < box.y_m[1] <= y_hi
    assert library.surface_band_m == pytest.approx(0.05)
    assert library.path_margin_m == pytest.approx(0.02)
    assert library.ik_tolerance_m == pytest.approx(0.01)


def test_workspace_yaml_is_outside_the_hashed_controller_directory() -> None:
    from robosearch.sim.controllers.config import CONTROLLER_CONFIG_DIR

    assert WORKSPACE_PATH.parent != CONTROLLER_CONFIG_DIR
    assert not list(CONTROLLER_CONFIG_DIR.glob("*workspace*"))
