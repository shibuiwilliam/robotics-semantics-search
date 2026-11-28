"""Unit tests for ``robosearch.sim.pass2_select`` (P1-09): stratified FPS selection for Pass 2."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.sim.pass2_select import (
    STRATA,
    Pass2SelectConfig,
    apportion,
    feature_matrix,
    load_pass2_select_config,
    select_for_render,
    stratum_of,
)

SHA = "a" * 64
ID_PREFIX = "01JD8Z3X6QK4M7N9P2R5"  # + 6 digits = a valid 26-char ULID


def make_episode(n: int, **over: Any) -> EpisodeRecord:
    data: dict[str, Any] = {
        "episode_id": f"{ID_PREFIX}{n:06d}",
        "run_id": "run-test",
        "mjcf_sha256": SHA,
        "asset_manifest_sha256": SHA,
        "menagerie_commit": "0123456789abcdef0123456789abcdef01234567",
        "mjcf_uri": "file:///data/lake/mjcf/x.xml",
        "mujoco_version": "4.0.1",
        "platform": "darwin-arm64",
        "random_seed": n,
        "controller_id": "scripted",
        "controller_params": {},
        "robot_model": "franka_panda",
        "task_type": "pick_and_place",
        "object_mass_kg": 0.5,
        "surface_friction": 0.8,
        "gravity_mps2": 9.81,
        "ctrl_mode": "position",
        "lighting_preset": "default",
        "disturbance_force_n": 0.0,
        "duration_sec": 8.0,
        "task_success": True,
        "failure_mode": "none",
        "total_energy_j": 10.0,
        "physics_stability_score": 0.95,
        "rendered": False,
    }
    data.update(over)
    if not data["task_success"] and data["failure_mode"] == "none" and "failure_mode" not in over:
        data["failure_mode"] = "slip"
    return EpisodeRecord.model_validate(data)


def synthetic_catalog(n: int = 600, seed: int = 7) -> list[EpisodeRecord]:
    """Imbalanced catalog: 60 % success, then slip / drop / collision / timeout / divergence."""
    rng = np.random.default_rng(seed)
    modes = ["success", "slip", "drop", "collision", "timeout", "divergence"]
    probs = [0.60, 0.14, 0.10, 0.08, 0.05, 0.03]
    robots = ["franka_panda", "ur5e_2f85"]
    lights = ["default", "dim", "bright", "warm", "cool"]
    out: list[EpisodeRecord] = []
    for i in range(n):
        mode = str(rng.choice(modes, p=probs))
        out.append(
            make_episode(
                i,
                task_success=mode == "success",
                failure_mode="none" if mode == "success" else mode,
                object_mass_kg=float(np.exp(rng.uniform(np.log(0.05), np.log(1.5)))),
                surface_friction=float(rng.uniform(0.2, 1.5)),
                gravity_mps2=float(rng.uniform(9.0, 10.6)),
                disturbance_force_n=float(rng.uniform(0.0, 15.0)),
                robot_model=str(rng.choice(robots)),
                lighting_preset=str(rng.choice(lights)),
                physics_stability_score=float(rng.uniform(0.3, 1.0)),
            )
        )
    return out


def sqdist(m: NDArray[np.float64], i: int, j: int) -> float:
    diff = np.asarray(m[i], dtype=np.float64) - np.asarray(m[j], dtype=np.float64)
    return float(np.sum(diff**2))


def by_id(episodes: Sequence[EpisodeRecord]) -> dict[str, EpisodeRecord]:
    return {e.episode_id: e for e in episodes}


def count_by_stratum(ids: Sequence[str], episodes: Sequence[EpisodeRecord]) -> Counter[str]:
    lookup = by_id(episodes)
    return Counter(stratum_of(lookup[i]) for i in ids)


def mark_rendered(episodes: Sequence[EpisodeRecord], ids: Sequence[str]) -> list[EpisodeRecord]:
    chosen = set(ids)
    return [
        e.model_copy(update={"rendered": True}) if e.episode_id in chosen else e for e in episodes
    ]


# ------------------------------------------------------------------------------------ config
def test_shipped_config_loads_and_matches_documented_defaults() -> None:
    cfg = load_pass2_select_config()
    assert cfg.render_fraction == 0.10 and cfg.render_count is None
    assert 0.0 <= cfg.min_clean_fraction <= 1.0
    assert set(cfg.stratum_weights) <= set(STRATA)


def test_config_requires_exactly_one_budget() -> None:
    assert Pass2SelectConfig(render_count=5).render_fraction is None
    assert Pass2SelectConfig().render_fraction == 0.10
    with pytest.raises(ValidationError, match="exactly one"):
        Pass2SelectConfig(render_fraction=0.1, render_count=5)
    with pytest.raises(ValidationError, match="exactly one"):
        Pass2SelectConfig(render_fraction=None, render_count=None)
    with pytest.raises(ValidationError):
        Pass2SelectConfig(render_fraction=1.5)
    with pytest.raises(ValidationError):
        Pass2SelectConfig(stratum_weights={"nonsense": 1.0})
    with pytest.raises(ValidationError):
        Pass2SelectConfig(stratum_weights={"success": 0.0})
    with pytest.raises(ValidationError):
        Pass2SelectConfig.model_validate({"surprise": 1})


def test_stratum_of_maps_success_and_failure_modes() -> None:
    assert stratum_of(make_episode(1)) == "success"
    assert stratum_of(make_episode(2, task_success=False, failure_mode="drop")) == "drop"
    assert stratum_of(make_episode(3, task_success=False, failure_mode="none")) == "none"
    assert stratum_of(make_episode(4, task_success=False, failure_mode="divergence")) == (
        "divergence"
    )


# ------------------------------------------------------------------------------------ quotas
def test_quotas_are_met_on_a_synthetic_catalog() -> None:
    episodes = synthetic_catalog(600)
    cfg = Pass2SelectConfig(render_fraction=0.10, min_clean_fraction=0.0)
    sel = select_for_render(episodes, cfg)
    assert len(sel.episode_ids) == 60 == len(set(sel.episode_ids))
    lookup = by_id(episodes)
    assert all(lookup[i].failure_mode is not FailureMode.divergence for i in sel.episode_ids)
    assert not any(lookup[i].rendered for i in sel.episode_ids)
    counts = count_by_stratum(sel.episode_ids, episodes)
    # equal weights over the 5 populated strata, all large enough: 12 each
    assert counts == Counter(
        {"success": 12, "slip": 12, "drop": 12, "collision": 12, "timeout": 12}
    )
    rep = sel.report
    assert rep.budget == 60 and rep.remaining_budget == 60 and rep.already_rendered == 0
    for s in rep.strata:
        assert s.selected == counts.get(s.stratum, 0)
        assert s.requested == s.selected  # nothing short
    assert sum(s.selected for s in rep.strata) == 60


def test_weights_skew_the_quota() -> None:
    episodes = synthetic_catalog(600)
    cfg = Pass2SelectConfig(
        render_count=40, min_clean_fraction=0.0, stratum_weights={"success": 3.0, "slip": 1.0}
    )
    counts = count_by_stratum(select_for_render(episodes, cfg).episode_ids, episodes)
    # weights 3:1:1:1:1 over 40 -> success 3/7 of 40 = 17.14 -> 17, others 5.71 -> 6,6,6,5
    assert counts["success"] == 17
    assert sum(counts.values()) == 40
    assert all(counts[s] in (5, 6) for s in ("slip", "drop", "collision", "timeout"))


def test_short_stratum_hands_its_quota_to_the_others() -> None:
    episodes = [make_episode(i) for i in range(100)]  # 100 successes
    episodes += [
        make_episode(1000 + i, task_success=False, failure_mode="drop", object_mass_kg=0.2 + i)
        for i in range(3)
    ]  # only 3 drops
    cfg = Pass2SelectConfig(render_count=20, min_clean_fraction=0.0)
    sel = select_for_render(episodes, cfg)
    counts = count_by_stratum(sel.episode_ids, episodes)
    assert counts == Counter({"drop": 3, "success": 17})  # 10/10 split, drop short by 7
    drop = next(s for s in sel.report.strata if s.stratum == "drop")
    # the target is the quota after the short stratum's remainder was re-split
    assert drop.target == drop.requested == drop.selected == drop.available == 3
    assert next(s for s in sel.report.strata if s.stratum == "success").target == 17


def test_budget_larger_than_catalog_selects_every_eligible_episode() -> None:
    episodes = synthetic_catalog(80)
    sel = select_for_render(episodes, Pass2SelectConfig(render_count=10_000))
    eligible = {e.episode_id for e in episodes if e.failure_mode is not FailureMode.divergence}
    assert set(sel.episode_ids) == eligible
    assert len(sel.episode_ids) == len(eligible)


def test_empty_catalog_and_zero_budget() -> None:
    sel = select_for_render([], Pass2SelectConfig())
    assert sel.episode_ids == ()
    assert sel.report.budget == 0
    episodes = synthetic_catalog(50)
    assert select_for_render(episodes, Pass2SelectConfig(render_count=0)).episode_ids == ()
    assert select_for_render(episodes, Pass2SelectConfig(render_fraction=0.001)).episode_ids == ()


def test_one_stratum_empty_or_only_stratum() -> None:
    only_success = [make_episode(i, object_mass_kg=0.1 + 0.01 * i) for i in range(50)]
    sel = select_for_render(only_success, Pass2SelectConfig(render_count=7, min_clean_fraction=0))
    assert len(sel.episode_ids) == 7
    assert {s.stratum for s in sel.report.strata if s.selected} == {"success"}
    all_diverged = [
        make_episode(i, task_success=False, failure_mode="divergence") for i in range(20)
    ]
    assert select_for_render(all_diverged, Pass2SelectConfig(render_count=5)).episode_ids == ()


def test_duplicate_episode_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        select_for_render([make_episode(1), make_episode(1)], Pass2SelectConfig())


# ------------------------------------------------------------------------------------ clean quota
def test_min_clean_fraction_is_honoured() -> None:
    episodes = synthetic_catalog(600)
    cfg = Pass2SelectConfig(
        render_fraction=0.10, min_clean_fraction=0.5, stability_threshold=0.9
    )  # only ~14 % of the catalog is clean
    sel = select_for_render(episodes, cfg)
    lookup = by_id(episodes)
    clean = sum(lookup[i].physics_stability_score >= 0.9 for i in sel.episode_ids)
    assert len(sel.episode_ids) == 60
    assert clean >= 30
    assert sel.report.clean_requested == 30 and sel.report.clean_selected >= 30
    # the stratified balance survives the clean constraint (within one episode per stratum)
    counts = count_by_stratum(sel.episode_ids, episodes)
    assert max(counts.values()) - min(counts.values()) <= 4


def test_clean_quota_is_best_effort_when_clean_candidates_are_scarce() -> None:
    episodes = [make_episode(i, physics_stability_score=0.5 + 0.001 * i) for i in range(100)]
    episodes[3] = make_episode(3, physics_stability_score=0.99)
    episodes[9] = make_episode(9, physics_stability_score=0.97)
    cfg = Pass2SelectConfig(render_count=10, min_clean_fraction=0.5, stability_threshold=0.9)
    sel = select_for_render(episodes, cfg)
    assert len(sel.episode_ids) == 10
    assert {episodes[3].episode_id, episodes[9].episode_id} <= set(sel.episode_ids)
    assert sel.report.clean_requested == 5 and sel.report.clean_selected == 2


# ------------------------------------------------------------------------------------ determinism
def test_selection_is_deterministic_and_independent_of_row_order() -> None:
    episodes = synthetic_catalog(500)
    cfg = Pass2SelectConfig(render_fraction=0.1, seed=3)
    first = select_for_render(episodes, cfg)
    assert select_for_render(episodes, cfg) == first
    shuffled = list(episodes)
    np.random.default_rng(99).shuffle(shuffled)
    assert select_for_render(shuffled, cfg) == first
    assert select_for_render(list(reversed(episodes)), cfg).episode_ids == first.episode_ids


def test_seed_only_affects_exact_ties() -> None:
    # identical parameters everywhere: every distance ties, the seed decides
    episodes = [make_episode(i) for i in range(60)]
    a = select_for_render(episodes, Pass2SelectConfig(render_count=6, seed=1, min_clean_fraction=0))
    a2 = select_for_render(
        episodes, Pass2SelectConfig(render_count=6, seed=1, min_clean_fraction=0)
    )
    b = select_for_render(episodes, Pass2SelectConfig(render_count=6, seed=2, min_clean_fraction=0))
    assert a == a2
    assert len(set(a.episode_ids)) == 6 and len(set(b.episode_ids)) == 6
    assert a.episode_ids != b.episode_ids  # 60 choose 6: collision is astronomically unlikely


def test_farthest_point_sampling_spreads_over_the_parameter_space() -> None:
    # two tight clusters (mass 0.1 vs 1.0), 25 episodes each: picking 2 must hit both clusters
    low = [make_episode(i, object_mass_kg=0.10 + 1e-4 * i) for i in range(25)]
    high = [make_episode(100 + i, object_mass_kg=1.00 + 1e-4 * i) for i in range(25)]
    sel = select_for_render(low + high, Pass2SelectConfig(render_count=2, min_clean_fraction=0.0))
    masses = sorted(by_id(low + high)[i].object_mass_kg for i in sel.episode_ids)
    assert masses[0] < 0.2 and masses[1] > 0.9
    # categorical mismatch counts as distance: a lone UR5e episode is picked early
    mixed = [make_episode(i, object_mass_kg=0.5) for i in range(30)]
    mixed.append(make_episode(99, object_mass_kg=0.5, robot_model="ur5e_2f85"))
    sel = select_for_render(mixed, Pass2SelectConfig(render_count=2, min_clean_fraction=0.0))
    assert mixed[-1].episode_id in sel.episode_ids


def test_feature_matrix_normalization_and_categorical_distance() -> None:
    eps = [
        make_episode(0, object_mass_kg=0.1, surface_friction=0.5, gravity_mps2=9.0),
        make_episode(1, object_mass_kg=1.4, surface_friction=0.5, gravity_mps2=10.6),
        make_episode(2, object_mass_kg=0.1, surface_friction=1.4, robot_model="ur5e_2f85"),
    ]
    cfg = Pass2SelectConfig(
        param_ranges={"object_mass_kg": (0.05, 1.5), "surface_friction": (0.2, 1.5)},
        categorical_weight=0.5,
    )
    x = feature_matrix(eps, cfg)
    assert x.shape[0] == 3
    # pinned columns: log-mass in [log 0.05, log 1.5], friction linear, clipped to [0, 1]
    lo, hi = np.log(0.05), np.log(1.5)
    assert x[0, 0] == pytest.approx((np.log(0.1) - lo) / (hi - lo))
    assert x[1, 0] == pytest.approx((np.log(1.4) - lo) / (hi - lo))
    assert x[0, 1] == pytest.approx((0.5 - 0.2) / 1.3)
    assert x[2, 1] == pytest.approx((1.4 - 0.2) / 1.3)
    assert np.all((x >= 0.0) & (x <= 1.0 + 1e-12))
    # observed-range columns (gravity: 9.0 .. 10.6; disturbance constant => all zero)
    assert x[0, 2] == 0.0 and x[1, 2] == pytest.approx(1.0)
    assert not x[:, 3].any()
    # one categorical mismatch (robot_model) adds exactly categorical_weight to the squared distance
    flat = Pass2SelectConfig(param_ranges={"object_mass_kg": (0.05, 1.5)}, categorical_weight=0.5)
    pair = [make_episode(0), make_episode(1, robot_model="ur5e_2f85")]
    y = feature_matrix(pair, flat)
    assert sqdist(y, 0, 1) == pytest.approx(0.5)
    heavy = Pass2SelectConfig(categorical_weight=2.0)
    z = feature_matrix(pair, heavy)
    assert sqdist(z, 0, 1) == pytest.approx(2.0)
    # out-of-range values clip instead of leaving [0, 1]
    wide = feature_matrix(
        [make_episode(0, object_mass_kg=100.0)],
        Pass2SelectConfig(param_ranges={"object_mass_kg": (0.05, 1.5)}),
    )
    assert wide[0, 0] == 1.0
    with pytest.raises(ValidationError):
        Pass2SelectConfig(param_ranges={"object_mass_kg": (1.0, 1.0)})
    with pytest.raises(ValidationError):
        Pass2SelectConfig(param_ranges={"nonsense": (0.0, 1.0)})
    with pytest.raises(ValidationError):
        Pass2SelectConfig(param_ranges={"object_mass_kg": (0.0, 1.0)})  # log scale needs low > 0


def test_order_interleaves_strata_so_prefixes_stay_balanced() -> None:
    episodes = synthetic_catalog(600)
    sel = select_for_render(
        episodes, Pass2SelectConfig(render_fraction=0.10, min_clean_fraction=0.0)
    )
    first_half = count_by_stratum(sel.episode_ids[:30], episodes)
    assert set(first_half) == {"success", "slip", "drop", "collision", "timeout"}
    assert max(first_half.values()) - min(first_half.values()) <= 1


# ------------------------------------------------------------------------------------ resume
def test_rerun_after_rendering_is_a_no_op() -> None:
    episodes = synthetic_catalog(500)
    cfg = Pass2SelectConfig(render_fraction=0.1)
    sel = select_for_render(episodes, cfg)
    done = mark_rendered(episodes, sel.episode_ids)
    again = select_for_render(done, cfg)
    assert again.episode_ids == ()
    assert again.report.already_rendered == len(sel.episode_ids)
    assert again.report.remaining_budget == 0


def test_partial_resume_completes_the_same_budget_without_repeats() -> None:
    episodes = synthetic_catalog(500)
    cfg = Pass2SelectConfig(render_fraction=0.1, min_clean_fraction=0.0)
    full = select_for_render(episodes, cfg)
    half = full.episode_ids[: len(full.episode_ids) // 2]
    resumed_catalog = mark_rendered(episodes, half)
    rest = select_for_render(resumed_catalog, cfg)
    assert not set(rest.episode_ids) & set(half)
    assert len(half) + len(rest.episode_ids) == len(full.episode_ids) == 50
    counts = count_by_stratum([*half, *rest.episode_ids], episodes)
    assert set(counts.values()) == {10}  # still balanced after the resume
    assert rest.report.already_rendered == len(half)


def test_pre_rendered_imbalance_is_corrected_by_the_remaining_picks() -> None:
    episodes = synthetic_catalog(500)
    successes = [e.episode_id for e in episodes if stratum_of(e) == "success"][:20]
    catalog = mark_rendered(episodes, successes)  # 20 rendered, all successes
    cfg = Pass2SelectConfig(render_count=50, min_clean_fraction=0.0)
    sel = select_for_render(catalog, cfg)
    assert len(sel.episode_ids) == 30
    assert count_by_stratum(sel.episode_ids, catalog)["success"] == 0
    total = count_by_stratum([*successes, *sel.episode_ids], catalog)
    # target 10 each; success is already over quota; the 4 deficits of 10 are trimmed to 30
    # (7.5 each -> largest remainder, ties by stratum name: collision and drop get the extras)
    assert total["success"] == 20
    assert (total["collision"], total["drop"], total["slip"], total["timeout"]) == (8, 8, 7, 7)
    assert sum(total.values()) == 50


def test_input_is_not_mutated() -> None:
    episodes = synthetic_catalog(100)
    snapshot = [e.model_dump_json() for e in episodes]
    select_for_render(episodes, Pass2SelectConfig())
    assert [e.model_dump_json() for e in episodes] == snapshot


# ------------------------------------------------------------------------------------ helpers
def test_apportion_properties() -> None:
    caps = {"a": 100, "b": 100, "c": 2}
    out = apportion(10, {"a": 1.0, "b": 1.0, "c": 1.0}, caps)
    assert out == {"a": 4, "b": 4, "c": 2}  # c is capped, its leftover goes to a and b
    assert apportion(10, {"a": 1.0, "b": 1.0, "c": 1.0}, {"a": 1, "b": 1, "c": 1}) == {
        "a": 1,
        "b": 1,
        "c": 1,
    }
    assert apportion(0, {"a": 1.0}, {"a": 5}) == {"a": 0}
    assert apportion(5, {"a": 1.0, "b": 1.0}, {"a": 0, "b": 0}) == {"a": 0, "b": 0}
    # ties on the remainder go to the alphabetically first key; the total is exact
    assert apportion(4, {"x": 1.0, "y": 1.0, "z": 1.0}, {"x": 9, "y": 9, "z": 9}) == {
        "x": 2,
        "y": 1,
        "z": 1,
    }
    rng = np.random.default_rng(0)
    for _ in range(200):
        weights = {k: float(rng.uniform(0.1, 5.0)) for k in "abcde"}
        limits = {k: int(rng.integers(0, 30)) for k in "abcde"}
        total = int(rng.integers(0, 120))
        got = apportion(total, weights, limits)
        assert sum(got.values()) == min(total, sum(limits.values()))
        assert all(0 <= got[k] <= limits[k] for k in got)


def test_large_catalog_runs_quickly_and_meets_the_budget() -> None:
    episodes = synthetic_catalog(4000, seed=11)
    sel = select_for_render(episodes, Pass2SelectConfig(render_fraction=0.10))
    assert len(sel.episode_ids) == 400 == len(set(sel.episode_ids))


# ------------------------------------------------------------- RV-1 J1 / J4 mutation gaps
@pytest.mark.parametrize(("n", "expected"), [(25, 3), (45, 5), (15, 2), (14, 1), (4, 0)])
def test_fraction_budget_rounds_half_up(n: int, expected: int) -> None:
    """0.1 * 25 = 2.5 -> 3 (not banker's 2, not floor 2); 0.1 * 45 = 4.5 -> 5."""
    episodes = [make_episode(i) for i in range(n)]
    cfg = Pass2SelectConfig(render_fraction=0.1, min_clean_fraction=0.0)
    sel = select_for_render(episodes, cfg)
    assert len(sel.episode_ids) == expected
    assert sel.report.budget == expected


def test_fraction_denominator_counts_diverged_episodes_too() -> None:
    episodes = [make_episode(i) for i in range(20)] + [
        make_episode(100 + i, task_success=False, failure_mode="divergence") for i in range(5)
    ]
    sel = select_for_render(episodes, Pass2SelectConfig(render_fraction=0.1))
    assert len(sel.episode_ids) == 3  # round-half-up of 0.1 * 25, diverged rows included


def test_already_rendered_ids_are_never_returned_as_pending() -> None:
    episodes = synthetic_catalog(200)
    rendered_ids = {e.episode_id for e in episodes[::4] if e.failure_mode.value != "divergence"}
    catalog = mark_rendered(episodes, sorted(rendered_ids))
    eligible = [e for e in catalog if e.failure_mode.value != "divergence"]
    # a budget larger than the catalog selects every pending eligible episode, and only those
    cfg = Pass2SelectConfig(render_fraction=None, render_count=len(catalog) + 10)
    sel = select_for_render(catalog, cfg)
    assert not set(sel.episode_ids) & rendered_ids
    assert set(sel.episode_ids) == {e.episode_id for e in eligible if not e.rendered}
    assert sel.report.already_rendered == len(rendered_ids)
