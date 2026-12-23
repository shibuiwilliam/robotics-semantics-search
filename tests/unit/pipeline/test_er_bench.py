"""ER-Sim-Bench runner (ADR-0023 D-1, D-4, D-5, D-6): sampler, partitions, dry run, run, batch.

Synthetic worlds only (``_er_fixtures``: irregular stored time, tiny arrays, no lake data, no
MuJoCo, no provider). The ER mock with an oracle that answers from the same ground-truth objects
stands in for the model: with zero noise the scorer must give 1.0 on everything the runner wrote,
which closes the loop request builder -> runner -> lake record -> scorer.
"""

from __future__ import annotations

import ast
import json
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from robosearch.pipeline._er import (
    GroundTruthReader,
    GtConfig,
    load_gt_config,
)
from robosearch.pipeline._er.requests import (
    CounterfactualPair,
    FamilyMember,
    PromptSet,
    T0Frame,
    load_prompt_set,
)
from robosearch.pipeline._er.scoring import (
    BENCH_CAPABILITIES,
    CounterfactualTruth,
    load_scoring_config,
    score_records,
    summarise,
)
from robosearch.pipeline.er_bench import (
    BENCH_TASKS,
    EXIT_NO_PRICE,
    EXIT_OK,
    BenchConfig,
    BenchError,
    BenchRunner,
    BenchSample,
    LakeBenchSource,
    LakeT0Frames,
    PriceQuote,
    RunDir,
    SampleCandidate,
    T0Unavailable,
    ablation_spec,
    bench_partition,
    collect_batch_items,
    decoder_info,
    draw_sample,
    dry_run,
    fewest_visible_subset,
    full_spec,
    load_bench_config,
    load_cf_truth,
    pilot_spec,
    read_sample_candidates,
    request_options,
    run_dir_for,
    submit_batch,
)
from robosearch.providers.base import ERRequest, ProviderInfo
from robosearch.providers.gemini_robotics import build_request
from robosearch.providers.mock_er import MockEmbodiedReasoner, NoiseSpec
from robosearch.schemas.er import (
    ERBox,
    ERBoxList,
    ERCount,
    ERCounterfactualAnswer,
    ERMoment,
    EROutcome,
    ERPoint,
    ERPointList,
    ERProgress,
    ERProgressAnswer,
    ERTemporalAnswer,
    ERTrajectory,
    ERTrajectoryStep,
)
from robosearch.schemas.events import PhysicsEventType as Ev
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Tier
from robosearch.storage.er_store import iter_er_records, read_er_record
from robosearch.storage.lake_paths import LakePaths
from tests.unit.pipeline import _er_fixtures as fx

pytestmark = pytest.mark.unit

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]
REPO = Path(__file__).resolve().parents[3]
H, W = fx.HEIGHT, fx.WIDTH
CONTACT_XYZ = np.array([0.12, -0.05, 0.30])
K_STEPS = {"K0": 0, "K1": 900, "K2": 2999}
VARIANTS = ("success", "slip", "drop", "collision", "timeout")
TASKS = ("pick_and_place", "bin_place", "cluttered_pick")
GPT = "gemini-robotics-er-2-preview"


# ===================================================================================== config
def test_bench_config_pins_the_adr_values() -> None:
    cfg = load_bench_config()
    assert (cfg.sample.size, cfg.sample.seed, cfg.sample.tag) == (200, 7001, 1)
    assert cfg.pilot.size == 8
    assert (cfg.seeds.base, cfg.seeds.ablation_permutation, cfg.seeds.counterfactual) == (
        7001,
        2,
        3,
    )
    assert cfg.corpus.run_id == "bench-diverse" and cfg.corpus.rendered_only
    assert cfg.keyframes.camera == "third_person_cam" and cfg.keyframes.rate_hz == 2.0
    assert cfg.keyframes.k1_rule == "first_at_or_after_contact_start"
    assert cfg.keyframes.rule_id == "kf2fps-v1+k1=first_at_or_after_contact_start"
    assert list(cfg.sample.dimensions) == [
        "shape", "material", "controller_style", "robot",
        "lighting_preset", "distractor_bucket", "outcome",
    ]  # fmt: skip
    assert [b.label for b in cfg.sample.distractor_buckets] == ["0", "2-3", "4-5"]
    assert cfg.partition.thinking_level == "low" and cfg.partition.resolution == (320, 240)
    assert cfg.counterfactual.max_pairs_per_axis == 20
    assert list(cfg.counterfactual.axes) == [
        "surface_friction", "object_mass_kg", "target_object", "controller_style",
    ]  # fmt: skip
    abl = cfg.ablations
    assert {k: v.subset for k, v in abl.items()} == {
        "repeatability": 25,
        "thinking_high": 50,
        "resolution_640": 50,
        "code_execution": 30,
        "two_view": 50,
        "local_baseline": 200,
    }
    assert abl["repeatability"].repeats == (2, 3)
    assert abl["thinking_high"].overrides.thinking_level == "high"
    assert abl["resolution_640"].overrides.resolution == (640, 480)
    assert abl["code_execution"].overrides.tools == ("code_execution",)
    assert abl["two_view"].overrides.views == ("third_person_cam", "wrist_cam")
    assert abl["local_baseline"].exclude_prompts == ("erb-mp4-v1",)
    assert len(cfg.digest()) == 64 and cfg.digest() == load_bench_config().digest()


def test_bench_config_rejects_unknown_keys_and_bad_values(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO / "configs/pipeline/er/bench.yaml").read_text("utf-8"))

    def write(mutate: Callable[[dict[str, Any]], object]) -> Path:
        data = json.loads(json.dumps(raw))
        mutate(data)
        path = tmp_path / "bench.yaml"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    with pytest.raises(ValidationError):
        load_bench_config(write(lambda r: r.update(typo=1)))
    with pytest.raises(ValidationError, match="distinct"):
        load_bench_config(write(lambda r: r["sample"].update(dimensions=["shape", "shape"])))
    with pytest.raises(ValidationError, match="views"):
        load_bench_config(write(lambda r: r["partition"].update(views=["wrist_cam"])))
    with pytest.raises(ValidationError):
        load_bench_config(write(lambda r: r["ablations"]["thinking_high"]["overrides"].update(x=1)))


# ==================================================================================== sampler
SCENARIOS = (
    "bin_place",
    "cluttered_pick",
    "lift_and_hold_with_disturbance",
    "pick_and_place",
    "push_slide",
    "shelf_place",
    "stack",
)
SHAPES = ("box", "capsule", "cylinder", "ellipsoid", "sphere")
MATERIALS = ("wood", "plastic", "metal", "rubber", "none")
STYLES = ("cautious", "nominal", "aggressive")
ROBOTS = ("franka_panda", "ur5e_2f85")
LIGHTS = ("default", "warm", "dim", "cool", "bright")
BUCKETS = ("0", "2-3", "4-5")
OUTCOMES = ("success", "slip", "drop", "collision", "timeout")


def candidates(per_scenario: Sequence[int], *, seed: int = 3) -> list[SampleCandidate]:
    rng = np.random.default_rng(seed)
    out: list[SampleCandidate] = []
    k = 0
    for scenario, n in zip(SCENARIOS, per_scenario, strict=True):
        for _ in range(n):
            k += 1
            values = {
                "shape": SHAPES[int(rng.integers(5))],
                "material": MATERIALS[int(rng.choice(5, p=[0.3, 0.2, 0.2, 0.25, 0.05]))],
                "controller_style": STYLES[int(rng.integers(3))],
                "robot": ROBOTS[int(rng.integers(2))],
                "lighting_preset": LIGHTS[int(rng.integers(5))],
                "distractor_bucket": BUCKETS[int(rng.choice(3, p=[0.85, 0.08, 0.07]))],
                "outcome": OUTCOMES[int(rng.integers(5))],
            }
            out.append(SampleCandidate(f"01KB3W4W0KHD0FKY7GT3Q1{k:04d}", scenario, values))
    return out


BENCH_LIKE = (77, 90, 74, 88, 96, 93, 82)  # rendered bench-diverse episodes per scenario


@pytest.fixture(scope="module")
def cfg() -> BenchConfig:
    return load_bench_config()


@pytest.fixture(scope="module")
def sample200(cfg: BenchConfig) -> BenchSample:
    return draw_sample(candidates(BENCH_LIKE), cfg)


def test_sample_size_and_quotas_follow_the_adr(sample200: BenchSample) -> None:
    s = sample200
    assert len(s.episode_ids) == 200 == len(set(s.episode_ids))
    assert dict(s.quotas) == {
        "bin_place": 29,
        "cluttered_pick": 29,
        "lift_and_hold_with_disturbance": 29,
        "pick_and_place": 29,  # four scenarios of 29 in name order ...
        "push_slide": 28,
        "shelf_place": 28,
        "stack": 28,  # ... and three of 28
    }
    assert {k: len(v) for k, v in s.ranked.items()} == dict(s.quotas)
    assert not s.shortfall and s.episode_ids == tuple(sorted(s.episode_ids))
    assert s.n_candidates == sum(BENCH_LIKE)


def test_sample_covers_every_value_of_every_dimension_in_every_scenario(
    sample200: BenchSample, cfg: BenchConfig
) -> None:
    """The greedy rare-value-first rule: with 28-29 picks every value present is represented."""
    values = {c.episode_id: c.values for c in candidates(BENCH_LIKE)}
    pool = candidates(BENCH_LIKE)
    for scenario, picks in sample200.ranked.items():
        in_pool = [c for c in pool if c.scenario == scenario]
        for dim in ("shape", "material", "controller_style", "robot", "lighting_preset"):
            expected = {c.values[dim] for c in in_pool}
            assert {values[e][dim] for e in picks} == expected, (scenario, dim)
        # the rare buckets are represented early (rare-value-first), not at the end
        buckets = [values[e]["distractor_bucket"] for e in picks]
        assert {"2-3", "4-5"} <= set(buckets[:12])
    assert sample200.stratum_counts(cfg.sample.dimensions)["scenario"]["bin_place"] == 29


def test_a_unique_rare_value_is_picked_early() -> None:
    cfg = load_bench_config()
    pool = candidates((40,) * 7)
    victim = pool[5]
    values = dict(victim.values, material="gold")  # one candidate of scenario 1 has a unique value
    pool[5] = SampleCandidate(victim.episode_id, victim.scenario, values)
    sample = draw_sample(pool, cfg)
    rank = sample.ranked[victim.scenario].index(victim.episode_id)
    assert rank < 12, rank  # unseen values come first, but several are unseen at the start


def test_sample_is_deterministic_and_independent_of_input_order(cfg: BenchConfig) -> None:
    pool = candidates(BENCH_LIKE)
    a = draw_sample(pool, cfg)
    b = draw_sample(list(reversed(pool)), cfg)
    assert a == b and a.digest() == b.digest()
    c = draw_sample(
        pool, cfg.model_copy(update={"sample": cfg.sample.model_copy(update={"tag": 9})})
    )
    assert c.episode_ids != a.episode_ids or c.ranked != a.ranked  # another tag, another stream


def test_sample_uses_only_explicit_generators(cfg: BenchConfig) -> None:
    state = np.random.get_state()[1].copy()  # noqa: NPY002 - the test inspects the global state
    draw_sample(candidates(BENCH_LIKE), cfg)
    assert bool((np.random.get_state()[1] == state).all())  # noqa: NPY002
    source = (REPO / "src/robosearch/pipeline/er_bench.py").read_text("utf-8")
    assert "np.random.seed" not in source and "random.random(" not in source.replace(
        "rng.random(", ""
    )


def test_pilot_is_round_robin_over_scenarios_first_ranked(sample200: BenchSample) -> None:
    s = sample200
    assert len(s.pilot_ids) == 8
    names = sorted(s.ranked)
    for k, eid in enumerate(s.pilot_ids):
        assert eid == s.ranked[names[k % 7]][k // 7]
    # the eighth is the second-ranked episode of the first scenario
    assert s.pilot_ids[7] == s.ranked["bin_place"][1] != s.pilot_ids[0]


def test_ablation_permutation_is_seeded_and_subsets_are_nested(
    sample200: BenchSample, cfg: BenchConfig
) -> None:
    s = sample200
    rng = np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(2,)))
    expected = [s.episode_ids[int(i)] for i in rng.permutation(len(s.episode_ids))]
    assert list(s.permutation) == expected  # ADR D-4: tag 2
    assert set(s.permutation) == set(s.episode_ids)
    assert s.subset(25) == s.subset(50)[:25] and s.subset(50) == s.permutation[:50]
    with pytest.raises(ValueError, match=">= 0"):
        s.subset(-1)
    assert s.subset(0) == ()


def test_small_scenarios_are_reported_not_redistributed(cfg: BenchConfig) -> None:
    pool = candidates((30, 30, 5, 30, 30, 30, 30))
    s = draw_sample(pool, cfg)
    assert dict(s.shortfall) == {"lift_and_hold_with_disturbance": 29 - 5}
    assert len(s.ranked["lift_and_hold_with_disturbance"]) == 5 and len(s.episode_ids) == 176
    with pytest.raises(BenchError, match="no candidates"):
        draw_sample([], cfg)


def test_report_strata_and_json_are_clean(sample200: BenchSample, cfg: BenchConfig) -> None:
    strata = sample200.report_strata(cfg.sample.report_dimensions)
    assert set(strata) == set(sample200.episode_ids)
    assert set(next(iter(strata.values()))) == {"material", "controller_style", "lighting_preset"}
    text = json.dumps(sample200.to_json())
    assert "/Users" not in text and "tmp" not in text
    assert sample200.to_json()["schema"] == "er-bench-sample-v1"


def test_report_strata_come_from_the_catalog_for_hosts_outside_the_sample(
    cfg: BenchConfig, tmp_path: Path
) -> None:
    """A counterfactual host outside the 200-sample gets material, style and lighting from the lake
    catalog, with the same values the sampler would have used (P7-A2f)."""
    from robosearch.pipeline.er_bench import catalog_strata_reader, read_report_strata
    from robosearch.storage.catalog import Catalog
    from tests.unit.schemas._examples import episode_data

    lake = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    rows: list[dict[str, object]] = []
    for i, (material, style, light) in enumerate(
        [("metal", "smooth", "dim"), ("wood", "aggressive", "default"), (None, None, "bright")]
    ):
        row = episode_data()
        row["episode_id"] = f"01JSTRATA0000000000000000{i}"
        row["run_id"] = cfg.corpus.run_id
        row["controller_params"] = {
            **({"material_class": material} if material else {}),
            **({"controller_style": style} if style else {}),
            "target_object": "capsule",
        }
        row["lighting_preset"] = light
        rows.append(row)
    Catalog(lake).append_episodes(rows)
    ids = [str(r["episode_id"]) for r in rows]

    got = read_report_strata(lake, cfg, [ids[2], ids[0]])
    assert list(got) == sorted([ids[0], ids[2]])
    assert got[ids[0]] == {
        "material": "metal",
        "controller_style": "smooth",
        "lighting_preset": "dim",
    }
    # a value that the catalog does not carry is the configured missing value, as in the sampler
    assert got[ids[2]] == {
        "material": cfg.sample.missing_value,
        "controller_style": cfg.sample.missing_value,
        "lighting_preset": "bright",
    }
    # the same values as the sampler's candidates (one helper behind both)
    pool = {c.episode_id: c.values for c in read_sample_candidates(lake, cfg)}
    assert set(pool) == set(ids)
    for eid in ids:
        want = {d: pool[eid][d] for d in cfg.sample.report_dimensions}
        assert read_report_strata(lake, cfg, [eid])[eid] == want
    assert dict(catalog_strata_reader(lake, cfg)([ids[1]])) == read_report_strata(
        lake, cfg, [ids[1]]
    )
    with pytest.raises(BenchError, match="not in the catalog"):
        read_report_strata(lake, cfg, ["01JMISSING000000000000000A"])


def test_code_execution_subset_takes_the_fewest_visible_pixels() -> None:
    px = {f"e{i}": 20 + i for i in range(10)}
    assert fewest_visible_subset(px, n=3) == ("e0", "e1", "e2")
    assert fewest_visible_subset(px, n=3, min_visible_px=25) == ("e5", "e6", "e7")
    assert fewest_visible_subset({"b": 5, "a": 5}, n=2) == ("a", "b")  # ties by episode id


@pytest.mark.skipif(
    not (REPO / "data/lake/catalog/episodes.parquet").is_file(), reason="no bench-diverse lake"
)
def test_real_bench_diverse_sample_is_balanced(cfg: BenchConfig) -> None:  # pragma: no cover - data
    from robosearch.pipeline.er_bench import read_sample_candidates

    lake = LakePaths(root=uri_from_local_path(REPO / "data/lake"))
    pool = read_sample_candidates(lake, cfg)
    if len(pool) != 600:
        pytest.skip("the lake is not the 600-episode bench-diverse corpus")
    sample = draw_sample(pool, cfg)
    assert len(sample.episode_ids) == 200 and not sample.shortfall
    counts = sample.stratum_counts(cfg.sample.dimensions)
    assert sorted(counts["scenario"].values()) == [28, 28, 28, 29, 29, 29, 29]
    assert set(counts["material"]) == set(MATERIALS)
    assert set(counts["outcome"]) == set(OUTCOMES) and min(counts["outcome"].values()) >= 30
    assert counts["distractor_bucket"]["4-5"] >= 10 and set(counts["robot"]) == set(ROBOTS)
    from collections import Counter

    from robosearch.pipeline.er_bench import read_counterfactual_pairs

    pairs = read_counterfactual_pairs(lake, cfg)
    by_axis = Counter(p.axis for p in pairs)
    assert dict(by_axis) == {
        "surface_friction": 19,
        "object_mass_kg": 9,
        "target_object": 20,  # capped (24 qualifying families)
        "controller_style": 9,
    }  # the measured 57 pairs of ADR D-1
    assert pairs == read_counterfactual_pairs(lake, cfg)  # seeded, repeatable
    for p in pairs:
        failing = p.a if p.failing_choice == "A" else p.b
        passing = p.b if p.failing_choice == "A" else p.a
        assert not failing.task_success and passing.task_success


# ================================================================================== partitions
def info(
    *,
    provider: str = "gemini_api",
    model: str = GPT,
    tier: Tier = Tier.API,
    task: str = "er_bench",
    revision: str | None = None,
) -> ProviderInfo:
    return ProviderInfo(provider=provider, model=model, revision=revision, tier=tier, task=task)


def test_partition_ids_follow_the_provider_prompt_version_and_options(cfg: BenchConfig) -> None:
    prompts = load_prompt_set()
    base = request_options(cfg.partition)
    pid = bench_partition(info(), prompts, cfg, base)
    assert pid.partition_id.startswith(f"{GPT}__erb-v1__")
    assert pid.options["keyframe_rule"] == "kf2fps-v1+k1=first_at_or_after_contact_start"
    assert pid.options["store"] is False and pid.options["caps"] == prompts.caps("low")
    assert bench_partition(info(), prompts, cfg, base) == pid  # a pure function
    # every ablation that changes an option is its own partition; repeatability is not
    ids = {
        name: bench_partition(
            info(), prompts, cfg, request_options(cfg.partition, cfg.ablations[name].overrides)
        ).partition_id
        for name in cfg.ablations
    }
    assert ids["repeatability"] == ids["local_baseline"] == pid.partition_id
    assert (
        len(
            {
                ids["thinking_high"],
                ids["resolution_640"],
                ids["code_execution"],
                ids["two_view"],
                pid.partition_id,
            }
        )
        == 5
    )
    assert ids["thinking_high"] != ids["code_execution"]  # both cap_set high, other tools/thinking
    # a different K1 rule or prompt version or provider identity is a new partition
    other_k1 = cfg.model_copy(
        update={"keyframes": cfg.keyframes.model_copy(update={"k1_rule": "nearest"})}
    )
    assert bench_partition(info(), prompts, other_k1, base).partition_id != pid.partition_id
    assert bench_partition(info(model="x-er"), prompts, cfg, base).partition_id != pid.partition_id
    local = info(
        provider="mlx_local", model="mlx-community/Qwen2-VL-2B-Instruct-4bit", tier=Tier.LOCAL,
        task="er_baseline", revision="01af461cdb9574acc09084a0ef94e216e142b085",
    )  # fmt: skip
    local_id = bench_partition(local, prompts, cfg, base).partition_id
    assert local_id.startswith("mlx-community-qwen2-vl-2b-instruct-4bit-r01af461c__erb-v1__")
    assert bench_partition(
        info(provider="mock", model="mock", revision="mock", tier=Tier.MOCK), prompts, cfg, base
    ).partition_id.startswith("mock__")


def test_specs_pilot_full_and_ablations(sample200: BenchSample, cfg: BenchConfig) -> None:
    pilot, full = pilot_spec(sample200, cfg), full_spec(sample200, cfg)
    assert pilot.episode_ids == sample200.pilot_ids and not pilot.with_counterfactual
    assert pilot.options == full.options and full.with_counterfactual
    assert full.episode_ids == sample200.episode_ids and full.wants("erb-mp4-v1/all")
    rep = ablation_spec("repeatability", sample200, cfg)
    assert rep.episode_ids == sample200.subset(25) and rep.repeats == (2, 3)
    assert rep.wants("erb-temporal-v1/all") and not rep.wants("erb-boxes-v1/K1")
    high = ablation_spec("thinking_high", sample200, cfg)
    assert high.options.thinking_level == "high" and high.options.cap_set == "high"
    assert high.wants("erb-count-v1/K0") and not high.wants("erb-progress-v1/c1")
    two = ablation_spec("two_view", sample200, cfg)
    assert two.options.views == (
        "third_person_cam",
        "wrist_cam",
    ) and two.episode_ids == sample200.subset(50)
    base = ablation_spec("local_baseline", sample200, cfg)
    assert not base.wants("erb-mp4-v1/all") and base.wants("erb-boxes-v1/K1")
    assert len(base.episode_ids) == 200 and base.with_counterfactual
    with pytest.raises(BenchError, match="needs subset_ids"):
        ablation_spec("code_execution", sample200, cfg)
    subset = fewest_visible_subset({e: i for i, e in enumerate(sample200.episode_ids)}, n=30)
    ce = ablation_spec("code_execution", sample200, cfg, subset_ids=subset)
    assert len(ce.episode_ids) == 30 and ce.options.tools == ("code_execution",)
    with pytest.raises(BenchError, match="outside the sample"):
        ablation_spec("code_execution", sample200, cfg, subset_ids=["nope"])
    with pytest.raises(BenchError, match="unknown ablation"):
        ablation_spec("nonsense", sample200, cfg)


# ===================================================================================== the world
def _ulid(i: int) -> str:
    return f"01KB3W4W0KHD0FKY7GT3Q1{i:04d}"


def _variant(name: str) -> tuple[bool, str, dict[str, float], tuple[Any, ...]]:
    if name == "success":
        return True, "none", {}, ()
    if name == "slip":
        return False, "slip", {"slip_onset_sec": 2.5}, (fx.event(Ev.GRASP_LOSS, 2.5),)
    if name == "drop":
        return False, "drop", {"drop_onset_sec": 2.0}, (fx.event(Ev.OBJECT_DROP, 2.0),)
    if name == "collision":
        c = {"collision_onset_sec": 1.5}
        return False, "collision", c, (fx.event(Ev.COLLISION_UNEXPECTED, 1.5),)
    return False, "timeout", {}, ()


def _k_layout(name: str) -> NDArray[np.int32]:
    robot = (0, 40, 0, 60)
    target = (100, 120, 100, 130)
    distractor = (50, 65, 200, 215)
    obstacle = (150, 180, 40, 70)
    bin_ = (150, 200, 220, 300)
    if name == "K2":  # the target left the view
        return fx.seg_frame(robot=robot, obstacle_1=obstacle, bin=bin_)
    return fx.seg_frame(
        robot=robot, object_cylinder=target, distractor_1=distractor, obstacle_1=obstacle, bin=bin_
    )


class World:
    """``n`` synthetic episodes (one stored time axis and frame set) that the runner can open."""

    def __init__(self, n: int, gt: GtConfig) -> None:
        self.gt = gt
        self.trace = fx.pick_place_trace()
        self.inputs = fx.goal_inputs(
            self.trace.time_sec, self.trace.pos, contact=self.trace.contact
        )
        self.ids = [_ulid(i + 1) for i in range(n)]
        self.variant = {e: VARIANTS[i % 5] for i, e in enumerate(self.ids)}
        self.task = {e: TASKS[i % 3] for i, e in enumerate(self.ids)}
        self.ordinal = {e: i for i, e in enumerate(self.ids)}
        self.windows = fx.default_windows()
        time = self.trace.time_sec
        probe = self._build(self.ids[0])
        comp = probe.completion()
        assert comp.index is not None
        onsets = [int(np.abs(time - t).argmin()) for t in (1.5, 2.0, 2.5)]
        steps = sorted({*K_STEPS.values(), *range(0, 3000, 250), comp.index, *onsets})
        segs = [_k_layout("K1") for _ in steps]
        for tag, step in K_STEPS.items():
            segs[steps.index(step)] = _k_layout(tag)
        self.frames = fx.make_frames(time, steps, segs)
        self._oracle_readers: dict[str, GroundTruthReader] = {}

    def _build(self, episode_id: str) -> GroundTruthReader:
        ok, mode, metrics, events = _variant(self.variant[episode_id])
        facts = replace(
            fx.facts(
                task_type=self.task[episode_id],
                task_success=ok,
                failure_mode=mode,
                metrics=dict(metrics),
                parts=fx.layout_parts(),
            ),
            episode_id=episode_id,
        )
        contact_start = fx.event(Ev.CONTACT_START, float(self.trace.time_sec[900]))
        return GroundTruthReader.from_parts(
            config=self.gt,
            facts=facts,
            time_sec=self.trace.time_sec,
            goal_spec=fx.place_spec(),
            goal_inputs=self.inputs,
            phase_windows=self.windows,
            events=(contact_start, *events),
            frames=getattr(self, "frames", None),
            entity_map=fx.entity_map(),
            camera_service=fx.FakeCameraService(contact_by_step={900: CONTACT_XYZ}),
        )

    def make_reader(self, episode_id: str) -> GroundTruthReader:
        return self._build(episode_id)

    def oracle_reader(self, episode_id: str) -> GroundTruthReader:
        if episode_id not in self._oracle_readers:
            self._oracle_readers[episode_id] = self._build(episode_id)
        return self._oracle_readers[episode_id]

    def stamps(self) -> F64:
        return np.asarray(self.frames.timestamps_sec, dtype=np.float64)

    def expected_requests(self, episode_id: str) -> int:
        """10 unconditional + trajectory (bin_place, cluttered_pick) + count + contact."""
        return 10 + int(self.task[episode_id] in ("bin_place", "cluttered_pick")) + 1 + 1


class FakeStream:
    def __init__(self, world: World, ordinal: int) -> None:
        self._world = world
        self._ordinal = ordinal

    @property
    def timestamps_sec(self) -> F64:
        return self._world.stamps()

    def read_frames(self, indices: Sequence[int]) -> U8:
        out = np.zeros((len(indices), H, W, 3), dtype=np.uint8)
        out[:, 0, 0, 0] = self._ordinal  # the oracle reads the episode from the pixels
        for k, i in enumerate(indices):
            out[k, 0, 0, 1] = int(i) % 251
        return out


class FakeMedia:
    def __init__(self, world: World, missing: frozenset[str] = frozenset()) -> None:
        self._world = world
        self._missing = missing

    def open_stream(self, episode_id: str, camera: str) -> FakeStream | None:
        if camera != "third_person_cam" or episode_id in self._missing:
            return None
        return FakeStream(self._world, self._world.ordinal[episode_id])


class FakeT0:
    def __init__(self, world: World, missing: frozenset[str] = frozenset()) -> None:
        self._world = world
        self._missing = missing

    def t0_frame(self, episode_id: str) -> T0Frame:
        if episode_id in self._missing:
            raise T0Unavailable(episode_id)
        image = np.zeros((H, W, 3), dtype=np.uint8)
        image[0, 0, 0] = self._world.ordinal[episode_id]
        return T0Frame(image=image, t_sec=0.0, frame_index=0)


# ---------------------------------------------------------------------------------- the oracle
def _norm(u: float, v: float) -> tuple[int, int]:
    return round(v / H * 1000), round(u / W * 1000)


def _center(mask: NDArray[np.bool_]) -> tuple[int, int]:
    rr, cc = np.nonzero(mask)
    return _norm(float(cc.mean()) + 0.5, float(rr.mean()) + 0.5)


def make_oracle(
    world: World, prompts: PromptSet, pairs: Mapping[tuple[int, int], CounterfactualPair]
) -> Callable[[ERRequest, type[BaseModel]], BaseModel]:
    def head(template: str) -> str:
        text = template.strip()
        marks = ("{shape}", "{goal}", "{task_sentence}", "{a_text}", "{b_text}")
        cuts = [text.find(m) for m in marks if m in text]
        return text[: min([*cuts, 80])]

    heads = {pid: head(spec.template) for pid, spec in prompts.prompts.items()}
    assert len(set(heads.values())) == len(heads)  # every prompt is recognisable by its head

    def prompt_id(text: str) -> str:
        found = [pid for pid, head in heads.items() if text.startswith(head)]
        assert len(found) == 1, (text[:40], found)
        return found[0]

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        pid = prompt_id(request.prompt)
        if pid == "erb-mp4-v1":
            ordinal = int(request.video[-1]) if request.video else -1
            reader = world.oracle_reader(world.ids[ordinal])
            return ERMoment(completion_time_seconds=reader.completion().time_sec)
        if pid == "erb-cf-v1":
            key = (int(request.frames[0].image[0, 0, 0]), int(request.frames[1].image[0, 0, 0]))
            return ERCounterfactualAnswer(choice=pairs[key].failing_choice)
        ep = world.ids[int(request.frames[0].image[0, 0, 0])]
        reader = world.oracle_reader(ep)
        facts = reader.facts
        if pid in ("erb-point-named-v1", "erb-point-all-v1", "erb-contact-v1", "erb-boxes-v1",
                   "erb-count-v1", "erb-traj-v1"):  # fmt: skip
            j = reader.frame_index_at_time(request.frames[0].t_sec)
            fgt = reader.frame_ground_truth(j)
            if pid == "erb-point-named-v1":
                target = fgt.target
                if target is None or not target.visible:
                    return ERPointList(items=())
                y, x = _center(target.mask)
                return ERPointList(items=(ERPoint(y=y, x=x, label="cylinder"),))
            if pid == "erb-point-all-v1":
                kinds = {"object", "distractor", "obstacle", "stack_base", "bin", "robot"}
                pts = [
                    ERPoint(y=_center(e.mask)[0], x=_center(e.mask)[1], label="item")
                    for e in fgt.entities
                    if e.visible and e.kind in kinds
                ]
                return ERPointList(items=tuple(pts))
            if pid == "erb-contact-v1":
                cp = reader.contact_pixel(j)
                assert cp is not None and cp.in_image
                return ERPointList(items=(ERPoint(y=round(cp.y), x=round(cp.x), label="touch"),))
            if pid == "erb-boxes-v1":
                boxes: list[ERBox] = []
                for tb in fgt.truth_boxes():
                    y0, x0 = _norm(tb.box.u0, tb.box.v0)
                    y1, x1 = _norm(tb.box.u1, tb.box.v1)
                    boxes.append(ERBox(y=y0, x=x0, y2=y1, x2=x1, label=str(tb.family)))
                return ERBoxList(items=tuple(boxes))
            if pid == "erb-count-v1":
                return ERCount(count=fgt.counts().total)
            target = fgt.target
            assert target is not None
            y0, x0 = _center(target.mask)
            region = fgt.region_mask()
            y1, x1 = _center(region) if region is not None else _norm(250.0, 110.0)
            return ERTrajectory(
                steps=(
                    ERTrajectoryStep(step=0, y=y0, x=x0, action="grasp"),
                    ERTrajectoryStep(step=1, y=y1, x=x1, action="place"),
                )
            )
        if pid == "erb-temporal-v1":
            comp = reader.completion().time_sec
            fail = reader.failure_times().monitor_sec
            modes = {"slip": "not_completed", "drop": "object_dropped", "collision": "collision"}
            outcome = (
                "success" if facts.task_success else modes.get(facts.failure_mode, "not_completed")
            )

            def label_of(t: float | None) -> str | None:
                if t is None:
                    return None
                # ER can only name a labelled frame: the one nearest to the true time
                return min(request.frames, key=lambda f: abs(f.t_sec - t)).label

            return ERTemporalAnswer(
                completion_frame=label_of(comp),
                failure_frame=label_of(fail),
                outcome=EROutcome(outcome),
            )
        assert pid == "erb-progress-v1"
        res = reader.progress_at(request.frames[-1].t_sec)
        return ERProgressAnswer(progress=res.bucket if res.bucket is not None else ERProgress.b0_20)

    return oracle


# ------------------------------------------------------------------------------------- harness
@dataclass
class Rig:
    world: World
    lake: LakePaths
    cfg: BenchConfig
    prompts: PromptSet
    sample: BenchSample
    pairs: tuple[CounterfactualPair, ...]
    source: LakeBenchSource
    root: Path

    def oracle_map(self) -> dict[tuple[int, int], CounterfactualPair]:
        return {
            (self.world.ordinal[p.a.episode_id], self.world.ordinal[p.b.episode_id]): p
            for p in self.pairs
        }

    def reasoner(
        self, *, noise: NoiseSpec | None = None, task: str = "er_bench"
    ) -> MockEmbodiedReasoner:
        oracle = make_oracle(self.world, self.prompts, self.oracle_map())
        return MockEmbodiedReasoner(oracle, noise=noise, task=task)

    def runner(
        self,
        reasoner: MockEmbodiedReasoner,
        *,
        t0: FakeT0 | None = None,
        probe: Callable[[], float] | None = None,
    ) -> BenchRunner:
        return BenchRunner(
            self.lake,
            reasoner,
            self.source,
            self.prompts,
            self.cfg,
            t0_source=t0 or FakeT0(self.world),
            gt_config=self.world.gt,
            spend_probe=probe,
        )

    def expected_calls(self, episodes: Sequence[str]) -> int:
        return sum(self.world.expected_requests(e) for e in episodes)


def make_pairs(world: World, n: int) -> tuple[CounterfactualPair, ...]:
    out: list[CounterfactualPair] = []
    axes = ("surface_friction", "object_mass_kg", "target_object")
    for k in range(n):
        a_id, b_id = world.ids[2 * k], world.ids[2 * k + 1]
        axis = axes[k % 3]
        fail: Literal["A", "B"] = "A" if k % 2 == 0 else "B"
        va: float | str = 0.2 if axis != "target_object" else "box"
        vb: float | str = 1.4 if axis != "target_object" else "capsule"
        a = FamilyMember(a_id, 0, fail != "A", va, "box")
        b = FamilyMember(b_id, 1, fail != "B", vb, "box")
        prior: Literal["A", "B"] | None = "A" if axis == "surface_friction" else None
        out.append(CounterfactualPair(f"vf-{k:02d}", axis, "bin_place", a, b, fail, prior))
    return tuple(out)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cfg: BenchConfig) -> Rig:
    gt = load_gt_config()
    world = World(12, gt)
    root = tmp_path / "lake"
    lake = LakePaths(root=uri_from_local_path(root))
    for ep in world.ids:  # the stored MP4 of the documented-prompt item: bytes tagged by episode
        video = root / "episodes" / ep / "third_person_cam.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"mp4-bytes" + bytes([world.ordinal[ep]]))

    def fake_open(
        lake_arg: object, episode_id: str, *, config: GtConfig | None = None, **kw: object
    ) -> GroundTruthReader:
        del lake_arg, config, kw
        return world.make_reader(episode_id)

    monkeypatch.setattr(GroundTruthReader, "open", staticmethod(fake_open))
    pool = [
        SampleCandidate(
            ep,
            world.task[ep],
            {
                "shape": "cylinder",
                "material": ("wood", "metal", "rubber", "plastic")[i % 4],
                "controller_style": ("cautious", "nominal", "aggressive")[i % 3],
                "robot": "franka_panda",
                "lighting_preset": ("default", "warm", "dim", "cool", "bright")[i % 5],
                "distractor_bucket": "0",
                "outcome": world.variant[ep],
            },
        )
        for i, ep in enumerate(world.ids)
    ]
    sample = draw_sample(pool, cfg)
    assert len(sample.episode_ids) == 12
    prompts = load_prompt_set()
    return Rig(
        world=world,
        lake=lake,
        cfg=cfg,
        prompts=prompts,
        sample=sample,
        pairs=make_pairs(world, 5),
        source=LakeBenchSource(lake, cfg.keyframes, media=FakeMedia(world), gt_config=gt),
        root=root,
    )


# ============================================================================ end to end
def test_oracle_run_scores_perfectly_through_the_real_scorer(rig: Rig, tmp_path: Path) -> None:
    spec = full_spec(rig.sample, rig.cfg)
    runner = rig.runner(rig.reasoner())
    run_dir = RunDir(run_dir_for(tmp_path / "runs", "t1"))
    report = runner.run(spec, run_dir=run_dir, sample=rig.sample, pairs=rig.pairs)
    expected = rig.expected_calls(spec.episode_ids) + len(rig.pairs)
    assert (report.n_called, report.n_ok, report.n_failed) == (expected, expected, 0)
    assert report.n_cf_done == len(rig.pairs) and not report.skipped and report.stopped is None
    assert runner.reasoner.info.task in BENCH_TASKS
    pid = runner.partition(spec).partition_id
    records = list(iter_er_records(rig.lake, pid))
    assert len(records) == 12
    for rec in records:
        assert rec.partition.partition_id == pid and rec.partition.prompt_version == "erb-v1"
        ids = [i.item_id for i in rec.items]
        assert "erb-temporal-v1/all" in ids and "erb-mp4-v1/all" in ids
        assert all(i.status == "ok" for i in rec.items)
    truth = load_cf_truth(run_dir.path)
    assert truth == {
        (p.host_episode_id, f"erb-cf-v1/{p.tag}"): CounterfactualTruth(
            p.failing_choice, p.axis, p.prior_choice
        )
        for p in rig.pairs
    }
    scfg = load_scoring_config()
    score_set = score_records(
        records,
        rig.world.make_reader,
        cfg=scfg,
        strata=rig.sample.report_strata(rig.cfg.sample.report_dimensions),
        cf_truth=truth,
    )
    summary = summarise(score_set, scfg, rig.world.gt)
    assert summary.inputs["items_failed"] == 0
    for cap in (*BENCH_CAPABILITIES, "moment_mp4"):
        cell = summary.capabilities[cap]["metrics"]["primary"]["overall"]
        assert cell["n_units"] > 0, cap
        assert cell["rate"] == 1.0, (cap, cell)


def test_second_run_repeats_nothing_and_asks_the_reasoner_nothing(rig: Rig, tmp_path: Path) -> None:
    spec = full_spec(rig.sample, rig.cfg)
    run_dir = RunDir(tmp_path / "run")
    first = rig.reasoner()
    rig.runner(first).run(spec, run_dir=run_dir, pairs=rig.pairs)
    second = rig.reasoner()
    report = rig.runner(second).run(spec, run_dir=run_dir, pairs=rig.pairs)
    assert second.call_count == 0 and report.n_called == 0
    assert report.n_episodes_done_before == 12 and report.n_cf_done == len(rig.pairs)
    assert report.n_already_recorded == len(rig.pairs)
    # without a run directory (no done markers) the items themselves prevent repeats
    third = rig.reasoner()
    report = rig.runner(third).run(spec, pairs=rig.pairs)
    assert third.call_count == 0 and report.n_already_recorded == rig.expected_calls(
        spec.episode_ids
    ) + len(rig.pairs)


class Killer(MockEmbodiedReasoner):
    """A reasoner whose process 'dies' (an unclassifiable error) at the k-th call."""

    def __init__(self, oracle: Any, kill_at: int) -> None:
        super().__init__(oracle)
        self._kill_at = kill_at
        self.n = 0

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> Any:
        self.n += 1
        if self.n == self._kill_at:
            raise RuntimeError("simulated kill")
        return super().reason_json(
            request, schema, max_retries=max_retries, timeout_sec=timeout_sec
        )


def test_a_killed_run_resumes_without_repeating_a_finished_item(rig: Rig, tmp_path: Path) -> None:
    spec = full_spec(rig.sample, rig.cfg)
    total = rig.expected_calls(spec.episode_ids) + len(rig.pairs)
    run_dir = RunDir(tmp_path / "run")
    oracle = make_oracle(rig.world, rig.prompts, rig.oracle_map())
    killed = Killer(oracle, kill_at=30)  # in the middle of the third episode
    runner = rig.runner(killed)
    with pytest.raises(RuntimeError, match="simulated kill"):
        runner.run(spec, run_dir=run_dir, pairs=rig.pairs)
    pid = runner.partition(spec).partition_id
    stored = sum(len(r.items) for r in iter_er_records(rig.lake, pid))
    assert stored == 29  # every answer before the kill is in the lake, the 30th is not
    events = run_dir.events()
    assert events[-1]["event"] == "run_stopped" and events[-1]["error"] == "RuntimeError"
    assert [e["event"] for e in events].count("episode_done") == 2
    # resume with a fresh process: only the missing items are asked
    resumed = rig.reasoner()
    report = rig.runner(resumed).run(spec, run_dir=run_dir, pairs=rig.pairs)
    assert resumed.call_count == total - 29 and report.n_called == total - 29
    assert report.n_episodes_done_before == 2
    assert sum(len(r.items) for r in iter_er_records(rig.lake, pid)) == total
    third = rig.reasoner()
    rig.runner(third).run(spec, run_dir=run_dir, pairs=rig.pairs)
    assert third.call_count == 0  # and again: nothing to do


def test_pilot_records_are_reused_by_the_full_run(rig: Rig) -> None:
    pilot, full = pilot_spec(rig.sample, rig.cfg), full_spec(rig.sample, rig.cfg)
    r1 = rig.reasoner()
    rig.runner(r1).run(pilot)
    assert r1.call_count == rig.expected_calls(pilot.episode_ids)
    r2 = rig.reasoner()
    rig.runner(r2).run(full, pairs=rig.pairs)
    assert r2.call_count == rig.expected_calls(full.episode_ids) - r1.call_count + len(rig.pairs)
    assert rig.runner(r1).partition(pilot) == rig.runner(r2).partition(full)  # one partition


def test_failed_items_are_recorded_and_retried(rig: Rig) -> None:
    spec = pilot_spec(rig.sample, rig.cfg)
    bad = rig.reasoner(noise=NoiseSpec(fail_prob=1.0, seed=1))
    report = rig.runner(bad).run(spec)
    n = rig.expected_calls(spec.episode_ids)
    assert (report.n_called, report.n_failed, report.n_ok) == (n, n, 0)
    pid = rig.runner(bad).partition(spec).partition_id
    first = read_er_record(rig.lake, spec.episode_ids[0], pid)
    assert first is not None and {i.error_class.value for i in first.items if i.error_class} == {
        "invalid_output"
    }
    # without --retry-failed a failed item is not asked again
    good = rig.reasoner()
    assert rig.runner(good).run(spec).n_called == 0 and good.call_count == 0
    again = rig.runner(good).run(spec, retry_failed=True)
    assert again.n_called == n and again.n_failed == 0
    rec = read_er_record(rig.lake, spec.episode_ids[0], pid)
    assert rec is not None and all(i.status == "ok" for i in rec.items)


def test_budget_probe_stops_the_run_before_the_next_request(rig: Rig, tmp_path: Path) -> None:
    reasoner = rig.reasoner()
    runner = rig.runner(reasoner, probe=lambda: reasoner.call_count * 0.5)
    run_dir = RunDir(tmp_path / "run")
    report = runner.run(
        full_spec(rig.sample, rig.cfg), run_dir=run_dir, pairs=rig.pairs, max_usd=2.0
    )
    assert report.stopped == "max_usd" and report.n_called == 4 and reasoner.call_count == 4
    assert report.n_cf_done == 0  # the counterfactual phase did not start
    assert run_dir.events()[-1]["stopped"] == "max_usd"


def test_unplannable_episodes_are_skipped_with_a_reason_and_the_run_goes_on(
    rig: Rig, tmp_path: Path
) -> None:
    gone = rig.world.ids[3]
    rig.source = LakeBenchSource(
        rig.lake,
        rig.cfg.keyframes,
        media=FakeMedia(rig.world, frozenset({gone})),
        gt_config=rig.world.gt,
    )
    spec = full_spec(rig.sample, rig.cfg)
    run_dir = RunDir(tmp_path / "run")
    report = rig.runner(rig.reasoner()).run(spec, run_dir=run_dir)
    assert report.skipped == {"RequestError:no_rendered_frames": 1}
    assert report.n_episodes_finished == 11
    assert [e["episode_id"] for e in run_dir.events() if e["event"] == "episode_skipped"] == [gone]
    assert (
        read_er_record(rig.lake, gone, rig.runner(rig.reasoner()).partition(spec).partition_id)
        is None
    )


def test_pairs_without_a_t0_frame_are_skipped_and_counted(rig: Rig) -> None:
    missing = frozenset({rig.pairs[1].a.episode_id})
    report = rig.runner(rig.reasoner(), t0=FakeT0(rig.world, missing)).run(
        full_spec(rig.sample, rig.cfg), pairs=rig.pairs
    )
    assert report.n_cf_done == len(rig.pairs) - 1 and report.n_cf_skipped == {"t0_not_rendered": 1}


def test_ablation_runs_write_their_own_partition_and_only_their_items(rig: Rig) -> None:
    high = ablation_spec("thinking_high", rig.sample, rig.cfg)
    r = rig.reasoner()
    runner = rig.runner(r)
    report = runner.run(high)
    ids = {
        e: sorted(i.item_id for i in rec.items)
        for e in high.episode_ids
        if (rec := read_er_record(rig.lake, e, runner.partition(high).partition_id)) is not None
    }
    assert report.n_episodes_finished == len(high.episode_ids)
    for eid, items in ids.items():
        assert items == sorted(
            [
                "erb-point-all-v1/K1",
                "erb-boxes-v1/K1",
                "erb-temporal-v1/all",
                "erb-count-v1/K0",
                "erb-progress-v1/c3",
            ]
        ), eid
    base = full_spec(rig.sample, rig.cfg)
    assert runner.partition(high).partition_id != runner.partition(base).partition_id
    assert runner.partition(high).options["thinking_level"] == "high"
    rep = ablation_spec("repeatability", rig.sample, rig.cfg)
    r2 = rig.reasoner()
    rig.runner(r2).run(rep)
    rec = read_er_record(rig.lake, rep.episode_ids[0], runner.partition(rep).partition_id)
    assert rec is not None
    assert sorted(i.item_id for i in rec.items) == [
        "erb-point-all-v1/K1#r2",
        "erb-point-all-v1/K1#r3",
        "erb-temporal-v1/all#r2",
        "erb-temporal-v1/all#r3",
    ]
    assert runner.partition(rep) == runner.partition(base)  # repeats share the base partition


def test_a_shared_run_directory_does_not_skip_another_spec_on_the_same_partition(
    rig: Rig, tmp_path: Path
) -> None:
    """P7-RV2f: ``episode_done`` is keyed by the spec's wanted items, so the repeatability ablation
    (same partition as the full run) asks its ``#r2/#r3`` items in a run directory the full run
    already finished."""
    full = full_spec(rig.sample, rig.cfg)
    rep = ablation_spec("repeatability", rig.sample, rig.cfg)
    run_dir = RunDir(tmp_path / "shared")
    runner = rig.runner(rig.reasoner())
    runner.run(full, run_dir=run_dir, pairs=rig.pairs)
    assert runner.partition(rep) == runner.partition(full)
    assert full.wanted_digest() != rep.wanted_digest()
    ablation = rig.reasoner()
    report = rig.runner(ablation).run(rep, run_dir=run_dir)
    assert report.n_called == ablation.call_count > 0
    assert report.n_episodes_done_before == 0
    rec = read_er_record(rig.lake, rep.episode_ids[0], runner.partition(rep).partition_id)
    assert rec is not None
    assert {"erb-point-all-v1/K1#r2", "erb-temporal-v1/all#r3"} <= {i.item_id for i in rec.items}
    # the same spec again in the same directory still repeats nothing
    again = rig.reasoner()
    report = rig.runner(again).run(rep, run_dir=run_dir)
    assert again.call_count == 0 and report.n_episodes_done_before == len(rep.episode_ids)


def test_an_unbucketed_distractor_count_is_an_error(cfg: BenchConfig) -> None:
    from robosearch.pipeline.er_bench import _bucket_label  # pyright: ignore[reportPrivateUsage]

    assert [_bucket_label(n, cfg.sample) for n in (0, 2, 3, 4, 5)] == [
        "0",
        "2-3",
        "2-3",
        "4-5",
        "4-5",
    ]
    for bad in (1, 6, 9):
        with pytest.raises(BenchError, match="no configured distractor bucket"):
            _bucket_label(bad, cfg.sample)


def test_the_run_directory_is_clean_and_deterministic(rig: Rig, tmp_path: Path) -> None:
    spec = full_spec(rig.sample, rig.cfg)
    d1 = RunDir(tmp_path / "a")
    rig.runner(rig.reasoner()).run(spec, run_dir=d1, sample=rig.sample, pairs=rig.pairs)
    names = sorted(p.name for p in d1.path.iterdir())
    assert names == ["cf_truth.json", "manifest.jsonl", "plan-full.json", "sample.json"]
    before = {n: (d1.path / n).read_text("utf-8") for n in names}
    for text in before.values():
        assert str(tmp_path) not in text and "/Users" not in text
        for key in ("time", "timestamp", "date", "key", "secret", "token"):
            assert f'"{key}"' not in text
    # a second invocation rewrites the same bytes (files are canonical) and only appends events
    rig.runner(rig.reasoner()).run(spec, run_dir=d1, sample=rig.sample, pairs=rig.pairs)
    for name in ("cf_truth.json", "plan-full.json", "sample.json"):
        assert (d1.path / name).read_text("utf-8") == before[name]
    assert (d1.path / "manifest.jsonl").read_text("utf-8").startswith(before["manifest.jsonl"])
    plan = json.loads(before["plan-full.json"])
    assert plan["partition_id"].startswith("mock__erb-v1__") and plan["tier"] == "mock"
    assert plan["sample_sha256"] == rig.sample.digest() and len(plan["bench_config_sha256"]) == 64
    assert [e["event"] for e in d1.events()].count("run_start") == 2
    with pytest.raises(ValueError, match="plain token"):
        run_dir_for(tmp_path, "../x")
    with pytest.raises(BenchError, match="cf_truth"):
        load_cf_truth(tmp_path / "empty")


def test_a_reasoner_of_another_task_is_refused(rig: Rig) -> None:
    with pytest.raises(ValueError, match="needs a reasoner of task"):
        rig.runner(rig.reasoner(task="er_judge"))
    rig.runner(rig.reasoner(task="er_baseline"))  # the local baseline row is allowed


def test_a_full_run_with_pairs_needs_a_t0_source(rig: Rig) -> None:
    runner = BenchRunner(
        rig.lake, rig.reasoner(), rig.source, rig.prompts, rig.cfg, gt_config=rig.world.gt
    )
    with pytest.raises(BenchError, match="t0_source"):
        runner.run(full_spec(rig.sample, rig.cfg), pairs=rig.pairs)


# ======================================================== other frame sizes, t = 0, the decoder
def test_frames_of_another_size_that_were_not_rendered_skip_the_episode_with_a_reason(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(uri: str) -> object:
        raise FileNotFoundError(uri)

    monkeypatch.setattr("robosearch.sim.er_keyframes.read_keyframes", missing)
    spec = ablation_spec("resolution_640", rig.sample, rig.cfg)
    report = rig.runner(rig.reasoner()).run(spec)
    assert report.skipped == {"FramesNotRendered": len(spec.episode_ids)} and report.n_called == 0
    summary = dry_run(
        spec, lake=rig.lake, reasoner_info=info(provider="mock", model="mock", tier=Tier.MOCK),
        source=rig.source, prompts=rig.prompts, config=rig.cfg, gt_config=rig.world.gt,
    )  # fmt: skip
    assert summary.skipped == {"FramesNotRendered": len(spec.episode_ids)}


def test_rendered_640_keyframes_are_read_by_stored_time_and_make_their_own_partition(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    stamps = rig.world.stamps()
    asked: list[str] = []

    def fake_read(uri: str) -> SimpleNamespace:
        asked.append(uri)
        ordinal = int(uri.split("/episodes/")[1].split("/")[0][-4:]) - 1

        def rgb(j: int) -> U8:
            out = np.zeros((480, 640, 3), dtype=np.uint8)
            out[0, 0, 0] = ordinal  # the oracle reads the episode from the pixels
            return out

        return SimpleNamespace(frame_timestamps_sec=stamps, rgb=rgb)

    monkeypatch.setattr("robosearch.sim.er_keyframes.read_keyframes", fake_read)
    spec = ablation_spec("resolution_640", rig.sample, rig.cfg)
    runner = rig.runner(rig.reasoner())
    report = runner.run(spec)
    assert report.n_called == 3 * len(spec.episode_ids) and not report.skipped
    assert all("third_person_cam_640x480" in uri for uri in asked)
    pid = runner.partition(spec).partition_id
    assert pid != runner.partition(full_spec(rig.sample, rig.cfg)).partition_id
    rec = read_er_record(rig.lake, spec.episode_ids[0], pid)
    assert rec is not None and rec.partition.options["resolution"] == [640, 480]
    assert sorted(i.item_id for i in rec.items) == [
        "erb-boxes-v1/K1",
        "erb-point-all-v1/K1",
        "erb-point-named-v1/K1",
    ]
    assert all(bool(np.isin(f.t_sec, stamps)) for i in rec.items for f in i.frames)

    # a keyframe set that lacks a requested stored time is "not rendered", never a nearest guess
    def gappy(uri: str) -> SimpleNamespace:
        del uri
        blank = np.zeros((480, 640, 3), dtype=np.uint8)

        def rgb(j: int) -> U8:
            del j
            return blank

        return SimpleNamespace(frame_timestamps_sec=stamps + 1e-3, rgb=rgb)

    monkeypatch.setattr("robosearch.sim.er_keyframes.read_keyframes", gappy)
    other = ablation_spec("resolution_640", rig.sample, rig.cfg, subset_ids=rig.sample.subset(2))
    skipped = rig.runner(rig.reasoner()).run(other).skipped
    assert skipped == {"FramesNotRendered": 2}


def test_t0_frames_come_from_the_stored_video_else_a_published_keyframe_set(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    ep = rig.world.ids[2]
    stored = LakeT0Frames(rig.lake, rig.cfg.keyframes, media=FakeMedia(rig.world))
    frame = stored.t0_frame(ep)
    assert frame.frame_index == 0 and frame.t_sec == float(rig.world.stamps()[0])
    assert frame.image.shape == (H, W, 3) and int(frame.image[0, 0, 0]) == rig.world.ordinal[ep]
    unrendered = LakeT0Frames(
        rig.lake, rig.cfg.keyframes, media=FakeMedia(rig.world, frozenset({ep}))
    )

    def missing(uri: str) -> object:
        raise FileNotFoundError(uri)

    monkeypatch.setattr("robosearch.sim.er_keyframes.read_keyframes", missing)
    with pytest.raises(T0Unavailable) as exc:
        unrendered.t0_frame(ep)
    assert exc.value.reason == "t0_not_rendered"
    nine = np.full((H, W, 3), 9, dtype=np.uint8)

    def rgb9(j: int) -> U8:
        del j
        return nine

    ks = SimpleNamespace(
        n_frames=2,
        step_index=np.array([0, 5]),
        frame_timestamps_sec=np.array([0.0, 0.01]),
        rgb=rgb9,
    )

    def read_ks(uri: str) -> SimpleNamespace:
        del uri
        return ks

    monkeypatch.setattr("robosearch.sim.er_keyframes.read_keyframes", read_ks)
    got = unrendered.t0_frame(ep)
    assert got.t_sec == 0.0 and int(got.image[0, 0, 0]) == 9
    late = SimpleNamespace(
        n_frames=1, step_index=np.array([7]), frame_timestamps_sec=np.array([0.5]), rgb=rgb9
    )

    def read_late(uri: str) -> SimpleNamespace:
        del uri
        return late

    monkeypatch.setattr("robosearch.sim.er_keyframes.read_keyframes", read_late)
    with pytest.raises(T0Unavailable) as exc2:
        unrendered.t0_frame(ep)
    assert exc2.value.reason == "t0_not_in_keyframe_set"


def test_decoder_info_records_the_ffmpeg_version_and_the_decode_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(cmd: list[str], **kw: object) -> subprocess.CompletedProcess[bytes]:
        del kw
        return subprocess.CompletedProcess(
            cmd, 0, b"ffmpeg version 7.1 Copyright\nbuilt with x\n", b""
        )

    monkeypatch.setattr("robosearch.pipeline.er_bench.find_ffmpeg", lambda: "/usr/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "run", fake_run)
    got = decoder_info()
    assert got["ffmpeg"] == "ffmpeg version 7.1 Copyright" and "rgb24" in got["decode_command"]
    assert "/usr" not in json.dumps(got)  # no absolute path in a manifest
    monkeypatch.setattr(
        "robosearch.pipeline.er_bench.find_ffmpeg", lambda: (_ for _ in ()).throw(OSError("x"))
    )
    assert decoder_info()["ffmpeg"] == "unavailable"


# ====================================================================================== dry run
QUOTE = PriceQuote(
    model=GPT,
    input_usd_per_mtok=2.0,
    output_usd_per_mtok=10.0,
    batch_factor=0.5,
    digest8="abcd1234",
)


def test_dry_run_counts_tokens_and_usd_and_calls_nothing(rig: Rig) -> None:
    spec = full_spec(rig.sample, rig.cfg)
    paid = info()
    summary = dry_run(
        spec,
        lake=rig.lake,
        reasoner_info=paid,
        source=rig.source,
        prompts=rig.prompts,
        config=rig.cfg,
        pairs=rig.pairs,
        t0_source=FakeT0(rig.world),
        price_lookup=lambda provider, model: (
            QUOTE if (provider, model) == ("gemini_api", GPT) else None
        ),
        gt_config=rig.world.gt,
    )
    n = rig.expected_calls(spec.episode_ids) + len(rig.pairs)
    assert (summary.n_requests, summary.n_to_call, summary.n_recorded) == (n, n, 0)
    assert summary.n_cf_pairs == 5 and summary.n_cf_t0_unavailable == 0
    assert sum(summary.by_prompt.values()) == n and summary.by_prompt["erb-mp4-v1"] == 12
    assert summary.by_prompt["erb-temporal-v1"] == 12 and summary.by_prompt["erb-progress-v1"] == 36
    # tokens: the measured 1075 per 320 x 240 image, safety factor 1.10, plus text and video
    runner = rig.runner(rig.reasoner())
    planned = list(runner.pending_requests(spec, pairs=rig.pairs))
    n_images = sum(len(br.request.frames) for br in planned)
    assert len(planned) == n and n_images > 12 * 13
    assert summary.input_tokens >= int(1.10 * 1075 * n_images)
    assert summary.output_tokens_expected == n * 300  # every cap is above the expected 300
    caps = rig.prompts.caps("low")
    assert summary.output_tokens_ceiling == sum(caps[k] * v for k, v in summary.by_prompt.items())
    expected_usd = summary.input_tokens * 2.0 / 1e6 + summary.output_tokens_expected * 10.0 / 1e6
    assert summary.cost_expected_usd == pytest.approx(expected_usd)
    assert summary.cost_expected_batch_usd == pytest.approx(expected_usd * 0.5)
    assert summary.cost_ceiling_usd is not None and summary.cost_ceiling_usd > expected_usd
    assert summary.exit_code == EXIT_OK
    assert summary.requires_user_confirmation == (
        summary.cost_ceiling_usd > 1.0
    )  # the ceiling rules
    text = summary.render()
    assert "abcd1234" in text and "estimated cost" in text and "NO PRICE" not in text
    # nothing was written: the dry run is read-only
    assert (
        not any((rig.root / "episodes").rglob("er"))
        and list(iter_er_records(rig.lake, summary.partition_id)) == []
    )


def test_dry_run_without_a_price_says_so_and_exits_non_zero(rig: Rig) -> None:
    spec = pilot_spec(rig.sample, rig.cfg)
    summary = dry_run(
        spec, lake=rig.lake, reasoner_info=info(), source=rig.source, prompts=rig.prompts,
        config=rig.cfg, price_lookup=lambda provider, model: None, gt_config=rig.world.gt,
    )  # fmt: skip
    assert summary.price is None and summary.price_needed
    assert summary.exit_code == EXIT_NO_PRICE != EXIT_OK
    assert summary.cost_expected_usd is None and summary.cost_ceiling_usd is None
    assert summary.requires_user_confirmation  # an unknown cost is never "below $1"
    text = summary.render()
    assert (
        "NO PRICE ENTRY" in text and "configs/api_prices.yaml" in text and "no call is made" in text
    )
    # without any lookup (no pricing wired) the answer is the same
    no_lookup = dry_run(
        spec, lake=rig.lake, reasoner_info=info(), source=rig.source, prompts=rig.prompts,
        config=rig.cfg, gt_config=rig.world.gt,
    )  # fmt: skip
    assert no_lookup.exit_code == EXIT_NO_PRICE and no_lookup.n_to_call == summary.n_to_call


def test_dry_run_of_a_mock_or_local_tier_needs_no_price(rig: Rig) -> None:
    for ident in (
        info(provider="mock", model="mock", tier=Tier.MOCK),
        info(provider="mlx_local", model="qwen", tier=Tier.LOCAL, task="er_baseline"),
    ):
        summary = dry_run(
            pilot_spec(rig.sample, rig.cfg), lake=rig.lake, reasoner_info=ident,
            source=rig.source, prompts=rig.prompts, config=rig.cfg, gt_config=rig.world.gt,
        )  # fmt: skip
        assert summary.exit_code == EXIT_OK and not summary.price_needed
        assert not summary.requires_user_confirmation and "no price needed" in summary.render()


def test_dry_run_is_resume_aware_and_flags_the_user_confirmation(rig: Rig) -> None:
    pilot, full = pilot_spec(rig.sample, rig.cfg), full_spec(rig.sample, rig.cfg)
    rig.runner(rig.reasoner()).run(pilot)
    summary = dry_run(
        full, lake=rig.lake, reasoner_info=info(provider="mock", model="mock", tier=Tier.MOCK),
        source=rig.source, prompts=rig.prompts, config=rig.cfg, gt_config=rig.world.gt,
    )  # fmt: skip
    assert summary.n_recorded == rig.expected_calls(pilot.episode_ids)
    assert summary.n_to_call == rig.expected_calls(full.episode_ids) - summary.n_recorded
    expensive = PriceQuote(GPT, 1e6, 1e6)  # absurd prices: above $1
    paid = dry_run(
        pilot, lake=rig.lake, reasoner_info=info(), source=rig.source, prompts=rig.prompts,
        config=rig.cfg, gt_config=rig.world.gt, price_lookup=lambda p, m: expensive,
    )  # fmt: skip
    assert paid.requires_user_confirmation and paid.exit_code == EXIT_OK
    assert "must approve" in paid.render()


def test_dry_run_flags_pairs_without_t0_frames(rig: Rig) -> None:
    summary = dry_run(
        full_spec(rig.sample, rig.cfg), lake=rig.lake,
        reasoner_info=info(provider="mock", model="mock", tier=Tier.MOCK), source=rig.source,
        prompts=rig.prompts, config=rig.cfg, pairs=rig.pairs, gt_config=rig.world.gt,
        t0_source=FakeT0(rig.world, frozenset({rig.pairs[0].b.episode_id})),
    )  # fmt: skip
    assert summary.n_cf_pairs == 5 and summary.n_cf_t0_unavailable == 1
    assert "no t=0 frame yet" in summary.render()


# ======================================================================================= batch
class BatchReasoner(MockEmbodiedReasoner):
    """A mock with the ``build_request`` of the real provider (what the batch path needs)."""

    def build_request(self, request: ERRequest, schema: type[BaseModel]) -> Any:
        return build_request(request, schema, model=GPT)


class FakeBatch:
    def __init__(self) -> None:
        self.estimated: list[int] = []
        self.ran: list[int] = []

    def estimate(self, items: Sequence[Any]) -> Any:
        from robosearch.providers.gemini_batch import BatchDryRun

        self.estimated.append(len(items))
        return BatchDryRun("er_bench", GPT, len(items), 0, 1, 1, 1, 0.0, 0.5, 2.0, 10.0, "abcd1234")

    def run(self, items: Sequence[Any], *, max_polls: int | None = None) -> Any:
        from robosearch.providers.gemini_batch import BatchRunReport

        del max_polls
        self.ran.append(len(items))
        return BatchRunReport()


def test_batch_collects_the_pending_items_and_hands_them_to_the_batch_runner(rig: Rig) -> None:
    oracle = make_oracle(rig.world, rig.prompts, rig.oracle_map())
    runner = rig.runner(BatchReasoner(oracle))
    spec = full_spec(rig.sample, rig.cfg)
    total = rig.expected_calls(spec.episode_ids) + len(rig.pairs)
    items = collect_batch_items(runner, spec, pairs=rig.pairs)
    assert len(items) == total
    assert {type(i.request).__name__ for i in items} == {"GeminiRequest"}
    assert all(i.schema is not None for i in items)
    batch = FakeBatch()
    out = submit_batch(runner, spec, batch, pairs=rig.pairs)  # estimate only, by default
    assert out.n_items == total and out.dry_run is not None and out.report is None
    assert batch.estimated == [total] and batch.ran == []
    out = submit_batch(runner, spec, batch, pairs=rig.pairs, dry_run_only=False)
    assert out.report is not None and batch.ran == [total]
    # after an interactive pass over the pilot the batch holds only what is still missing
    runner.run(pilot_spec(rig.sample, rig.cfg))
    rest = collect_batch_items(runner, spec, pairs=rig.pairs)
    assert len(rest) == total - rig.expected_calls(rig.sample.pilot_ids)
    # the cache keys of the batch items are the keys of the interactive requests
    from robosearch.providers.gemini_robotics import request_cache_key

    keys = {request_cache_key(i.request) for i in items}
    assert len(keys) == total  # every logical request has its own key


def test_batch_needs_a_provider_with_build_request_and_the_config_switch(rig: Rig) -> None:
    runner = rig.runner(rig.reasoner())
    with pytest.raises(BenchError, match="no build_request"):
        collect_batch_items(runner, full_spec(rig.sample, rig.cfg))
    off = rig.cfg.model_copy(update={"batch": rig.cfg.batch.model_copy(update={"enabled": False})})
    runner_off = BenchRunner(
        rig.lake, BatchReasoner(), rig.source, rig.prompts, off, gt_config=rig.world.gt
    )
    with pytest.raises(BenchError, match="disabled"):
        submit_batch(runner_off, full_spec(rig.sample, rig.cfg), FakeBatch())


# ===================================================================================== layering
def test_bench_module_has_no_forbidden_imports() -> None:
    path = REPO / "src/robosearch/pipeline/er_bench.py"
    tree = ast.parse(path.read_text("utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    forbidden = ("robosearch.search", "robosearch.api", "robosearch.ltr", "mujoco", "google")
    assert not [m for m in imported if m.startswith(forbidden)]
    assert not [m for m in imported if "api_guard" in m]
    # the batch module (which imports the guard) is imported lazily, inside a function only
    top_level = [
        n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module is not None
    ]
    assert "robosearch.providers.gemini_batch" not in top_level
    assert not [m for m in top_level if m.startswith("robosearch.sim")]


def test_er_frame_is_the_unit_of_a_request(rig: Rig) -> None:
    """A spot check that what the runner sends is what the record keeps (labels and times)."""
    spec = pilot_spec(rig.sample, rig.cfg)
    rig.runner(rig.reasoner()).run(spec)
    pid = rig.runner(rig.reasoner()).partition(spec).partition_id
    rec = read_er_record(rig.lake, spec.episode_ids[0], pid)
    assert rec is not None
    stamps = rig.world.stamps()
    temporal = next(i for i in rec.items if i.item_id == "erb-temporal-v1/all")
    assert bool(np.isin([f.t_sec for f in temporal.frames], stamps).all())
    k1 = next(i for i in rec.items if i.item_id == "erb-boxes-v1/K1")
    assert [f.label for f in k1.frames] == ["K1"] and k1.frames[0].t_sec == float(
        rig.world.trace.time_sec[900]
    )
