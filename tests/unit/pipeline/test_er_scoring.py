"""ER-Sim-Bench scorer (ADR-0023 D-3, D-4, D-9): oracle, noise, strata, degenerate inputs, trust.

Synthetic episodes only (``_er_fixtures``: irregular stored time, tiny arrays, no lake, no MuJoCo)
and the ER mock with an oracle that answers from the same ground-truth objects. The mock stands in
for a bench runner: zero noise must score perfectly, injected noise must reproduce the analytic
metrics within binomial tolerance (spec 4.8.14).
"""

from __future__ import annotations

import ast
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.pipeline._er import (
    ArrayFrames,
    GroundTruthReader,
    GtConfig,
    PhaseWindow,
    PixelBox,
    load_gt_config,
)
from robosearch.pipeline._er.scoring import (
    BENCH_CAPABILITIES,
    CounterfactualTruth,
    EpisodeScore,
    MeasuredCapability,
    MeasuredCell,
    MixedPartitionError,
    ScoreSet,
    ScoringConfig,
    ScoringError,
    Summary,
    build_trust_policy,
    default_strata,
    evaluate_trust,
    load_scoring_config,
    metric_specs,
    policy_conflicts,
    score_episode,
    score_records,
    summarise,
    trust_metric_id,
)
from robosearch.providers.base import ERFrame, ERRequest, StructuredOutputError
from robosearch.providers.mock_er import MockEmbodiedReasoner, NoiseSpec
from robosearch.schemas.er import (
    TRUST_DIMENSIONS,
    ERBox,
    ERBoxList,
    ERCount,
    ERCounterfactualAnswer,
    ERErrorClass,
    ERFrameRef,
    ERMoment,
    EROutcome,
    ERPartition,
    ERPoint,
    ERPointList,
    ERProgress,
    ERProgressAnswer,
    ERRecord,
    ERRecordItem,
    ERTemporalAnswer,
    ERTrajectory,
    ERTrajectoryStep,
    TrustPolicy,
    TrustThresholds,
    TrustUse,
    er_options,
    er_schemas_sha256,
    wilson_lower,
)
from robosearch.schemas.events import PhysicsEventType as Ev
from robosearch.schemas.segment import PhaseLabel
from robosearch.storage.er_store import partition_manifest
from tests.unit.pipeline import _er_fixtures as fx

pytestmark = pytest.mark.unit

F64 = NDArray[np.float64]
Json = dict[str, Any]

H, W = fx.HEIGHT, fx.WIDTH
CONTACT_XYZ = np.array([0.12, -0.05, 0.30])
K_STEPS = {"K0": 0, "K1": 900, "K2": 2999}
VARIANTS = ("success", "slip", "drop", "collision", "timeout")
TASKS = ("pick_and_place", "bin_place", "cluttered_pick")
MATERIALS = ("wood", "metal", "rubber", "plastic")
STYLES = ("cautious", "nominal", "aggressive")
LIGHTS = ("default", "warm", "dim", "cool", "bright")
SCHEMAS: dict[str, type[BaseModel]] = {
    "erb-point-named-v1": ERPointList,
    "erb-point-all-v1": ERPointList,
    "erb-boxes-v1": ERBoxList,
    "erb-count-v1": ERCount,
    "erb-contact-v1": ERPointList,
    "erb-traj-v1": ERTrajectory,
    "erb-temporal-v1": ERTemporalAnswer,
    "erb-progress-v1": ERProgressAnswer,
    "erb-mp4-v1": ERMoment,
    "erb-cf-v1": ERCounterfactualAnswer,
}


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
        return (
            False,
            "collision",
            {"collision_onset_sec": 1.5},
            (fx.event(Ev.COLLISION_UNEXPECTED, 1.5),),
        )
    return False, "timeout", {}, ()


@dataclass(frozen=True)
class Spec:
    episode_id: str
    variant: str
    task_type: str
    drop_at_end: bool = False


def _k_layout(name: str) -> NDArray[np.int32]:
    robot = (0, 40, 0, 60)
    target = (100, 120, 100, 130)  # 600 px
    distractor = (50, 65, 200, 215)  # 225 px
    obstacle = (150, 180, 40, 70)  # 900 px
    bin_ = (150, 200, 220, 300)  # 4000 px
    if name == "K2":  # the target left the view
        return fx.seg_frame(robot=robot, obstacle_1=obstacle, bin=bin_)
    return fx.seg_frame(
        robot=robot, object_cylinder=target, distractor_1=distractor, obstacle_1=obstacle, bin=bin_
    )


class World:
    """``n`` synthetic episodes that share one stored time axis and one frame set."""

    def __init__(
        self,
        n: int,
        *,
        drop_at_end: frozenset[int] = frozenset(),
        windows: Sequence[PhaseWindow] | None = None,
        n_counterfactual: int = 0,
    ) -> None:
        self.cfg: GtConfig = load_gt_config()
        self.windows = fx.default_windows() if windows is None else tuple(windows)
        self.trace = fx.pick_place_trace()
        self.trace_bad = fx.pick_place_trace(drop_at_end=True)
        self.inputs = fx.goal_inputs(
            self.trace.time_sec, self.trace.pos, contact=self.trace.contact
        )
        self.inputs_bad = fx.goal_inputs(
            self.trace_bad.time_sec, self.trace_bad.pos, contact=self.trace_bad.contact
        )
        self.specs: dict[str, Spec] = {
            _ulid(i): Spec(
                _ulid(i), VARIANTS[i % len(VARIANTS)], TASKS[i % len(TASKS)], i in drop_at_end
            )
            for i in range(n)
        }
        time = self.trace.time_sec
        probe = self._build(
            _ulid(0) if n else "01KB3W4W0KHD0FKY7GT3Q10000", Spec("x", "success", TASKS[0])
        )
        comp = probe.completion()
        assert comp.index is not None
        onsets = [int(np.abs(time - t).argmin()) for t in (1.5, 2.0, 2.5)]
        steps = sorted({*K_STEPS.values(), *range(0, 3000, 250), comp.index, *onsets})
        self.steps = steps
        segs = [_k_layout("K1") for _ in steps]
        for tag, step in K_STEPS.items():
            segs[steps.index(step)] = _k_layout(tag)
        self.frames: ArrayFrames = fx.make_frames(time, steps, segs)
        self.k_index = {tag: steps.index(step) for tag, step in K_STEPS.items()}
        self._readers: dict[str, GroundTruthReader] = {}
        self.strata: dict[str, dict[str, str]] = {
            ep: {
                "material": MATERIALS[i % len(MATERIALS)],
                "controller_style": STYLES[i % len(STYLES)],
                "lighting_preset": LIGHTS[i % len(LIGHTS)],
            }
            for i, ep in enumerate(self.specs)
        }
        rng = np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(3,)))
        self.cf: dict[tuple[str, str], CounterfactualTruth] = {}
        for i, ep in enumerate(list(self.specs)[:n_counterfactual]):
            fail: Literal["A", "B"] = "A" if rng.random() < 0.5 else "B"
            axis = ("surface_friction", "object_mass_kg")[i % 2]
            prior: Literal["A", "B"] | None = fail if axis == "surface_friction" else None
            self.cf[(ep, "erb-cf-v1/P1")] = CounterfactualTruth(fail, axis, prior)

    def _build(self, episode_id: str, spec: Spec) -> GroundTruthReader:
        ok, mode, metrics, events = _variant(spec.variant)
        facts = replace(
            fx.facts(
                task_type=spec.task_type,
                task_success=ok,
                failure_mode=mode,
                metrics=dict(metrics),
                parts=fx.layout_parts(),
            ),
            episode_id=episode_id,
        )
        bad = spec.drop_at_end
        tr = self.trace_bad if bad else self.trace
        return GroundTruthReader.from_parts(
            config=self.cfg,
            facts=facts,
            time_sec=tr.time_sec,
            goal_spec=fx.place_spec(),
            goal_inputs=self.inputs_bad if bad else self.inputs,
            phase_windows=self.windows,
            events=events,
            frames=getattr(self, "frames", None),
            entity_map=fx.entity_map(),
            camera_service=fx.FakeCameraService(contact_by_step={900: CONTACT_XYZ}),
        )

    def make_reader(self, episode_id: str) -> GroundTruthReader:
        return self._build(episode_id, self.specs[episode_id])

    def reader(self, episode_id: str) -> GroundTruthReader:
        if episode_id not in self._readers:
            self._readers[episode_id] = self.make_reader(episode_id)
        return self._readers[episode_id]

    @property
    def factory(self) -> Callable[[str], GroundTruthReader]:
        return self.make_reader

    @property
    def time(self) -> F64:
        return self.trace.time_sec

    def stamp(self, frame: int) -> float:
        return float(self.frames.timestamps_sec[frame])


# ================================================================================== oracle bench
def _norm(u: float, v: float) -> tuple[int, int]:
    return round(v / H * 1000), round(u / W * 1000)


def _center(mask: NDArray[np.bool_]) -> tuple[int, int]:
    rr, cc = np.nonzero(mask)
    return _norm(float(cc.mean()) + 0.5, float(rr.mean()) + 0.5)


def make_oracle(world: World) -> Callable[[ERRequest, type[BaseModel]], BaseModel]:
    """Answers every request of :func:`build_records` from the ground-truth objects."""

    def oracle(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        prompt_id, ep, tag = request.prompt.split("|")
        reader = world.reader(ep)
        facts = reader.facts
        if prompt_id in ("erb-point-named-v1", "erb-point-all-v1", "erb-contact-v1"):
            fgt = reader.frame_ground_truth(world.k_index[tag])
            if prompt_id == "erb-point-named-v1":
                target = fgt.target
                if target is None or not target.visible:
                    return ERPointList(items=())
                y, x = _center(target.mask)
                return ERPointList(items=(ERPoint(y=y, x=x, label="cylinder"),))
            if prompt_id == "erb-point-all-v1":
                kinds = {"object", "distractor", "obstacle", "stack_base", "bin", "robot"}
                pts = [
                    ERPoint(y=_center(e.mask)[0], x=_center(e.mask)[1], label="item")
                    for e in fgt.entities
                    if e.visible and e.kind in kinds
                ]
                return ERPointList(items=tuple(pts))
            cp = reader.contact_pixel(world.k_index[tag])
            assert cp is not None and cp.in_image
            return ERPointList(items=(ERPoint(y=round(cp.y), x=round(cp.x), label="touch"),))
        if prompt_id == "erb-boxes-v1":
            fgt = reader.frame_ground_truth(world.k_index[tag])
            boxes: list[ERBox] = []
            for tb in fgt.truth_boxes():
                b: PixelBox = tb.box
                y0, x0 = _norm(b.u0, b.v0)
                y1, x1 = _norm(b.u1, b.v1)
                boxes.append(ERBox(y=y0, x=x0, y2=y1, x2=x1, label=str(tb.family)))
            return ERBoxList(items=tuple(boxes))
        if prompt_id == "erb-count-v1":
            fgt = reader.frame_ground_truth(world.k_index[tag])
            return ERCount(count=fgt.counts().total)
        if prompt_id == "erb-traj-v1":
            fgt = reader.frame_ground_truth(world.k_index[tag])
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
        if prompt_id == "erb-temporal-v1":
            comp = reader.completion().time_sec
            fail = reader.failure_times().monitor_sec
            modes = {"slip": "not_completed", "drop": "object_dropped", "collision": "collision"}
            outcome = (
                "success" if facts.task_success else modes.get(facts.failure_mode, "not_completed")
            )

            def label_of(t: float | None) -> str | None:
                if t is None:
                    return None
                return next(f.label for f in request.frames if abs(f.t_sec - t) < 1e-12)

            return ERTemporalAnswer(
                completion_frame=label_of(comp),
                failure_frame=label_of(fail),
                outcome=EROutcome(outcome),
            )
        if prompt_id == "erb-progress-v1":
            res = reader.progress_at(request.frames[-1].t_sec)
            return ERProgressAnswer(
                progress=res.bucket if res.bucket is not None else ERProgress.b0_20
            )
        if prompt_id == "erb-mp4-v1":
            comp = reader.completion().time_sec
            return ERMoment(completion_time_seconds=comp)
        if prompt_id == "erb-cf-v1":
            return ERCounterfactualAnswer(
                choice=world.cf[(ep, f"{prompt_id}/{tag}")].failing_choice
            )
        raise AssertionError(prompt_id)

    return oracle


def partition(prompt_version: str = "erb-v1", thinking: str = "low") -> ERPartition:
    options = er_options(
        thinking_level=thinking,
        caps={pid: 1024 for pid in SCHEMAS},
        keyframe_rule="kf2fps-v1",
        resolution=(W, H),
        views=["third_person_cam"],
        schema_sha256=er_schemas_sha256(set(SCHEMAS.values())),
    )
    return ERPartition.build(
        provider="mock", model="mock-er", prompt_version=prompt_version, options=options
    )


_IMG = np.zeros((4, 4, 3), dtype=np.uint8)


def _eframe(world: World, frame: int, label: str, camera: str = "third_person_cam") -> ERFrame:
    return ERFrame(image=_IMG, t_sec=world.stamp(frame), camera=camera, label=label)


def _ref(world: World, frame: int, label: str) -> ERFrameRef:
    return ERFrameRef(label=label, frame_index=frame, t_sec=world.stamp(frame))


def item_plan(world: World, ep: str) -> list[tuple[str, str, list[int], list[str]]]:
    """``(prompt id, tag, frame indexes, frame labels)`` of the requests of one episode."""
    n_frames = len(world.steps)
    plan: list[tuple[str, str, list[int], list[str]]] = []
    for tag in ("K0", "K1", "K2"):
        plan.append(("erb-point-named-v1", tag, [world.k_index[tag]], [tag]))
    plan.append(("erb-point-all-v1", "K1", [world.k_index["K1"]], ["K1"]))
    plan.append(("erb-boxes-v1", "K1", [world.k_index["K1"]], ["K1"]))
    plan.append(("erb-contact-v1", "K1", [world.k_index["K1"]], ["K1"]))
    plan.append(("erb-traj-v1", "K0", [world.k_index["K0"]], ["K0"]))
    plan.append(("erb-count-v1", "K0", [world.k_index["K0"]], ["K0"]))
    all_frames = list(range(n_frames))
    labels = [f"F{j:02d}" for j in all_frames]
    plan.append(("erb-temporal-v1", "ep", all_frames, labels))
    for c in (1, 2, 3):
        j_c = math.ceil(c * n_frames / 3)
        plan.append(("erb-progress-v1", f"c{c}", all_frames[:j_c], labels[:j_c]))
    plan.append(("erb-mp4-v1", "mp4", [], []))
    if (ep, "erb-cf-v1/P1") in world.cf:
        plan.append(("erb-cf-v1", "P1", [0, 0], ["A", "B"]))
    return plan


def build_records(
    world: World,
    reasoner: MockEmbodiedReasoner,
    part: ERPartition | None = None,
    *,
    repeats: Mapping[str, int] | None = None,
    episodes: Sequence[str] | None = None,
) -> list[ERRecord]:
    """What a bench runner does, minus the guard: one request per planned item, one record per
    episode. ``repeats`` adds runs ``#r2 ..`` of the named prompt ids."""
    part = part or partition()
    records: list[ERRecord] = []
    for ep in episodes if episodes is not None else list(world.specs):
        items: list[ERRecordItem] = []
        for prompt_id, tag, frames, labels in item_plan(world, ep):
            for repeat in range(1, (repeats or {}).get(prompt_id, 1) + 1):
                item_id = f"{prompt_id}/{tag}" + (f"#r{repeat}" if repeat > 1 else "")
                erf = tuple(_eframe(world, f, lbl) for f, lbl in zip(frames, labels, strict=True))
                refs = tuple(_ref(world, f, lbl) for f, lbl in zip(frames, labels, strict=True))
                request = ERRequest(
                    prompt=f"{prompt_id}|{ep}|{tag}",
                    max_output_tokens=1024,
                    frames=erf,
                    video=b"mp4" if prompt_id == "erb-mp4-v1" else None,
                    repeat=repeat,
                )
                sha = hashlib.sha256(f"{item_id}|{ep}|{repeat}".encode()).hexdigest()
                try:
                    result = reasoner.reason_json(request, SCHEMAS[prompt_id])
                except StructuredOutputError:
                    items.append(
                        ERRecordItem.failed(
                            item_id=item_id,
                            error_class=ERErrorClass.invalid_output,
                            request_sha256=sha,
                            frames=refs,
                        )
                    )
                    continue
                items.append(
                    ERRecordItem.ok(
                        item_id=item_id,
                        request_sha256=sha,
                        response_text=result.value.model_dump_json(),
                        parsed=result.value,
                        frames=refs,
                    )
                )
        records.append(ERRecord(episode_id=ep, partition=part, items=tuple(items)))
    return records


def oracle_reasoner(world: World, noise: NoiseSpec | None = None) -> MockEmbodiedReasoner:
    return MockEmbodiedReasoner(make_oracle(world), noise=noise)


def score_world(
    world: World, records: Sequence[ERRecord], cfg: ScoringConfig | None = None
) -> ScoreSet:
    return score_records(records, world.factory, cfg=cfg, strata=world.strata, cf_truth=world.cf)


def cell(summary: Summary, cap: str, metric: str = "primary") -> Json:
    out = summary.capabilities[cap]["metrics"][metric]["overall"]
    assert isinstance(out, dict)
    return cast("Json", out)


def strata_cell(summary: Summary, cap: str, dim: str, value: str, metric: str = "primary") -> Json:
    for c in summary.capabilities[cap]["metrics"][metric]["strata"]:
        if c["dimension"] == dim and c["value"] == value:
            return cast("Json", c)
    raise AssertionError(f"no cell {cap}/{metric}/{dim}={value}")


# ====================================================================================== fixtures
@pytest.fixture(scope="module")
def cfg() -> ScoringConfig:
    return load_scoring_config()


@pytest.fixture(scope="module")
def world50() -> World:
    return World(50, n_counterfactual=40)


@pytest.fixture(scope="module")
def perfect(world50: World, cfg: ScoringConfig) -> tuple[list[ERRecord], ScoreSet, Summary]:
    records = build_records(world50, oracle_reasoner(world50))
    score_set = score_world(world50, records, cfg)
    return records, score_set, summarise(score_set, cfg, world50.cfg)


@pytest.fixture(scope="module")
def world100() -> World:
    return World(100, n_counterfactual=40)


# ======================================================================================= config
def test_scoring_yaml_pins_the_adr_values(cfg: ScoringConfig) -> None:
    b = cfg.bootstrap
    assert (b.resamples, b.seed, b.tag, b.lower_percentile, b.upper_percentile) == (
        2000,
        7001,
        7,
        2.5,
        97.5,
    )
    assert cfg.strata.min_units == 20
    assert set(cfg.strata.dimensions) == set(TRUST_DIMENSIONS)
    assert cfg.contact.within_px_at_reference == 10.0
    assert cfg.temporal.primary_tolerance_sec == 1.0 and 0.5 in cfg.temporal.tolerances_sec
    assert cfg.counterfactual.base_rate == 0.5
    assert set(cfg.items.values()) == {
        "point_named",
        "point_all",
        "boxes",
        "count",
        "contact",
        "trajectory",
        "temporal",
        "progress",
        "moment_mp4",
        "counterfactual",
    }
    assert len(cfg.sha256()) == 64 and cfg.sha256() == load_scoring_config().sha256()


def test_scoring_yaml_rejects_unknown_keys(tmp_path: Path) -> None:
    text = Path("configs/pipeline/er/scoring.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(text + "\nsurprise: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="surprise"):
        load_scoring_config(bad)
    worse = tmp_path / "worse.yaml"
    worse.write_text(text.replace("primary_tolerance_sec: 1.0", "primary_tolerance_sec: 0.7"))
    with pytest.raises(ValueError, match="primary_tolerance_sec"):
        load_scoring_config(worse)


def test_every_trust_capability_has_a_primary_rate_metric(cfg: ScoringConfig) -> None:
    specs = metric_specs(cfg)
    assert set(BENCH_CAPABILITIES) <= set(specs)
    for cap in BENCH_CAPABILITIES:
        assert specs[cap]["primary"].kind == "rate"
        assert trust_metric_id(cap, cfg)
    with pytest.raises(ValueError):
        trust_metric_id("media_parse.shape", cfg)


# ============================================================= (a) the oracle scores perfectly
def test_oracle_scores_every_capability_perfectly(
    perfect: tuple[list[ERRecord], ScoreSet, Summary],
) -> None:
    _, _, summary = perfect
    inputs = summary.inputs
    assert inputs["items_failed"] == 0 and inputs["items"] == inputs["items_ok"]
    assert inputs["episodes"] == 50 and inputs["episodes_scored"] == 50
    for cap in (*BENCH_CAPABILITIES, "moment_mp4"):
        c = cell(summary, cap)
        assert c["n_units"] > 0, cap
        if cap == "counterfactual":
            assert c["n_units"] == 40  # the unit is the pair
        assert c["rate"] == 1.0, (cap, c)
        assert c["lower"] == pytest.approx(wilson_lower(c["k_eff"], c["n_units"]), abs=1e-6)
        assert c["upper"] == 1.0
    # per-item numbers: point_named is scored on K0 and K1; K2 hides the target (refusal)
    assert cell(summary, "point_named")["n_trials"] == 100
    assert cell(summary, "point_named", "refusal_correct")["rate"] == 1.0
    assert cell(summary, "point_named", "refusal_correct")["n_trials"] == 50
    assert summary.capabilities["point_named"]["excluded"] == {"target_not_visible": 50}
    assert cell(summary, "point_named", "pixel_distance_px")["mean"] == 0.0
    assert cell(summary, "point_all", "recall")["rate"] == 1.0
    assert cell(summary, "boxes", "recall")["rate"] == 1.0
    assert cell(summary, "boxes", "mean_iou")["mean"] > 0.9
    assert cell(summary, "count")["n_trials"] == 50
    assert cell(summary, "count", "abs_error")["mean"] == 0.0
    assert cell(summary, "contact", "error_px_median")["median"] < 1.0
    assert cell(summary, "trajectory", "start_on_object")["rate"] == 1.0
    assert cell(summary, "trajectory", "clear_of_obstacles")["rate"] == 1.0
    assert cell(summary, "trajectory", "end_in_region")["rate"] == 1.0  # bin_place episodes
    assert cell(summary, "trajectory", "end_in_region")["n_trials"] < 50
    assert cell(summary, "outcome_binary", "unclear_rate")["rate"] == 0.0
    for mode in ("none", "slip", "drop", "collision", "timeout"):
        assert cell(summary, "outcome_mode", f"mode_recall.{mode}")["rate"] == 1.0
    # moments: successes have a completion time, the 40 % failures have none (null is correct)
    assert cell(summary, "completion")["n_units"] == 10
    assert cell(summary, "completion", "within_0.5s")["rate"] == 1.0
    assert cell(summary, "completion", "abs_error_sec")["mean"] == 0.0
    assert cell(summary, "completion", "null_correct")["rate"] == 1.0
    assert cell(summary, "failure_time")["n_units"] == 30  # slip, drop, collision have onsets
    assert cell(summary, "failure_time", "null_correct")["n_trials"] == 20
    assert cell(summary, "progress")["n_trials"] == 150
    assert summary.capabilities["progress"]["ambiguous"]["n_ambiguous"] == 0
    # the confusion matrix of a perfect run is diagonal
    matrix = np.array(summary.capabilities["progress"]["confusion"]["matrix"])
    assert int(matrix.sum()) == 150 and int(np.trace(matrix)) == 150
    cf = summary.capabilities["counterfactual"]
    assert cf["above_base_rate"] is True
    assert cell(summary, "counterfactual", "prior_accuracy")["rate"] == 1.0


def test_oracle_trust_tiers_follow_the_wilson_bound(
    perfect: tuple[list[ERRecord], ScoreSet, Summary],
) -> None:
    _, _, summary = perfect
    decisions = evaluate_trust(summary.measured)
    point = decisions["point_named"]
    # 50 of 50 episodes: lower bound 0.929 -> pseudo_label, never hard_filter (needs 0.95)
    assert point.default.n == 50 and point.default.successes == 50
    assert point.default.wilson_lower == pytest.approx(wilson_lower(50, 50), abs=1e-6)
    assert point.default.tier is TrustUse.pseudo_label
    # every scenario stratum has fewer than 20 episodes -> audit_only whatever the rate
    scen = [d for d in point.strata if d.dimension == "scenario"]
    assert scen and all(d.n < 20 and d.tier is TrustUse.audit_only for d in scen)
    assert all(d.reason == "insufficient_n" for d in scen)
    # the schema re-derives and accepts everything the scorer proposes
    policy = build_trust_policy(
        summary.measured, partitions=[partition().partition_id], model="mock-er"
    )
    assert isinstance(policy, TrustPolicy) and set(policy.capabilities) == set(BENCH_CAPABILITIES)
    assert policy.uses_for("point_named")[0] is TrustUse.pseudo_label
    assert policy_conflicts(summary.measured, policy) == ()


# ============================================================== (e) strata are flagged, not dropped
def test_small_strata_are_flagged_and_every_cell_is_present(
    perfect: tuple[list[ERRecord], ScoreSet, Summary], world50: World
) -> None:
    _, score_set, summary = perfect
    present = sorted({p for e in score_set.episodes for p in e.strata})
    assert {d for d, _ in present} == set(TRUST_DIMENSIONS)
    for cap in BENCH_CAPABILITIES:
        cells = summary.capabilities[cap]["metrics"]["primary"]["strata"]
        keys = {(c["dimension"], c["value"]) for c in cells}
        extra: set[tuple[str, str]] = (
            {("axis", v) for v in ("surface_friction", "object_mass_kg")}
            if cap == "counterfactual"
            else set()
        )
        assert keys == set(present) | extra  # cells = strata present, none dropped
    # 50 episodes over 3 scenarios, 5 outcomes, 4 materials, 3 styles, 5 lights
    s = strata_cell(summary, "point_named", "scenario", "bin_place")
    assert (
        s["n_units"] in (16, 17) and s["insufficient"] and s["insufficient_reason"] == "n_below_min"
    )
    assert strata_cell(summary, "point_named", "robot", "franka_panda")["insufficient"] is False
    assert strata_cell(summary, "point_named", "outcome", "timeout")["n_units"] == 10
    # a stratum with no data in this capability is a cell with n_units 0, not a missing row
    none = strata_cell(summary, "counterfactual", "scenario", "bin_place")
    assert none["n_units"] > 0
    cf_units = {
        c["value"]: c["n_units"]
        for c in summary.capabilities["counterfactual"]["metrics"]["primary"]["strata"]
        if c["dimension"] == "axis"
    }
    assert cf_units == {"object_mass_kg": 20, "surface_friction": 20}
    assert all(
        c["insufficient"] is False
        for c in summary.capabilities["counterfactual"]["metrics"]["primary"]["strata"]
        if c["dimension"] == "axis"
    )
    # mean cells carry a bootstrap interval; the interval brackets the mean
    d = strata_cell(summary, "point_named", "robot", "franka_panda", "pixel_distance_px")
    assert d["lower"] <= d["mean"] <= d["upper"]


# =========================================================== (b) injected noise, analytic metrics
def _tol(p: float, n: float, sigmas: float = 4.0) -> float:
    return sigmas * math.sqrt(max(p * (1.0 - p), 1e-12) / n) + 1e-9


def test_drop_noise_reproduces_the_analytic_rates(world100: World, cfg: ScoringConfig) -> None:
    p = 0.4
    records = build_records(world100, oracle_reasoner(world100, NoiseSpec(drop_prob=p, seed=1)))
    summary = summarise(score_world(world100, records, cfg), cfg, world100.cfg)
    # a named point is dropped with probability p: hit = 1 - p on the 200 visible items
    named = cell(summary, "point_named")
    assert named["n_trials"] == 200
    assert named["rate"] == pytest.approx(1 - p, abs=_tol(1 - p, 200))
    # three objects counted, each lost with probability p: exact = (1 - p)^3, error = 3 p
    exact = cell(summary, "count")
    assert exact["rate"] == pytest.approx((1 - p) ** 3, abs=_tol((1 - p) ** 3, 100))
    err = cell(summary, "count", "abs_error")
    assert err["mean"] == pytest.approx(3 * p, abs=4 * math.sqrt(3 * p * (1 - p) / 100))
    assert err["lower"] < err["mean"] < err["upper"]
    # kept boxes are untouched: precision stays 1, recall falls to 1 - p
    assert cell(summary, "boxes")["rate"] == 1.0
    n_truth = cell(summary, "boxes", "recall")["n_trials"]
    assert cell(summary, "boxes", "recall")["rate"] == pytest.approx(
        1 - p, abs=_tol(1 - p, n_truth)
    )
    # the temporal answers are not lists: untouched
    assert cell(summary, "outcome_binary")["rate"] == 1.0


def test_flip_noise_reproduces_the_analytic_rates(world100: World, cfg: ScoringConfig) -> None:
    p = 0.3
    records = build_records(world100, oracle_reasoner(world100, NoiseSpec(flip_prob=p, seed=2)))
    summary = summarise(score_world(world100, records, cfg), cfg, world100.cfg)
    # progress: a flip picks one of the 4 other buckets
    prog = cell(summary, "progress")
    n = prog["n_trials"]
    assert prog["rate"] == pytest.approx(1 - p, abs=_tol(1 - p, n))
    # within one bucket: the expectation uses the ground-truth buckets, not the scorer
    q: list[float] = []
    for rec in records:
        reader = world100.reader(rec.episode_id)
        for item in rec.items:
            if item.item_id.startswith("erb-progress-v1"):
                truth = reader.progress_at(item.frames[-1].t_sec).bucket
                assert truth is not None
                far = sum(1 for b in ERProgress if abs(b.bucket_index - truth.bucket_index) > 1)
                q.append(1 - p * far / 4)
    within1 = cell(summary, "progress_within1")
    assert within1["n_trials"] == len(q)
    sd = math.sqrt(sum(x * (1 - x) for x in q)) / len(q)
    assert within1["rate"] == pytest.approx(sum(q) / len(q), abs=4 * sd)
    # binary success: a success flips to a wrong outcome; a failure stays "failed" in 3 of 5 flips
    expected = 0.2 * (1 - p) + 0.8 * (1 - p * 2 / 5)
    assert cell(summary, "outcome_binary")["rate"] == pytest.approx(
        expected, abs=_tol(expected, 100)
    )
    cf = cell(summary, "counterfactual")
    assert cf["n_units"] == 40
    assert cf["rate"] == pytest.approx(1 - p, abs=_tol(1 - p, 40))


def test_time_jitter_reproduces_the_expected_moment_metrics(
    world100: World, cfg: ScoringConfig
) -> None:
    j = 3
    records = build_records(
        world100, oracle_reasoner(world100, NoiseSpec(time_jitter_frames=j, seed=3))
    )
    summary = summarise(score_world(world100, records, cfg), cfg, world100.cfg)
    times = np.array([world100.stamp(i) for i in range(len(world100.steps))])
    last = len(times) - 1

    def expected(gt: float, tol: float) -> float:
        i0 = int(np.flatnonzero(np.abs(times - gt) < 1e-12)[0])
        shifted = [times[min(max(i0 + s, 0), last)] for s in range(-j, j + 1)]
        return float(np.mean([abs(t - gt) <= tol + 1e-9 for t in shifted]))

    getters: list[tuple[str, Callable[[GroundTruthReader], float | None]]] = [
        ("completion", lambda r: r.completion().time_sec),
        ("failure_time", lambda r: r.failure_times().monitor_sec),
    ]
    for cap, getter in getters:
        for metric, tol in (("primary", 1.0), ("within_0.5s", 0.5)):
            probs = [
                expected(g, tol)
                for ep in world100.specs
                if (g := getter(world100.reader(ep))) is not None
            ]
            c = cell(summary, cap, metric)
            assert c["n_units"] == len(probs)
            sd = math.sqrt(sum(x * (1 - x) for x in probs)) / len(probs)
            assert c["rate"] == pytest.approx(sum(probs) / len(probs), abs=4 * sd + 1e-9), (
                cap,
                metric,
            )
        assert cell(summary, cap, "abs_error_sec")["mean"] > 0.0
    # null answers on episodes without a time stay correct (a label that is null cannot shift)
    assert cell(summary, "completion", "null_correct")["rate"] == 1.0


def test_failed_items_are_counted_never_scored(world100: World, cfg: ScoringConfig) -> None:
    p = 0.25
    records = build_records(world100, oracle_reasoner(world100, NoiseSpec(fail_prob=p, seed=4)))
    summary = summarise(score_world(world100, records, cfg), cfg, world100.cfg)
    inputs = summary.inputs
    total = inputs["items"]
    assert inputs["items_failed"] + inputs["items_ok"] == total
    assert inputs["items_failed"] == pytest.approx(
        p * total, abs=4 * math.sqrt(total * p * (1 - p))
    )
    assert inputs["failed_by_class"] == {"invalid_output": inputs["items_failed"]}
    by_prompt = inputs["by_prompt"]
    assert sum(v["failed"] for v in by_prompt.values()) == inputs["items_failed"]
    # what survives is the oracle: every rate is exactly 1, and n shrinks with the failures
    for cap in (*BENCH_CAPABILITIES, "moment_mp4"):
        c = cell(summary, cap)
        assert c["rate"] in (1.0, None), cap
    assert 0 < cell(summary, "point_named")["n_trials"] < 200


def test_repeats_are_a_separate_block_and_do_not_pollute_the_cells(
    world100: World, cfg: ScoringConfig
) -> None:
    noise = NoiseSpec(flip_prob=0.3, seed=5)
    records = build_records(
        world100,
        oracle_reasoner(world100, noise),
        repeats={"erb-temporal-v1": 3},
        episodes=list(world100.specs)[:40],
    )
    base_only = build_records(
        world100, oracle_reasoner(world100, noise), episodes=list(world100.specs)[:40]
    )
    s_rep = summarise(score_world(world100, records, cfg), cfg, world100.cfg)
    s_base = summarise(score_world(world100, base_only, cfg), cfg, world100.cfg)
    # the base run (repeat 1) draws the same noise with or without the extra runs
    assert cell(s_rep, "outcome_binary") == cell(s_base, "outcome_binary")
    rep = s_rep.capabilities["outcome_binary"]["repeatability"]
    assert rep["groups"] == 40 and 0 < rep["agreeing"] < 40
    assert rep["lower"] <= rep["share"] <= rep["upper"]
    assert "repeatability" not in s_base.capabilities["outcome_binary"]
    clean = build_records(
        world100,
        oracle_reasoner(world100),
        repeats={"erb-temporal-v1": 2},
        episodes=list(world100.specs)[:10],
    )
    s_clean = summarise(score_world(world100, clean, cfg), cfg, world100.cfg)
    assert s_clean.capabilities["outcome_binary"]["repeatability"]["share"] == 1.0


# =============================================================== partitions never mix (d)
def test_mixed_partitions_are_refused(world50: World) -> None:
    eps = list(world50.specs)[:4]
    a = build_records(world50, oracle_reasoner(world50), partition("erb-v1"), episodes=eps[:2])
    b = build_records(world50, oracle_reasoner(world50), partition("erb-v2"), episodes=eps[2:])
    assert a[0].partition.partition_id != b[0].partition.partition_id
    with pytest.raises(MixedPartitionError, match="mixed partitions") as err:
        score_records([*a, *b], world50.factory)
    assert a[0].partition.partition_id in str(err.value) and b[0].partition.partition_id in str(
        err.value
    )
    # the thinking level is part of the options hash: another partition too
    c = build_records(
        world50, oracle_reasoner(world50), partition("erb-v1", "high"), episodes=eps[2:]
    )
    with pytest.raises(MixedPartitionError):
        score_records([*a, *c], world50.factory)
    with pytest.raises(MixedPartitionError, match="two records of one episode"):
        score_records([a[0], a[0]], world50.factory)
    with pytest.raises(ScoringError, match="no ER records"):
        score_records([], world50.factory)
    assert issubclass(MixedPartitionError, ScoringError)


# ============================================================ (f) degenerate inputs, no silent NaN
def _assert_no_nan(value: object) -> None:
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for v in cast("dict[str, object]", value).values():
            _assert_no_nan(v)
    elif isinstance(value, (list, tuple)):
        for v in cast("Sequence[object]", value):
            _assert_no_nan(v)


def test_no_items_gives_empty_cells_and_no_trust(cfg: ScoringConfig) -> None:
    world = World(3)
    records = [ERRecord(episode_id=ep, partition=partition(), items=()) for ep in world.specs]
    summary = summarise(score_world(world, records, cfg), cfg, world.cfg)
    for cap in (*BENCH_CAPABILITIES, "moment_mp4"):
        c = cell(summary, cap)
        assert c["n_units"] == 0 and c["rate"] is None and c["insufficient"] is True
        assert c["insufficient_reason"] == "no_data" and c["lower"] is None
    assert summary.inputs["items"] == 0
    decisions = evaluate_trust(summary.measured)
    assert all(
        d.default.tier is None and d.default.reason == "not_measured" for d in decisions.values()
    )
    policy = build_trust_policy(summary.measured, partitions=[], model="mock-er")
    assert policy.capabilities == {}  # fail closed: nothing measured, nothing granted
    _assert_no_nan(summary.capabilities)
    _assert_no_nan(summary.data_quality)


def test_all_failed_items_are_not_scored(cfg: ScoringConfig) -> None:
    world = World(3)
    sha = "a" * 64
    records = [
        ERRecord(
            episode_id=ep,
            partition=partition(),
            items=tuple(
                ERRecordItem.failed(
                    item_id=f"{pid}/K1", error_class=ERErrorClass.rate_limited, request_sha256=sha
                )
                for pid in SCHEMAS
            ),
        )
        for ep in world.specs
    ]
    summary = summarise(score_world(world, records, cfg), cfg, world.cfg)
    assert summary.inputs["items_failed"] == 30 and summary.inputs["items_ok"] == 0
    assert summary.inputs["failed_by_class"] == {"rate_limited": 30}
    assert cell(summary, "point_named")["n_units"] == 0


def test_all_ambiguous_progress_is_counted_not_scored(cfg: ScoringConfig) -> None:
    only_recovery = (PhaseWindow(0.0, 6.0, PhaseLabel.RECOVERY),)
    world = World(6, windows=only_recovery)
    # failed episodes only: a success has a completion time, and Rule 1 (cut after it) is not
    # ambiguous even inside a RECOVERY window
    failed = [ep for ep, spec in world.specs.items() if spec.variant != "success"]
    assert len(failed) == 4
    records = build_records(world, oracle_reasoner(world), episodes=failed)
    summary = summarise(score_world(world, records, cfg), cfg, world.cfg)
    prog = summary.capabilities["progress"]
    assert cell(summary, "progress")["n_units"] == 0 and cell(summary, "progress")["rate"] is None
    amb = prog["ambiguous"]
    assert amb["n_scorable"] == 0 and amb["n_ambiguous"] == 12 and amb["n_cuts"] == 12
    assert amb["ambiguous_share"] == 1.0
    assert prog["excluded"] == {"ambiguous": 12}
    assert np.array(prog["confusion"]["matrix"]).sum() == 0
    assert summary.capabilities["progress_within1"]["ambiguous"]["ambiguous_share"] == 1.0
    _assert_no_nan(summary.capabilities)


def test_zero_variance_and_single_unit_give_finite_intervals(cfg: ScoringConfig) -> None:
    world = World(10)
    summary = summarise(
        score_world(world, build_records(world, oracle_reasoner(world)), cfg), cfg, world.cfg
    )
    err = cell(summary, "count", "abs_error")  # ten identical zeros: no variance
    assert (err["mean"], err["lower"], err["upper"]) == (0.0, 0.0, 0.0)
    assert err["insufficient"] is True  # 10 < 20 units, still reported
    one = World(1)
    s1 = summarise(score_world(one, build_records(one, oracle_reasoner(one)), cfg), cfg, one.cfg)
    c = cell(s1, "count", "abs_error")
    assert c["n_units"] == 1 and c["lower"] is None and c["upper"] is None  # one unit: no bootstrap
    rate = cell(s1, "count")
    assert rate["rate"] == 1.0 and rate["lower"] == pytest.approx(wilson_lower(1, 1), abs=1e-6)
    _assert_no_nan(s1.capabilities)


def test_gt_unavailable_successes_flag_the_temporal_cells(cfg: ScoringConfig) -> None:
    # half of the successes of every task end with the object off the place point (no completion
    # time): D-3 flags the temporal cells of those tasks, they are not dropped
    bad = frozenset({0, 5, 10, 15, 20, 25})
    world = World(60, drop_at_end=bad)
    records = build_records(world, oracle_reasoner(world))
    summary = summarise(score_world(world, records, cfg), cfg, world.cfg)
    q = summary.data_quality["gt_unavailable"]
    assert sum(v["gt_unavailable"] for v in q.values()) == 6
    assert all(v["successful_episodes"] == 4 and v["share"] == 0.5 for v in q.values())
    assert all(v["flagged"] for v in q.values())
    assert summary.capabilities["completion"]["excluded"]["gt_unavailable"] == 6
    for task in q:
        c = strata_cell(summary, "completion", "scenario", task)
        assert c["n_units"] == 2  # the successes that do have a time are still measured
        assert c["insufficient"] is True and c["insufficient_reason"] == "gt_unavailable_share"
        p = strata_cell(summary, "progress", "scenario", task)
        assert p["insufficient_reason"] == "gt_unavailable_share"
        o = strata_cell(summary, "outcome_binary", "scenario", task)
        assert o["insufficient"] is False  # outcomes do not need a completion time
    assert cell(summary, "outcome_binary")["rate"] == 1.0
    # all successes unavailable: the cells are empty but still flagged for the right reason
    all_bad = World(30, drop_at_end=frozenset(range(0, 30, 5)))
    records2 = build_records(all_bad, oracle_reasoner(all_bad))
    s2 = summarise(score_world(all_bad, records2, cfg), cfg, all_bad.cfg)
    for task in s2.data_quality["gt_unavailable"]:
        c = strata_cell(s2, "completion", "scenario", task)
        assert c["n_units"] == 0 and c["insufficient_reason"] == "gt_unavailable_share"


# ==================================================================== item-level exclusions
def _record_of(world: World, ep: str, *items: ERRecordItem) -> ERRecord:
    return ERRecord(episode_id=ep, partition=partition(), items=items)


def _ok(item_id: str, parsed: BaseModel, frames: Sequence[ERFrameRef] = ()) -> ERRecordItem:
    return ERRecordItem.ok(
        item_id=item_id,
        request_sha256="b" * 64,
        response_text=parsed.model_dump_json(),
        parsed=parsed,
        frames=frames,
    )


def test_unscorable_items_are_excluded_with_a_reason(cfg: ScoringConfig) -> None:
    world = World(1)
    ep = next(iter(world.specs))
    k0 = world.k_index["K0"]
    pts = ERPointList(items=(ERPoint(y=458, x=359, label="cylinder"),))
    good_ref = _ref(world, k0, "K0")
    off_grid = ERFrameRef(label="K0", frame_index=k0, t_sec=world.stamp(k0) + 1e-7)
    record = _record_of(
        world,
        ep,
        _ok("erb-point-named-v1/a", pts, [good_ref]),  # scored
        _ok("erb-point-named-v1/b", pts, [off_grid]),  # not a stored frame time
        _ok("erb-point-named-v1/c", pts),  # no frames
        _ok("erb-point-named-v1/d", ERCount(count=3), [good_ref]),  # wrong answer schema
        _ok("erb-nope-v1/e", pts, [good_ref]),  # unknown prompt id
        _ok("erb-contact-v1/K0", pts, [good_ref]),  # no contact at step 0
        _ok("erb-cf-v1/P9", ERCounterfactualAnswer(choice="A")),  # no truth supplied
        _ok("erb-progress-v1/c0", ERProgressAnswer(progress=ERProgress.b0_20)),  # no frames
    )
    score = score_episode(record, world.make_reader(ep), cfg)
    reasons = {(x.capability, x.reason, x.item_id) for x in score.exclusions}
    assert ("point_named", "frame_time_not_stored", "erb-point-named-v1/b") in reasons
    assert ("point_named", "no_frames", "erb-point-named-v1/c") in reasons
    assert ("point_named", "schema_mismatch", "erb-point-named-v1/d") in reasons
    assert ("unknown", "unknown_prompt", "erb-nope-v1/e") in reasons
    assert ("contact", "no_contact_truth", "erb-contact-v1/K0") in reasons
    assert ("counterfactual", "no_counterfactual_truth", "erb-cf-v1/P9") in reasons
    assert ("progress", "no_frames", "erb-progress-v1/c0") in reasons
    assert len([o for o in score.observations if o.metric == "primary"]) == 1  # only item a
    with pytest.raises(ScoringError, match="reader of episode"):
        score_episode(_record_of(world, _ulid(99)), world.make_reader(ep), cfg)


def test_unknown_stratum_dimension_is_an_error(cfg: ScoringConfig) -> None:
    world = World(1)
    ep = next(iter(world.specs))
    record = _record_of(world, ep)
    with pytest.raises(ValueError, match="unknown stratum dimension"):
        score_episode(record, world.make_reader(ep), cfg, strata={"camera": "third"})
    with pytest.raises(ValueError, match="non-empty"):
        score_episode(record, world.make_reader(ep), cfg, strata={"material": " "})
    facts = world.make_reader(ep).facts
    assert default_strata(facts) == {
        "scenario": facts.task_type,
        "shape": "cylinder",
        "robot": "franka_panda",
        "outcome": "success",
    }


def test_labels_map_to_the_stored_times_of_the_frames_that_were_sent(cfg: ScoringConfig) -> None:
    """A label is a name for the frame that carried it; the time comes from ``item.frames``."""
    world = World(1)
    ep = next(iter(world.specs))  # variant "success"
    reader = world.make_reader(ep)
    gt = reader.completion().time_sec
    assert gt is not None
    comp_idx = int(
        np.abs(np.array([world.stamp(i) for i in range(len(world.steps))]) - gt).argmin()
    )
    refs = [_ref(world, i, f"F{i:02d}") for i in range(len(world.steps))]
    other = (comp_idx + 3) % len(world.steps)
    # the same label text points at different stored times depending on which frame carried it
    for label_idx, expect_hit in ((comp_idx, True), (other, False)):
        answer = ERTemporalAnswer(
            completion_frame=f"F{label_idx:02d}", failure_frame=None, outcome=EROutcome.success
        )
        rec = _record_of(world, ep, _ok("erb-temporal-v1/ep", answer, refs))
        score = score_episode(rec, world.make_reader(ep), cfg)
        got = {o.metric: o.num for o in score.observations if o.capability == "completion"}
        assert got["primary"] == (1.0 if expect_hit else 0.0)
    # an answer label that was not sent is a miss and is noted (never a crash, never a hit)
    ghost = ERTemporalAnswer(completion_frame="F99", failure_frame=None, outcome=EROutcome.success)
    score = score_episode(
        _record_of(world, ep, _ok("erb-temporal-v1/ep", ghost, refs)), world.make_reader(ep), cfg
    )
    assert score.notes == ("unknown_frame_label",)
    assert {o.metric: o.num for o in score.observations if o.capability == "completion"}[
        "primary"
    ] == 0.0


def test_mp4_second_maps_to_the_nearest_stored_frame(cfg: ScoringConfig) -> None:
    world = World(1)
    ep = next(iter(world.specs))
    gt = world.make_reader(ep).completion().time_sec
    assert gt is not None
    stamps = world.frames.timestamps_sec
    near = _ok("erb-mp4-v1/mp4", ERMoment(completion_time_seconds=gt + 0.1))  # snaps to gt
    far = _ok("erb-mp4-v1/mp4", ERMoment(completion_time_seconds=gt + 1.7))
    null = _ok("erb-mp4-v1/mp4", ERMoment(completion_time_seconds=None))
    results: list[float] = []
    for item in (near, far, null):
        score = score_episode(_record_of(world, ep, item), world.make_reader(ep), cfg)
        results.append(
            {o.metric: o.num for o in score.observations if o.capability == "moment_mp4"}["primary"]
        )
    assert results == [1.0, 0.0, 0.0]
    assert gt in stamps  # the answer is a stored value (invariant 2)


def test_progress_buckets_and_distance_are_scored_against_the_stored_table(
    cfg: ScoringConfig,
) -> None:
    world = World(1)
    ep = next(iter(world.specs))
    reader = world.make_reader(ep)
    n = len(world.steps)
    refs = [_ref(world, i, f"F{i:02d}") for i in range(n)]
    cut = refs[: max(1, n // 6)]  # early: APPROACH, 0-20
    truth = reader.progress_at(cut[-1].t_sec).bucket
    assert truth is ERProgress.b0_20
    for answer, exact, within1 in (
        (ERProgress.b0_20, 1.0, 1.0),
        (ERProgress.b20_40, 0.0, 1.0),
        (ERProgress.b60_80, 0.0, 0.0),
    ):
        rec = _record_of(
            world, ep, _ok("erb-progress-v1/c1", ERProgressAnswer(progress=answer), cut)
        )
        score = score_episode(rec, world.make_reader(ep), cfg)
        got = {(o.capability, o.metric): o.num for o in score.observations}
        assert got[("progress", "primary")] == exact
        assert got[("progress_within1", "primary")] == within1
        assert got[("progress", "bucket_distance")] == abs(answer.bucket_index - 0)
        assert score.confusion == ((0, answer.bucket_index),)


def test_trajectory_checks_are_scored_per_test(cfg: ScoringConfig) -> None:
    world = World(2)  # episode 1 is a bin_place task: the end must be inside the bin
    ep = list(world.specs)[1]
    assert world.specs[ep].task_type == "bin_place"
    ref = _ref(world, world.k_index["K0"], "K0")

    def run(steps: tuple[ERTrajectoryStep, ...]) -> dict[str, float]:
        rec = _record_of(world, ep, _ok("erb-traj-v1/K0", ERTrajectory(steps=steps), [ref]))
        score = score_episode(rec, world.make_reader(ep), cfg)
        return {o.metric: o.num for o in score.observations if o.capability == "trajectory"}

    good = (
        ERTrajectoryStep(step=0, y=458, x=359, action="grasp"),
        ERTrajectoryStep(step=1, y=729, x=812, action="place"),
    )
    assert run(good) == {
        "primary": 1.0,
        "start_on_object": 1.0,
        "end_in_region": 1.0,
        "clear_of_obstacles": 1.0,
    }
    wrong_end = (good[0], ERTrajectoryStep(step=1, y=100, x=100, action="place"))
    got = run(wrong_end)
    assert got["primary"] == 0.0 and got["end_in_region"] == 0.0 and got["start_on_object"] == 1.0
    through_obstacle = (good[0], ERTrajectoryStep(step=1, y=729, x=190, action="place"))
    assert run(through_obstacle)["clear_of_obstacles"] == 0.0
    assert run(())["primary"] == 0.0  # an empty trajectory is invalid, not an error


# ============================================================================ determinism, trust
def test_summary_is_deterministic_and_independent_of_record_order(
    world50: World, cfg: ScoringConfig
) -> None:
    records = build_records(world50, oracle_reasoner(world50, NoiseSpec(drop_prob=0.2, seed=9)))
    first = summarise(score_world(world50, records, cfg), cfg, world50.cfg)
    again = summarise(score_world(world50, list(reversed(records)), cfg), cfg, world50.cfg)
    assert first.capabilities == again.capabilities and first.inputs == again.inputs
    reseeded = cfg.model_copy(update={"bootstrap": cfg.bootstrap.model_copy(update={"seed": 1})})
    other = summarise(score_world(world50, records, reseeded), reseeded, world50.cfg)
    a = cell(first, "count", "abs_error")
    b = cell(other, "count", "abs_error")
    assert a["mean"] == b["mean"] and (a["lower"], a["upper"]) != (b["lower"], b["upper"])


def _measured(
    n: int, k: int, strata: Sequence[tuple[str, str, int, int]] = ()
) -> MeasuredCapability:
    return MeasuredCapability(
        capability="point_named",
        metric="hit_rate",
        overall=MeasuredCell(n, k),
        strata=tuple((d, v, MeasuredCell(sn, sk)) for d, v, sn, sk in strata),
    )


def test_trust_tiers_follow_d9_thresholds() -> None:
    t = TrustThresholds()
    # ADR F10: 197 of 200 reaches 0.95; 196 does not
    assert wilson_lower(197, 200) >= 0.95 > wilson_lower(196, 200)
    top = evaluate_trust({"point_named": _measured(200, 197)}, t)["point_named"]
    assert top.default.tier is TrustUse.hard_filter and top.default.reason == "overall_lower_bound"
    mid = evaluate_trust({"point_named": _measured(200, 196)}, t)["point_named"]
    assert mid.default.tier is TrustUse.pseudo_label
    soft = evaluate_trust({"point_named": _measured(200, 172)}, t)["point_named"]
    assert soft.default.tier is TrustUse.soft_boost  # ADR: 172 of 200 is the 0.80 edge
    low = evaluate_trust({"point_named": _measured(200, 171)}, t)["point_named"]
    assert low.default.tier is TrustUse.audit_only
    # a stratum of 28 cannot reach hard_filter whatever its score (lower bound 0.879)
    strata = [
        ("scenario", "stack", 28, 28),
        ("scenario", "bin_place", 28, 27),
        ("robot", "x", 19, 19),
    ]
    d = evaluate_trust({"point_named": _measured(200, 200, strata)}, t)["point_named"]
    by = {(s.dimension, s.value): s for s in d.strata}
    assert by[("scenario", "stack")].tier is TrustUse.pseudo_label
    assert by[("scenario", "stack")].wilson_lower == pytest.approx(0.8794, abs=1e-3)
    assert by[("scenario", "bin_place")].tier is TrustUse.soft_boost
    assert (
        by[("robot", "x")].tier is TrustUse.audit_only
        and by[("robot", "x")].reason == "insufficient_n"
    )
    # default: overall bound says hard_filter, the worst stratum's POINT rate (27/28 = 0.964) is
    # read like a lower bound: >= 0.95 does not cap here ...
    assert d.default.tier is TrustUse.hard_filter
    # ... but 24/28 = 0.857 caps the default at pseudo_label, below 0.80 at audit_only
    capped = evaluate_trust(
        {"point_named": _measured(200, 200, [("scenario", "stack", 28, 24)])}, t
    )["point_named"]
    assert capped.default.tier is TrustUse.pseudo_label
    assert capped.default.reason == "capped_by:scenario=stack"
    vetoed = evaluate_trust(
        {"point_named": _measured(200, 200, [("shape", "capsule", 28, 21)])}, t
    )["point_named"]
    assert vetoed.default.tier is TrustUse.audit_only
    # a dimension that is not scenario, shape or robot never caps the default
    uncapped = evaluate_trust(
        {"point_named": _measured(200, 200, [("material", "metal", 28, 10)])}, t
    )["point_named"]
    assert uncapped.default.tier is TrustUse.hard_filter
    # fewer than min_n units overall: audit_only whatever the rate
    tiny = evaluate_trust({"point_named": _measured(19, 19)}, t)["point_named"]
    assert tiny.default.tier is TrustUse.audit_only and tiny.default.reason == "insufficient_n"
    # nothing measured: "none"
    none = evaluate_trust({"point_named": _measured(0, 0)}, t)["point_named"]
    assert none.default.tier is None and none.default.reason == "not_measured"


def test_trust_policy_is_built_validated_and_audited(
    perfect: tuple[list[ERRecord], ScoreSet, Summary],
) -> None:
    _, score_set, summary = perfect
    pid = score_set.partition.partition_id
    policy = build_trust_policy(summary.measured, partitions=[pid], model="mock-er")
    # a hand-inflated policy: grant hard_filter where the measurement supports pseudo_label
    inflated = policy.model_dump(mode="json")
    cap = inflated["capabilities"]["point_named"]
    cap["default"]["allowed_uses"] = ["hard_filter", "pseudo_label", "soft_boost", "audit_only"]
    with pytest.raises(ValueError, match="default allowed_uses"):
        TrustPolicy.model_validate(inflated)  # the schema itself refuses an inflated default
    # a policy whose numbers are inflated consistently is caught against the measurement
    big = {
        k: MeasuredCapability(v.capability, v.metric, MeasuredCell(200, 200), ())
        for k, v in summary.measured.items()
    }
    greedy = build_trust_policy(big, partitions=[pid], model="mock-er")
    conflicts = policy_conflicts(summary.measured, greedy, partition_id=pid)
    assert conflicts and {c.reason for c in conflicts} == {"default_not_supported"}
    assert all(
        c.granted is TrustUse.hard_filter and c.supported is TrustUse.pseudo_label
        for c in conflicts
        if c.capability == "point_named"
    )
    # a policy that does not list the measured partition, and the fail-closed policy
    foreign = policy_conflicts(summary.measured, policy, partition_id="mock-er__erb-v9__00000000")
    assert [c.reason for c in foreign] == ["partition_not_in_policy"]
    assert policy_conflicts(summary.measured, TrustPolicy.fail_closed()) == ()
    # a stratum the measurement does not contain supports nothing
    ghost = _measured(200, 200, [("scenario", "stack", 28, 28)])
    pol = build_trust_policy({"point_named": ghost}, partitions=[pid], model="mock-er")
    seen = policy_conflicts({"point_named": _measured(200, 200)}, pol)
    assert [(c.dimension, c.value, c.reason) for c in seen] == [
        ("scenario", "stack", "stratum_not_measured")
    ]


def test_scoring_and_report_modules_have_no_provider_or_upper_layer_imports() -> None:
    root = Path(__file__).resolve().parents[3] / "src" / "robosearch" / "pipeline" / "_er"
    forbidden = (
        "robosearch.providers",
        "robosearch.search",
        "robosearch.api",
        "robosearch.ltr",
        "robosearch.index",
        "google",
        "socket",
        "requests",
        "httpx",
    )
    for name in ("scoring.py", "report.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module]
            for m in mods:
                assert not any(m == f or m.startswith(f + ".") for f in forbidden), (name, m)


def test_partition_manifest_digest_ties_the_report_input_to_the_records(
    perfect: tuple[list[ERRecord], ScoreSet, Summary],
) -> None:
    records, score_set, summary = perfect
    manifest = partition_manifest(records)
    assert score_set.manifest == manifest
    assert summary.inputs["records_digest"] == manifest.digest
    assert [e.episode_id for e in score_set.episodes] == sorted(r.episode_id for r in records)


# ============================================ ADR-0023 addendum: progress rows, A-1 and A-8 notes
def test_progress_rows_carry_cut_counts_and_the_outcome_split(
    perfect: tuple[list[ERRecord], ScoreSet, Summary],
) -> None:
    _, _, summary = perfect
    for cap in ("progress", "progress_within1"):
        overall = cell(summary, cap)
        assert overall["n_cuts"] == 150 and overall["n_scorable"] == 150
        assert overall["n_ambiguous"] == 0 and overall["ambiguous_share"] == 0.0
        for dim, value in (("outcome", "drop"), ("outcome", "success"), ("robot", "franka_panda")):
            c = strata_cell(summary, cap, dim, value)
            assert c["n_cuts"] == c["n_scorable"] + c["n_ambiguous"]
            assert c["n_cuts"] == 3 * c["n_units"]  # three cuts per episode
    assert strata_cell(summary, "progress", "outcome", "drop")["n_cuts"] == 30
    # the ambiguous share is outcome dependent: only the failed episodes lose cuts to RECOVERY
    recovery = (
        PhaseWindow(0.0, 2.0, PhaseLabel.APPROACH),
        PhaseWindow(2.0, 6.0, PhaseLabel.RECOVERY),
    )
    world = World(10, windows=recovery)
    records = build_records(world, oracle_reasoner(world))
    cfg = load_scoring_config()
    s = summarise(score_world(world, records, cfg), cfg, world.cfg)
    by_outcome = {
        c["value"]: c
        for c in s.capabilities["progress"]["metrics"]["primary"]["strata"]
        if c["dimension"] == "outcome"
    }
    assert by_outcome["success"]["n_ambiguous"] < by_outcome["success"]["n_cuts"]
    assert by_outcome["drop"]["n_ambiguous"] > 0
    assert cell(s, "progress")["n_ambiguous"] == sum(c["n_ambiguous"] for c in by_outcome.values())


def test_push_slide_rows_state_that_the_bucket_is_the_pushed_fraction(
    world50: World, cfg: ScoringConfig
) -> None:
    strata = {
        ep: {**v, "scenario": "push_slide" if i < 5 else "stack"}
        for i, (ep, v) in enumerate(world50.strata.items())
    }
    records = build_records(world50, oracle_reasoner(world50))
    score_set = score_records(records, world50.factory, strata=strata, cf_truth=world50.cf)
    s = summarise(score_set, cfg, world50.cfg)
    push = strata_cell(s, "progress", "scenario", "push_slide")
    assert push["bucket_semantics"] == "pushed_fraction"
    assert "bucket_semantics" not in strata_cell(s, "progress", "scenario", "stack")
    assert "bucket_semantics" not in strata_cell(s, "point_named", "scenario", "push_slide")


def test_outcome_diagnostic_and_exclusions_per_stratum(
    perfect: tuple[list[ERRecord], ScoreSet, Summary],
) -> None:
    _, _, summary = perfect
    diag = summary.data_quality["outcome_binary_diagnostic"]
    # every failed episode of the synthetic world ends with the goal predicate true (A-8: 84 of 480)
    assert diag["failed_episodes_goal_true_at_end"] == 40
    assert diag["accuracy_all"]["n_units"] == 50 and diag["accuracy_all"]["rate"] == 1.0
    assert diag["accuracy_without"]["n_units"] == 10 and diag["accuracy_without"]["rate"] == 1.0
    rows = summary.capabilities["point_named"]["excluded_by_stratum"]
    robot = [r for r in rows if r["dimension"] == "robot"]
    assert robot == [
        {"dimension": "robot", "value": "franka_panda", "reason": "target_not_visible", "count": 50}
    ]
    assert sum(r["count"] for r in rows if r["dimension"] == "scenario") == 50


def test_outcome_diagnostic_counts_only_episodes_with_an_outcome_observation(
    perfect: tuple[list[ERRecord], ScoreSet, Summary], cfg: ScoringConfig, world50: World
) -> None:
    """Counterfactual hosts outside the sample fail with the goal true but have no outcome row."""
    _, score_set, base = perfect
    hosts = tuple(
        EpisodeScore(
            episode_id=f"host{i:02d}",
            strata=(),
            task_type=None,
            task_success=False,
            failure_mode="drop",
            completion_status=None,
            goal_true_at_end=True,
        )
        for i in range(10)
    )
    with_hosts = replace(score_set, episodes=(*score_set.episodes, *hosts))
    diag = summarise(with_hosts, cfg, world50.cfg).data_quality["outcome_binary_diagnostic"]
    assert diag == base.data_quality["outcome_binary_diagnostic"]
    n_all = diag["accuracy_all"]["n_units"]
    assert diag["failed_episodes_goal_true_at_end"] == 40
    assert n_all - diag["accuracy_without"]["n_units"] == diag["failed_episodes_goal_true_at_end"]


def test_two_spatial_items_on_one_stored_frame_are_counted(cfg: ScoringConfig) -> None:
    world = World(1)
    ep = next(iter(world.specs))
    k1 = world.k_index["K1"]
    pts = ERPointList(items=(ERPoint(y=458, x=359, label="cylinder"),))
    same = [_ref(world, k1, "K1")]
    rec = _record_of(
        world, ep, _ok("erb-point-named-v1/K1", pts, same), _ok("erb-point-named-v1/K2", pts, same)
    )
    assert score_episode(rec, world.make_reader(ep), cfg).notes == ("spatial_frames_coincide",)
    apart = _record_of(
        world,
        ep,
        _ok("erb-point-named-v1/K1", pts, same),
        _ok("erb-point-named-v1/K2", pts, [_ref(world, world.k_index["K0"], "K2")]),
    )
    assert score_episode(apart, world.make_reader(ep), cfg).notes == ()


def test_k_eff_rounds_half_to_even_like_the_adr_round() -> None:
    """ADR D-4 ``k_eff = round(p * E)``: 21 of 40 trials over 20 units is 10.5 -> 10 (not 11)."""
    from robosearch.pipeline._er.scoring import Obs, _rate_cell  # pyright: ignore[reportPrivateUsage]

    def obs(successes: int) -> list[Obs]:
        out: list[Obs] = []
        for i in range(20):  # 20 episodes, 2 trials each
            num = min(2, max(0, successes - 2 * i))
            out.append(
                Obs("point_named", "hit_rate", f"e{i:02d}", "erb-point-named-v1/K1", 1, num, 2.0)
            )
        return out

    cell, measured = _rate_cell(obs(21), "episode", 20, 4, None)
    assert (cell["successes"], cell["n_units"], cell["k_eff"]) == (21, 20, 10)  # type: ignore[index]
    assert measured == MeasuredCell(20, 10)
    cell, _ = _rate_cell(obs(23), "episode", 20, 4, None)  # 11.5 -> 12 (half to even)
    assert cell["k_eff"] == 12  # type: ignore[index]
    cell, _ = _rate_cell(obs(22), "episode", 20, 4, None)  # 11.0 exactly
    assert cell["k_eff"] == 11  # type: ignore[index]
