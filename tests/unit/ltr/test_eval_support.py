"""Shared builders of the ``test_eval*`` modules (no tests live here)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from robosearch.ltr._eval.config import Spans, load_eval_config
from robosearch.ltr._eval.groundtruth import GroundTruth
from robosearch.ltr._eval.metrics import Display

EP = "01JDK3M9Q2R7T5V8X1ZB4C{:04d}"


def ep(n: int) -> str:
    return EP.format(n)


def sid(episode: int, n: int = 0) -> str:
    return f"{ep(episode)}:sliding_2s:{n:04d}"


def plain_display(
    order: Sequence[str], scores: Mapping[str, float] | None, mmr: bool, k: int
) -> tuple[str, ...]:
    """No NMS, no MMR: the order as given, cut at ``k``."""
    del scores, mmr
    return tuple(order[:k])


def episode_nms_display(
    order: Sequence[str], scores: Mapping[str, float] | None, mmr: bool, k: int
) -> tuple[str, ...]:
    """A stand-in for NMS: keep only the best-ranked segment of each episode."""
    del scores, mmr
    seen: set[str] = set()
    out: list[str] = []
    for s in order:
        e = s.split(":")[0]
        if e not in seen:
            seen.add(e)
            out.append(s)
    return tuple(out[:k])


DISPLAY_TYPE: Display = plain_display


def cfg():
    return load_eval_config()


def spans() -> Spans:
    from robosearch.ltr._eval.config import load_spans
    from robosearch.ltr._labels.tier1_config import load_tier1_config

    return load_spans(load_tier1_config(), load_eval_config().tau)


def gt(
    segment_id: str,
    *,
    robot: str | None = "franka_panda",
    task: str | None = "pick_and_place",
    lighting: str | None = "default",
    shape: str | None = "box",
    phase: str | None = "GRASP_LIFT",
    mass: float | None = 0.5,
    friction: float | None = 0.8,
    disturbance: float | None = 0.0,
    failure: str | None = "none",
    stability: float | None = 1.0,
    success: bool | None = True,
) -> GroundTruth:
    return GroundTruth(
        segment_id=segment_id,
        episode_id=segment_id.split(":")[0],
        robot_model=robot,
        task_type=task,
        ctrl_mode="position",
        lighting_preset=lighting,
        object_shape=shape,
        phase=phase,
        object_mass_kg=mass,
        surface_friction=friction,
        disturbance_force_n=disturbance,
        gravity_mps2=9.81,
        failure_mode=failure,
        physics_stability_score=stability,
        task_success=success,
    )
