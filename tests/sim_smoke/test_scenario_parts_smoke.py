"""Contact and render smoke of the Phase 6 object / environment library (ADR-0021 D-3, P6-A2).

Every library item (five target shapes, bin, shelf board, obstacles, distractors, stack bases)
is built into a scenario scene of both robots and stepped headless from the ``home`` keyframe
(the arm holds its home pose): the target rests on the table, free parts rest where placed,
static parts never move, no robot geom touches a part, nothing penetrates. One layout per robot
is rendered (RGB + segmentation, both cameras) in a dedicated ``spawn`` process inside a
``with mujoco.Renderer`` block, after ``mj_forward`` (CLAUDE.md §2.3, invariants 4, 5, 10).
Run under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --label p6-a2 -- env OMP_NUM_THREADS=1 \\
        ROBOSEARCH_WORKERS=2 uv run --no-sync pytest -q -p no:cacheprovider \\
        tests/sim_smoke/test_scenario_parts_smoke.py
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from robosearch.sim import configure_mujoco_gl, import_mujoco
from robosearch.sim._collision import CLS_ARM, CLS_FINGER, CLS_HAND, classify_geoms
from robosearch.sim._mjcf.scenario_parts import PART_KINDS, ScenarioLayout
from robosearch.sim.mjcf_builder import (
    BuiltScene,
    SceneParams,
    build_scene,
    load_model,
    plan_layout,
    scenario_descriptor,
)
from robosearch.sim.robot_descriptor import OBJECT_SHAPES, ObjectShape, load_robot_descriptor

pytestmark = pytest.mark.sim

ROBOTS = ("franka_panda", "ur5e_2f85")
DIR = math.radians(150.0)
SETTLE_STEPS = 2500  # 5 s at 2 ms
REST_MOVE_M = 0.002
REST_TILT_DEG = 2.0
MAX_PENETRATION_M = 0.002
CASES: dict[str, dict[str, Any]] = {
    "cluttered": {"place_target": "table", "n_distractors": 5, "n_obstacles": 2},
    "bin": {"place_target": "bin", "place_offset_m": 0.17, "place_direction_rad": DIR},
    "shelf": {
        "place_target": "shelf",
        "place_offset_m": 0.18,
        "place_direction_rad": DIR,
        "shelf_height_m": 0.12,
    },
    "stack": {
        "place_target": "stack",
        "place_offset_m": 0.15,
        "place_direction_rad": DIR,
        "n_stack_base": 2,
    },
    "lift": {"place_target": "none"},
}


@pytest.fixture(scope="module")
def mj() -> Iterator[Any]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUJOCO_GL", configure_mujoco_gl(env=dict(os.environ)))
        yield import_mujoco()


def _scene(
    robot: str, shape: ObjectShape, case: str, seed: int, friction: float = 0.6
) -> tuple[ScenarioLayout, BuiltScene]:
    layout = plan_layout(robot, target_shape=shape, episode_seed=seed, **CASES[case])
    params = SceneParams(object_shape=shape, object_mass_kg=0.4, surface_friction=friction)
    return layout, build_scene(robot, params, layout=layout)


def _tilt_deg(xmat: Any) -> float:
    """Angle (deg) between the body z axis and world z (yaw-independent)."""
    zz = float(np.asarray(xmat, dtype=np.float64).reshape(9)[8])
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


@pytest.mark.parametrize("robot", ROBOTS)
def test_every_library_item_builds_with_its_asset_hash_recorded(robot: str) -> None:
    legacy = build_scene(robot)
    kinds: set[str] = set()
    shapes: set[str] = set()
    for i, shape in enumerate(OBJECT_SHAPES):
        for case in CASES:
            layout, built = _scene(robot, shape, case, seed=i)  # type: ignore[arg-type]
            assert len(built.asset_manifest_sha256) == 64
            assert built.asset_manifest_sha256 == legacy.asset_manifest_sha256
            assert built.menagerie_commit == legacy.menagerie_commit
            assert f'name="object_{shape}"' in built.xml_text
            kinds |= {p.kind for p in layout.parts}
            shapes |= {f"{p.kind}:{p.shape}" for p in layout.parts}
    assert kinds == set(PART_KINDS)
    assert {"distractor:box", "distractor:cylinder", "distractor:sphere"} <= shapes
    assert {"obstacle:box", "obstacle:cylinder"} <= shapes


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("shape", OBJECT_SHAPES)
def test_items_rest_and_static_parts_stay(mj: Any, robot: str, case: str, shape: str) -> None:
    layout, built = _scene(robot, shape, case, seed=3, friction=0.3)  # type: ignore[arg-type]
    model = load_model(built)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, int(model.key("home").id))
    mj.mj_forward(model, data)
    start = {n: np.array(data.body(n).xpos, copy=True) for n in layout.entity_names}
    desc = scenario_descriptor(load_robot_descriptor(robot), layout)
    cls = classify_geoms(model, desc, shape, other_object_bodies=layout.part_bodies)
    robot_cls = np.isin(cls.geom_class, (CLS_ARM, CLS_HAND, CLS_FINGER))
    part_bodies = {int(model.body(n).id) for n in layout.part_bodies}
    max_pen = 0.0
    for step in range(SETTLE_STEPS):
        mj.mj_step(model, data)
        if step % 50 == 0 and data.ncon:
            g1 = np.asarray(data.contact.geom1)[: data.ncon]
            g2 = np.asarray(data.contact.geom2)[: data.ncon]
            dist = np.asarray(data.contact.dist)[: data.ncon]
            max_pen = max(max_pen, float(-dist.min()))
            for a, b in zip(g1.tolist(), g2.tolist(), strict=True):
                on_part = (
                    int(cls.geom_body[a]) in part_bodies or int(cls.geom_body[b]) in part_bodies
                )
                assert not (on_part and (robot_cls[a] or robot_cls[b])), "robot touches a part"
    assert np.isfinite(data.qpos).all()
    assert max_pen < MAX_PENETRATION_M
    target = layout.target.body
    assert np.linalg.norm(data.body(target).xpos - start[target]) < REST_MOVE_M
    assert _tilt_deg(data.body(target).xmat) < REST_TILT_DEG
    table = int(model.geom("table_top").id)
    tgeom = int(model.geom(layout.target.geom).id)
    pairs = {
        frozenset((int(a), int(b)))
        for a, b in zip(
            np.asarray(data.contact.geom1)[: data.ncon],
            np.asarray(data.contact.geom2)[: data.ncon],
            strict=True,
        )
    }
    assert frozenset((table, tgeom)) in pairs, "target does not rest on the table"
    for part in layout.parts:
        now = np.asarray(data.body(part.name).xpos, dtype=np.float64)
        moved = float(np.linalg.norm(now - start[part.name]))
        if part.free:
            assert moved < REST_MOVE_M, part.name
            assert _tilt_deg(data.body(part.name).xmat) < REST_TILT_DEG, part.name
        else:
            assert moved == 0.0, part.name
    if case == "stack":
        b1 = int(model.geom("stack_base_1_geom").id)
        b2 = int(model.geom("stack_base_2_geom").id)
        assert frozenset((b1, b2)) in pairs and frozenset((table, b1)) in pairs


# -------------------------------------------------------------------------- render smoke
def _render_child(xml_text: str, menagerie_root: str, out: Any) -> None:
    """Spawned render worker: compile, reset, ``mj_forward``, render inside ``with``."""
    from pathlib import Path

    from robosearch.sim import import_mujoco as _imp
    from robosearch.sim.mjcf_builder import load_model as _load

    mujoco = _imp()
    model = _load(xml_text, Path(menagerie_root))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, int(model.key("home").id))
    mujoco.mj_forward(model, data)
    result: dict[str, Any] = {}
    with mujoco.Renderer(model, 240, 320) as renderer:
        for cam in ("wrist_cam", "third_person_cam"):
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            rgb = np.array(renderer.render(), copy=True)
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=cam)
            seg = np.array(renderer.render(), copy=True)
            renderer.disable_segmentation_rendering()
            geom_ids = sorted({int(g) for g in np.unique(seg[..., 0][seg[..., 1] == 5])})
            result[cam] = {
                "rgb_std": float(rgb.std()),
                "rgb_finite": bool(np.isfinite(rgb).all()),
                "shape": list(rgb.shape),
                "geoms": geom_ids,
            }
    out.put(result)


@pytest.mark.parametrize("robot", ROBOTS)
def test_render_smoke_of_a_layout(robot: str, tmp_path: Any) -> None:
    from robosearch.sim.robot_descriptor import repo_root

    layout, built = _scene(robot, "capsule", "bin", seed=5)
    clutter, clutter_built = _scene(robot, "sphere", "cluttered", seed=5)
    ctx = mp.get_context("spawn")
    env = dict(os.environ)
    env["MUJOCO_GL"] = configure_mujoco_gl(env=env)
    menagerie = str(repo_root() / "third_party" / "mujoco_menagerie")
    for lay, scene in ((layout, built), (clutter, clutter_built)):
        queue = ctx.Queue()
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("MUJOCO_GL", env["MUJOCO_GL"])
            patch.chdir(tmp_path)  # MUJOCO_LOG.TXT never lands in the repo
            proc = ctx.Process(target=_render_child, args=(scene.xml_text, menagerie, queue))
            proc.start()
            try:
                result = queue.get(timeout=120)
            finally:
                proc.join(timeout=60)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
        assert proc.exitcode == 0
        model = load_model(scene)
        visible = set(result["wrist_cam"]["geoms"]) | set(result["third_person_cam"]["geoms"])
        for cam in ("wrist_cam", "third_person_cam"):
            assert result[cam]["shape"] == [240, 320, 3]
            assert result[cam]["rgb_finite"] and result[cam]["rgb_std"] > 1.0
        assert int(model.geom(lay.target.geom).id) in visible, "target not rendered"
        seen_parts = [
            p.name
            for p in lay.parts
            if any(
                int(model.geom_bodyid[g]) == int(model.body(p.name).id)
                for g in range(model.ngeom)
                if g in visible
            )
        ]
        assert len(seen_parts) >= max(1, len(lay.parts) - 2), (seen_parts, lay.part_bodies)
