"""P7-S1 unit tests of ``sim.camera``: intrinsics, projection, entity map, stored-step restore.

No renderer and no GL context: everything runs on compiled ``MjModel`` objects built from tiny
inline MJCF strings. Sign conventions are pinned twice: analytically (a point right of / above
the optical axis lands right of / above the image centre) and against MuJoCo itself (``mj_ray``
through a pixel hits the geom the projection says it should; no OpenGL involved).
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray

from robosearch.sim import configure_mujoco_gl, import_mujoco
from robosearch.sim._collision import (
    CLS_FINGER,
    CLS_OTHER,
    CLS_OTHER_OBJECT,
    CLS_TABLE,
    CLS_TARGET,
    GeomClassification,
    unexpected_pair_table,
)
from robosearch.sim.camera import (
    CameraIntrinsics,
    CameraPose,
    CameraView,
    TelemetryState,
    build_geom_entity_map,
    camera_intrinsics,
    camera_pose,
    camera_view,
    contact_points,
    contact_points_at_step,
    depth_mm_to_m,
    exact_step_for_time,
    lift,
    normalized_to_pixel,
    pixel_to_index,
    pixel_to_normalized,
    project,
    restore_step,
    step_for_time,
)
from robosearch.sim.robot_descriptor import repo_root

F64 = NDArray[np.float64]

SCENE = """
<mujoco model="tiny">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <camera name="top" pos="0 0 1" xyaxes="1 0 0 0 1 0" fovy="60" resolution="320 240"/>
    <body name="table" pos="0.5 0 0.1">
      <geom name="table_top" type="box" size="0.2 0.2 0.1"/>
    </body>
    <body name="robot_mount" pos="-0.5 0 0">
      <geom name="mount_geom" type="cylinder" size="0.05 0.05"/>
      <body name="link1" pos="0 0 0.1">
        <joint name="j1" type="hinge" axis="0 0 1"/>
        <geom name="link1_geom" type="capsule" size="0.02 0.05"/>
        <body name="hand" pos="0 0 0.1">
          <joint name="j2" type="hinge" axis="0 1 0"/>
          <geom name="hand_geom" type="box" size="0.02 0.02 0.02"/>
        </body>
      </body>
    </body>
    <body name="object_box" pos="0.2 0.1 0.05">
      <freejoint name="object_free"/>
      <geom name="object_box_geom" type="box" size="0.03 0.03 0.03"/>
    </body>
    <body name="bin" pos="-0.3 0.4 0.05">
      <geom name="bin_floor" type="box" size="0.1 0.1 0.01"/>
      <geom name="bin_wall" type="box" size="0.1 0.01 0.05" pos="0 0.1 0.05"/>
    </body>
    <body name="obstacle_1" pos="0.3 -0.4 0.05">
      <geom name="obs1" type="box" size="0.02 0.02 0.05"/>
    </body>
    <body name="distractor_2" pos="0.4 -0.3 0.05">
      <freejoint name="dis_free"/>
      <geom name="dis2" type="sphere" size="0.02"/>
    </body>
    <body name="stack_base_0" pos="0.1 -0.2 0.05">
      <geom name="stack0" type="box" size="0.03 0.03 0.03"/>
    </body>
    <body name="shelf_board" pos="0.6 0.5 0.3">
      <geom name="shelf_geom" type="box" size="0.1 0.1 0.01"/>
    </body>
    <body name="rig" pos="0 1.5 1">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <camera name="rigcam" xyaxes="1 0 0 0 1 0" fovy="45"/>
      <geom name="rig_geom" type="sphere" size="0.01" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""

CONTACT_SCENE = """
<mujoco model="contacts">
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <geom name="table_top" type="plane" size="2 2 0.1"/>
    <body name="finger" pos="0 0 0.5">
      <freejoint name="finger_free"/>
      <geom name="finger_geom" type="box" size="0.05 0.05 0.05"/>
    </body>
    <body name="object_box" pos="0 0 0.58">
      <freejoint name="object_free"/>
      <geom name="object_geom" type="box" size="0.05 0.05 0.05"/>
    </body>
    <body name="other" pos="1 0 0.04">
      <freejoint name="other_free"/>
      <geom name="other_geom" type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture(scope="module")
def mj() -> Iterator[Any]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUJOCO_GL", configure_mujoco_gl(env=dict(os.environ)))
        yield import_mujoco()


@pytest.fixture(scope="module")
def model(mj: Any) -> Any:
    return mj.MjModel.from_xml_string(SCENE)


@pytest.fixture
def data(mj: Any, model: Any) -> Any:
    out = mj.MjData(model)
    mj.mj_forward(model, out)
    return out


def _view(mj: Any, model: Any, data: Any, name: str = "top", **size: int) -> CameraView:
    return camera_view(model, data, name, **size)


# ----------------------------------------------------------------------------------- intrinsics
def test_intrinsics_focal_length_and_principal_point() -> None:
    intr = CameraIntrinsics.from_fovy(90.0, width=320, height=240)
    assert intr.focal_px == pytest.approx(120.0)  # (H / 2) / tan(45 deg)
    assert (intr.cx, intr.cy) == (160.0, 120.0)
    intr45 = CameraIntrinsics.from_fovy(45.0, width=640, height=480)
    assert intr45.focal_px == pytest.approx(240.0 / math.tan(math.radians(22.5)))
    assert (intr45.cx, intr45.cy) == (320.0, 240.0)


def test_intrinsics_from_model_use_fovy_and_stored_resolution(mj: Any, model: Any) -> None:
    intr = camera_intrinsics(model, "top")
    assert (intr.width, intr.height) == (320, 240)  # resolution="320 240" of the MJCF
    assert intr.fovy_deg == pytest.approx(60.0)
    assert intr.focal_px == pytest.approx(120.0 / math.tan(math.radians(30.0)))
    big = camera_intrinsics(model, "top", width=640, height=480)
    assert (big.width, big.height) == (640, 480)
    assert big.focal_px == pytest.approx(2.0 * intr.focal_px)  # same fovy: focal scales with H


def test_intrinsics_reject_bad_input(mj: Any, model: Any) -> None:
    with pytest.raises(ValueError, match="fovy"):
        CameraIntrinsics.from_fovy(0.0, width=320, height=240)
    with pytest.raises(ValueError, match="fovy"):
        CameraIntrinsics.from_fovy(180.0, width=320, height=240)
    with pytest.raises(ValueError, match="fovy"):
        CameraIntrinsics.from_fovy(float("nan"), width=320, height=240)
    with pytest.raises(ValueError, match="size"):
        CameraIntrinsics.from_fovy(45.0, width=0, height=240)
    with pytest.raises(ValueError, match="no camera"):
        camera_intrinsics(model, "nope")
    with pytest.raises(ValueError, match="both"):
        camera_intrinsics(model, "top", width=320)


def test_intrinsics_reject_sensor_size_cameras(mj: Any) -> None:
    """An explicit-intrinsics camera (``sensorsize``) does not follow the fovy formula."""
    xml = (
        '<mujoco><worldbody><camera name="c" pos="0 0 1" resolution="320 240" '
        'sensorsize="0.01 0.0075" focal="0.01 0.01"/></worldbody></mujoco>'
    )
    model = mj.MjModel.from_xml_string(xml)
    with pytest.raises(ValueError, match="sensorsize"):
        camera_intrinsics(model, "c")


# --------------------------------------------------------------------------------------- pose
def test_camera_pose_is_a_copy_of_cam_xpos_xmat(mj: Any, model: Any, data: Any) -> None:
    pose = camera_pose(model, data, "top")
    cid = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, "top"))
    np.testing.assert_allclose(pose.position, data.cam_xpos[cid])
    np.testing.assert_allclose(pose.rotation, data.cam_xmat[cid].reshape(3, 3))
    assert pose.position.shape == (3,) and pose.rotation.shape == (3, 3)
    data.cam_xpos[cid] = 99.0  # invariant 3: the pose owns its memory
    assert float(pose.position[0]) == 0.0
    assert not pose.position.flags.writeable


def test_camera_pose_follows_restored_state_and_stored_time(mj: Any, model: Any) -> None:
    n = 5
    data = mj.MjData(model)
    qpos = np.tile(np.array(data.qpos, dtype=np.float64), (n, 1))
    slide = int(model.joint("slide").qposadr[0])
    qpos[:, slide] = np.linspace(0.0, 0.4, n)
    # free-joint quaternions must stay unit: tile of the default qpos keeps them
    time_sec = np.arange(n, dtype=np.float64) * 0.002
    state = TelemetryState.from_arrays(
        time_sec,
        qpos=qpos,
        qvel=np.zeros((n, model.nv)),
        ctrl=np.zeros((n, 0)),
        act=np.zeros((n, 0)),
        timestep_sec=0.002,
    )
    rig_x: list[float] = []
    for step in (0, 2, 4):
        restore_step(model, data, state, step)
        assert float(data.time) == float(time_sec[step])  # the stored time, exactly
        pose = camera_pose(model, data, "rigcam")
        rig_x.append(float(pose.position[0]))
    np.testing.assert_allclose(rig_x, [0.0, 0.2, 0.4], atol=1e-9)
    # the same state restored twice gives the same pose (idempotent, forward is deterministic)
    restore_step(model, data, state, 4)
    np.testing.assert_allclose(camera_pose(model, data, "rigcam").position[0], 0.4, atol=1e-9)


def test_restore_step_runs_forward(mj: Any, model: Any) -> None:
    """The pose of a restored step is available only because ``mj_forward`` ran (invariant 5)."""
    data = mj.MjData(model)
    qpos = np.array(data.qpos, dtype=np.float64)[None, :].copy()
    qpos[0, int(model.joint("slide").qposadr[0])] = 0.3
    state = TelemetryState.from_arrays(
        np.array([0.0]),
        qpos=qpos,
        qvel=np.zeros((1, model.nv)),
        ctrl=np.zeros((1, 0)),
        act=np.zeros((1, 0)),
        timestep_sec=0.002,
    )
    restore_step(model, data, state, 0)
    assert float(camera_pose(model, data, "rigcam").position[0]) == pytest.approx(0.3)


def test_telemetry_state_validates_shapes() -> None:
    ok = np.zeros((3, 2))
    with pytest.raises(ValueError, match="strictly increasing"):
        TelemetryState.from_arrays(
            np.array([0.0, 0.0, 0.1]),
            qpos=ok,
            qvel=ok,
            ctrl=np.zeros((3, 0)),
            act=np.zeros((3, 0)),
            timestep_sec=0.002,
        )
    with pytest.raises(ValueError, match="rows"):
        TelemetryState.from_arrays(
            np.array([0.0, 0.1, 0.2]),
            qpos=np.zeros((2, 2)),
            qvel=ok,
            ctrl=np.zeros((3, 0)),
            act=np.zeros((3, 0)),
            timestep_sec=0.002,
        )


def test_step_lookup_nearest_exact_and_out_of_range() -> None:
    time_sec = np.arange(11, dtype=np.float64) * 0.002
    assert step_for_time(time_sec, 0.0) == 0
    assert step_for_time(time_sec, 0.0031) == 2  # nearer 0.004 than 0.002
    dyadic = np.arange(5, dtype=np.float64) * 0.25
    assert step_for_time(dyadic, 0.125) == 0  # exact tie: the lowest index
    assert step_for_time(dyadic, 0.375) == 1
    assert step_for_time(time_sec, float(time_sec[-1]) + 0.0009) == 10
    with pytest.raises(ValueError, match="outside"):
        step_for_time(time_sec, float(time_sec[-1]) + 0.0011)
    with pytest.raises(ValueError, match="outside"):
        step_for_time(time_sec, -0.0011)
    with pytest.raises(ValueError, match="finite"):
        step_for_time(time_sec, float("nan"))
    assert exact_step_for_time(time_sec, float(time_sec[7])) == 7
    with pytest.raises(ValueError, match="not a stored"):
        exact_step_for_time(time_sec, 0.0071)


# ------------------------------------------------------------------ projection / lift / signs
def test_project_signs_and_principal_point(mj: Any, model: Any, data: Any) -> None:
    view = _view(mj, model, data)  # camera at (0, 0, 1) looking down, image right = +x, up = +y
    u, v, d = view.project(np.array([0.0, 0.0, 0.0]))
    assert (float(u), float(v)) == (pytest.approx(160.0), pytest.approx(120.0))
    assert float(d) == pytest.approx(1.0)
    u, v, _ = view.project(np.array([0.2, 0.0, 0.0]))
    assert float(u) > 160.0 and float(v) == pytest.approx(120.0)  # +x is image right
    u, v, _ = view.project(np.array([0.0, 0.2, 0.0]))
    assert float(v) < 120.0 and float(u) == pytest.approx(160.0)  # +y is image up (smaller row)
    f = view.intrinsics.focal_px
    u, v, _ = view.project(np.array([0.2, 0.2, 0.0]))
    assert float(u) == pytest.approx(160.0 + 0.2 * f)
    assert float(v) == pytest.approx(120.0 - 0.2 * f)


def test_lift_project_round_trip_on_a_body_centre(mj: Any, model: Any, data: Any) -> None:
    view = _view(mj, model, data)
    centre = np.array(data.xpos[int(model.body("object_box").id)], dtype=np.float64)
    u, v, depth = view.project(centre)
    back = view.lift(u, v, depth)
    np.testing.assert_allclose(back, centre, atol=1e-9)
    u2, v2, d2 = view.project(back)
    assert abs(float(u2) - float(u)) < 1.0 and abs(float(v2) - float(v)) < 1.0  # within 1 pixel
    assert float(d2) == pytest.approx(float(depth))


def test_round_trip_on_a_rotated_camera(mj: Any, model: Any, data: Any) -> None:
    """A camera whose axes are not the world axes (the real third_person_cam case)."""
    xml = SCENE.replace(
        '<camera name="top" pos="0 0 1" xyaxes="1 0 0 0 1 0" fovy="60"',
        '<camera name="top" pos="1.1 0 0.9" xyaxes="0 1 0 -0.6 0 0.8" fovy="45"',
    )
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    view = camera_view(m, d, "top")
    points = np.array(
        [d.xpos[int(m.body(n).id)] for n in ("object_box", "stack_base_0", "bin", "table")],
        dtype=np.float64,
    )
    u, v, depth = view.project(points)
    assert bool((depth > 0).all())
    np.testing.assert_allclose(view.lift(u, v, depth), points, atol=1e-9)


def test_projection_agrees_with_mujoco_rays(mj: Any, model: Any, data: Any) -> None:
    """A ray through the projected pixel of a body centre hits that body (no GL involved)."""
    view = _view(mj, model, data)
    for name in ("object_box", "stack_base_0", "distractor_2"):
        body = int(model.body(name).id)
        centre = np.array(data.xpos[body], dtype=np.float64)
        u, v, _ = view.project(centre)
        near = view.lift(u, v, np.float64(1.0))  # a point on the ray, 1 m in front of the camera
        direction = near - view.pose.position
        direction /= np.linalg.norm(direction)
        geomid = np.zeros(1, dtype=np.int32)
        dist = mj.mj_ray(model, data, view.pose.position, direction, None, 1, -1, geomid)
        assert dist > 0.0
        assert int(model.geom_bodyid[int(geomid[0])]) == body
        hit = view.pose.position + dist * direction
        _, _, depth = view.project(hit)
        np.testing.assert_allclose(view.lift(u, v, depth), hit, atol=1e-9)


def test_points_behind_the_camera_and_zero_depth_are_guarded() -> None:
    intr = CameraIntrinsics.from_fovy(60.0, width=320, height=240)
    pose = CameraPose(position=np.zeros(3), rotation=np.eye(3))  # looks along world -z
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no divide-by-zero RuntimeWarning may leak
        u, v, d = project(
            np.array([[0.1, 0.1, 1.0], [0.1, 0.1, 0.0], [0.1, 0.1, -1.0]]), pose, intr
        )
        assert np.isnan(u[:2]).all() and np.isnan(v[:2]).all()  # behind / on the camera plane
        assert float(d[0]) < 0.0 and float(d[1]) == 0.0 and float(d[2]) == 1.0
        assert bool(np.isfinite(u[2])) and bool(np.isfinite(v[2]))
        out = lift(
            np.array([10.0, 10.0, 10.0, 10.0]),
            np.array([5.0, 5.0, 5.0, 5.0]),
            np.array([0.0, -1.0, np.nan, np.inf]),
            pose,
            intr,
        )
    assert out.shape == (4, 3) and bool(np.isnan(out).all())  # never garbage for a bad depth
    nan_in = project(np.array([np.nan, 0.0, -1.0]), pose, intr)
    assert all(bool(np.isnan(x)) for x in (nan_in[0], nan_in[1])) and bool(np.isnan(nan_in[2]))


def test_depth_mm_to_m_maps_background_zero_to_nan() -> None:
    mm = np.array([[0, 1000], [1500, 65535]], dtype=np.uint16)
    out = depth_mm_to_m(mm)
    assert out.dtype == np.float64
    assert bool(np.isnan(out[0, 0]))  # 0 mm is "no measurement" (Pass 2 background)
    np.testing.assert_allclose(out[0, 1], 1.0)
    np.testing.assert_allclose(out[1, 0], 1.5)
    assert bool(np.isnan(out[1, 1]))  # saturated: not a measurement either


def test_lift_from_a_stored_depth_pixel_matches_the_surface(mj: Any, model: Any, data: Any) -> None:
    """Depth at a pixel (what Pass 2 stores) lifts back onto the geom the ray hits."""
    view = _view(mj, model, data)
    u, v = 100.5, 150.5  # image left / below the centre: the open floor, nothing else in the way
    ray = view.lift(np.float64(u), np.float64(v), np.float64(1.0)) - view.pose.position
    ray /= np.linalg.norm(ray)
    geomid = np.zeros(1, dtype=np.int32)
    dist = mj.mj_ray(model, data, view.pose.position, ray, None, 1, -1, geomid)
    assert dist > 0.0 and int(geomid[0]) == int(model.geom("floor").id)
    hit = view.pose.position + dist * ray
    _, _, z_depth = view.project(hit)
    lifted = view.lift(np.float64(u), np.float64(v), z_depth)
    np.testing.assert_allclose(lifted, hit, atol=1e-9)
    assert float(lifted[2]) == pytest.approx(0.0, abs=1e-9)  # on the floor plane


# ---------------------------------------------------------------------------- 0..1000 convention
def test_normalized_to_pixel_and_back() -> None:
    assert normalized_to_pixel(500, 500, 240, 320) == (160.0, 120.0)  # (u, v)
    assert normalized_to_pixel(0, 0, 240, 320) == (0.0, 0.0)
    assert normalized_to_pixel(1000, 1000, 240, 320) == (320.0, 240.0)
    u, v = normalized_to_pixel(250, 750, 480, 640)  # y -> v (row), x -> u (column)
    assert (u, v) == (480.0, 120.0)
    y, x = pixel_to_normalized(u, v, 480, 640)
    assert (y, x) == (250.0, 750.0)
    for bad in (-1, 1001, float("nan"), float("inf")):
        with pytest.raises(ValueError, match=r"0\.\.1000"):
            normalized_to_pixel(bad, 10, 240, 320)
        with pytest.raises(ValueError, match=r"0\.\.1000"):
            normalized_to_pixel(10, bad, 240, 320)
    with pytest.raises(ValueError, match="size"):
        normalized_to_pixel(10, 10, 0, 320)


def test_pixel_to_index_floors_and_clamps_the_far_edge() -> None:
    assert pixel_to_index(160.9, 120.2, 240, 320) == (120, 160)  # (row, col), round down
    assert pixel_to_index(0.0, 0.0, 240, 320) == (0, 0)
    assert pixel_to_index(320.0, 240.0, 240, 320) == (239, 319)  # normalized 1000 = last pixel
    with pytest.raises(ValueError, match="outside"):
        pixel_to_index(-0.1, 5.0, 240, 320)
    with pytest.raises(ValueError, match="outside"):
        pixel_to_index(320.5, 5.0, 240, 320)
    with pytest.raises(ValueError, match="finite"):
        pixel_to_index(float("nan"), 5.0, 240, 320)


# ----------------------------------------------------------------------------------- entity map
def test_entity_map_names_every_geom(mj: Any, model: Any) -> None:
    emap = build_geom_entity_map(model)
    expected = {
        "floor": "floor",
        "table_top": "table_top",
        "mount_geom": "robot",
        "link1_geom": "robot",
        "hand_geom": "robot",
        "object_box_geom": "object_box",
        "bin_floor": "bin",
        "bin_wall": "bin",
        "obs1": "obstacle_1",
        "dis2": "distractor_2",
        "stack0": "stack_base_0",
        "shelf_geom": "shelf_board",
        "rig_geom": "robot",  # a jointed tree that matches no entity rule is the robot rule
    }
    got = {str(model.geom(g).name): emap.entity_of_geom(g) for g in range(int(model.ngeom))}
    assert got == expected
    assert set(emap.entity_names) == set(expected.values())
    assert len(set(emap.entity_names)) == len(emap.entity_names)
    assert sorted(emap.geoms_of("bin")) == sorted(
        [int(model.geom("bin_floor").id), int(model.geom("bin_wall").id)]
    )
    assert emap.geoms_of("nothing").size == 0


def test_entity_map_segmentation_lookup(mj: Any, model: Any) -> None:
    emap = build_geom_entity_map(model)
    obj = int(model.geom("object_box_geom").id)
    flo = int(model.geom("floor").id)
    seg = np.array([[obj, flo, -1], [-2, obj, int(model.ngeom) + 5]], dtype=np.int32)
    idx = emap.entity_index_image(seg)
    assert idx.shape == seg.shape and idx.dtype == np.int32
    names = emap.entity_names
    assert names[int(idx[0, 0])] == "object_box" and names[int(idx[0, 1])] == "floor"
    assert int(idx[0, 2]) == -1 and int(idx[1, 0]) == -1  # background / non-geom object
    assert int(idx[1, 2]) == -1  # an id outside the model is "no entity", never an IndexError
    mask = emap.entity_mask(seg, "object_box")
    assert mask.tolist() == [[True, False, False], [False, True, False]]


def test_entity_map_custom_patterns(mj: Any, model: Any) -> None:
    emap = build_geom_entity_map(model, environment_body_patterns=("bin",))
    assert emap.entity_of_geom(int(model.geom("obs1").id)) == "obs1"  # no longer an entity body


def test_default_body_patterns_match_the_annotator_config() -> None:
    """The defaults duplicated from ``annotator.yaml`` (sim cannot import pipeline) stay equal."""
    from robosearch.sim.camera import DEFAULT_ENVIRONMENT_BODY_PATTERNS, DEFAULT_OBJECT_BODY_PREFIX

    raw = yaml.safe_load((repo_root() / "configs" / "pipeline" / "annotator.yaml").read_text())
    assert isinstance(raw, dict)
    found: dict[str, Any] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():  # pyright: ignore[reportUnknownVariableType]
                if key in ("environment_body_patterns", "object_body_prefix"):
                    found[str(key)] = value  # pyright: ignore[reportUnknownArgumentType]
                walk(value)

    walk(raw)
    assert tuple(found["environment_body_patterns"]) == DEFAULT_ENVIRONMENT_BODY_PATTERNS
    assert found["object_body_prefix"] == DEFAULT_OBJECT_BODY_PREFIX


# ---------------------------------------------------------------------------------- contacts
@pytest.fixture(scope="module")
def contact_model(mj: Any) -> Any:
    return mj.MjModel.from_xml_string(CONTACT_SCENE)


def _classification(model: Any) -> GeomClassification:
    cls = np.full(int(model.ngeom), CLS_OTHER, dtype=np.int64)
    cls[int(model.geom("table_top").id)] = CLS_TABLE
    cls[int(model.geom("finger_geom").id)] = CLS_FINGER
    cls[int(model.geom("object_geom").id)] = CLS_TARGET
    cls[int(model.geom("other_geom").id)] = CLS_OTHER_OBJECT
    nbody = int(model.nbody)
    return GeomClassification(
        geom_class=cls,
        geom_body=np.asarray(model.geom_bodyid, dtype=np.int64),
        adjacent=np.zeros((nbody, nbody), dtype=np.bool_),
        unexpected=unexpected_pair_table(),
    )


def test_contact_points_report_gripper_target_contacts_only(mj: Any, contact_model: Any) -> None:
    data = mj.MjData(contact_model)
    mj.mj_forward(contact_model, data)  # finger box overlaps the object box by 2 cm
    cls = _classification(contact_model)
    contacts = contact_points(contact_model, data, cls)
    assert contacts.n == 4  # box-box: four corner contacts, finger-object only (not "other")
    finger = int(contact_model.geom("finger_geom").id)
    target = int(contact_model.geom("object_geom").id)
    assert contacts.geom_pairs.tolist() == [[finger, target]] * 4  # (gripper geom, target geom)
    np.testing.assert_allclose(contacts.world_xyz[:, 2], 0.54, atol=1e-6)  # mid-overlap plane
    np.testing.assert_allclose(contacts.mean_world_xyz(), [0.0, 0.0, 0.54], atol=1e-6)
    data.contact.pos[:] = 77.0  # invariant 3: the result does not alias mjData
    assert float(contacts.world_xyz[0, 2]) == pytest.approx(0.54, abs=1e-6)


def test_contact_points_skip_excluded_contacts(mj: Any, contact_model: Any) -> None:
    """``contact.exclude != 0`` is not an active contact (the definition of ``sim.canonical``)."""
    data = mj.MjData(contact_model)
    mj.mj_forward(contact_model, data)
    cls = _classification(contact_model)
    assert contact_points(contact_model, data, cls).n == 4
    finger = int(contact_model.geom("finger_geom").id)
    target = int(contact_model.geom("object_geom").id)
    pairs = [
        i
        for i in range(int(data.ncon))
        if {int(data.contact.geom1[i]), int(data.contact.geom2[i])} == {finger, target}
    ]
    assert len(pairs) == 4
    data.contact.exclude[pairs[1]] = 1  # synthetic: two of the four corner contacts are excluded
    data.contact.exclude[pairs[3]] = 2
    partial = contact_points(contact_model, data, cls)
    assert partial.n == 2 and partial.geom_pairs.shape == (2, 2) and partial.dist_m.shape == (2,)
    data.contact.exclude[:] = 1
    none = contact_points(contact_model, data, cls)
    assert none.n == 0 and bool(np.isnan(none.mean_world_xyz()).all())


def test_contact_points_at_step_restores_the_stored_state(mj: Any, contact_model: Any) -> None:
    data = mj.MjData(contact_model)
    nq = int(contact_model.nq)
    qpos = np.tile(np.array(data.qpos, dtype=np.float64), (2, 1))
    finger_adr = int(contact_model.joint("finger_free").qposadr[0])
    qpos[1, finger_adr + 2] = 0.9  # step 1: the finger is far away from the object
    assert qpos.shape[1] == nq
    state = TelemetryState.from_arrays(
        np.array([0.0, 0.002]),
        qpos=qpos,
        qvel=np.zeros((2, contact_model.nv)),
        ctrl=np.zeros((2, 0)),
        act=np.zeros((2, 0)),
        timestep_sec=0.002,
    )
    cls = _classification(contact_model)
    hit = contact_points_at_step(contact_model, data, state, 0, cls)
    miss = contact_points_at_step(contact_model, data, state, 1, cls)
    assert hit.n == 4 and float(data.time) == 0.002  # the last restored step's stored time
    assert miss.n == 0
    assert miss.world_xyz.shape == (0, 3) and miss.geom_pairs.shape == (0, 2)
    assert bool(np.isnan(miss.mean_world_xyz()).all())  # no contact: NaN, not 0
    np.testing.assert_allclose(hit.mean_world_xyz(), [0.0, 0.0, 0.54], atol=1e-6)
