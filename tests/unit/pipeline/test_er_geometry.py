"""ER-Sim-Bench geometry (ADR-0023 D-2, D-3): masks, boxes, hits, matching, lift, trajectories.

Pure functions on tiny synthetic arrays; no lake, no MuJoCo model, no renderer.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline._er import (
    GtConfig,
    PixelBox,
    ReturnedBox,
    TruthBox,
    assign_by_iou,
    box_iou,
    box_to_pixel,
    check_trajectory_2d,
    dilate_mask,
    distance_to_mask,
    entity_kind,
    label_family,
    lift_pixel,
    load_gt_config,
    mask_box,
    match_boxes,
    normalized_to_pixel,
    observe_entities,
    pixel_to_normalized,
    point_hit,
    project_point,
    scaled_hit_dilation_px,
    scaled_min_visible_px,
)
from robosearch.schemas.er import ERBox
from robosearch.sim.camera import CameraIntrinsics, CameraPose, CameraView

pytestmark = pytest.mark.unit

BoolArr = NDArray[np.bool_]


@pytest.fixture(scope="module")
def cfg() -> GtConfig:
    return load_gt_config()


def _mask(h: int, w: int, *rects: tuple[int, int, int, int]) -> BoolArr:
    """Boolean mask with rectangles ``(row0, row1, col0, col1)`` (half-open) set."""
    out = np.zeros((h, w), dtype=np.bool_)
    for r0, r1, c0, c1 in rects:
        out[r0:r1, c0:c1] = True
    return out


# ------------------------------------------------------------------------------- scaling rules
def test_min_visible_px_scales_by_area(cfg: GtConfig) -> None:
    assert scaled_min_visible_px(cfg.geometry, 320, 240) == 30
    assert scaled_min_visible_px(cfg.geometry, 640, 480) == 120
    assert scaled_min_visible_px(cfg.geometry, 160, 120) == 8  # ceil(7.5)
    assert scaled_min_visible_px(cfg.geometry, 2, 2) == 1  # never below one pixel


def test_hit_dilation_scales_by_width(cfg: GtConfig) -> None:
    assert scaled_hit_dilation_px(cfg.geometry, 320) == pytest.approx(2.0)
    assert scaled_hit_dilation_px(cfg.geometry, 640) == pytest.approx(4.0)
    assert scaled_hit_dilation_px(cfg.geometry, 160) == pytest.approx(1.0)


def test_scaling_rejects_non_positive_size(cfg: GtConfig) -> None:
    with pytest.raises(ValueError, match="size"):
        scaled_min_visible_px(cfg.geometry, 0, 240)
    with pytest.raises(ValueError, match="width"):
        scaled_hit_dilation_px(cfg.geometry, -1)


# --------------------------------------------------------------- 0..1000 <-> pixel (sim.camera)
def test_normalized_pixel_roundtrip() -> None:
    assert normalized_to_pixel(500.0, 500.0, 240, 320) == (160.0, 120.0)
    assert normalized_to_pixel(0.0, 1000.0, 240, 320) == (320.0, 0.0)
    y, x = pixel_to_normalized(80.0, 60.0, 240, 320)
    assert (y, x) == pytest.approx((250.0, 250.0))
    with pytest.raises(ValueError):
        normalized_to_pixel(1001.0, 0.0, 240, 320)


def test_box_to_pixel_uses_the_er_axes() -> None:
    box = ERBox(y=100, x=200, y2=300, x2=400, label="cube")
    pix = box_to_pixel(box, width=320, height=240)
    assert (pix.u0, pix.v0, pix.u1, pix.v1) == pytest.approx((64.0, 24.0, 128.0, 72.0))


# ------------------------------------------------------------------------------- mask boxes
def test_mask_box_is_tight_and_continuous() -> None:
    m = _mask(10, 20, (2, 5, 3, 9))
    box = mask_box(m)
    assert box == PixelBox(u0=3.0, v0=2.0, u1=9.0, v1=5.0)
    assert box is not None and box.area == pytest.approx(18.0)
    one = mask_box(_mask(4, 4, (1, 2, 2, 3)))
    assert one == PixelBox(u0=2.0, v0=1.0, u1=3.0, v1=2.0)


def test_mask_box_empty_is_none() -> None:
    assert mask_box(np.zeros((5, 5), dtype=np.bool_)) is None
    assert mask_box(np.zeros((0, 0), dtype=np.bool_)) is None


def test_box_iou_cases() -> None:
    a = PixelBox(0.0, 0.0, 10.0, 10.0)
    assert box_iou(a, a) == pytest.approx(1.0)
    assert box_iou(a, PixelBox(5.0, 0.0, 15.0, 10.0)) == pytest.approx(1.0 / 3.0)
    assert box_iou(a, PixelBox(20.0, 20.0, 30.0, 30.0)) == 0.0
    # zero-area boxes are legal ER output: IoU 0, never a division by zero
    zero = PixelBox(5.0, 5.0, 5.0, 8.0)
    assert box_iou(zero, a) == 0.0
    assert box_iou(zero, zero) == 0.0


# --------------------------------------------------------------------------- entity kinds
@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("object_cylinder", "object"),
        ("distractor_3", "distractor"),
        ("obstacle_1", "obstacle"),
        ("stack_base_2", "stack_base"),
        ("bin", "bin"),
        ("shelf_board", "shelf_board"),
        ("table_top", "table_top"),
        ("robot", "robot"),
        ("floor", "floor"),
        ("geom_17", "other"),
        ("distractor_x", "other"),
    ],
)
def test_entity_kind(name: str, kind: str) -> None:
    assert entity_kind(name) == kind


# ---------------------------------------------------------------------- label families
@pytest.mark.parametrize(
    ("label", "family"),
    [
        ("red cube", "box"),
        ("Blue Cylinders", "cylinder"),
        ("the ball", "sphere"),
        ("a pill", "capsule"),
        ("egg-shaped thing", "ellipsoid"),
        ("tote", "bin"),
        ("shelf board", "shelf"),
        ("Pillar", "obstacle"),
        ("table", "table"),
        ("robot arm", "robot"),
        ("cardboard box", "box"),  # tokens: cardboard, box
        ("boxes", "box"),  # plural
        ("unicorn", None),
        ("", None),
    ],
)
def test_label_family(cfg: GtConfig, label: str, family: str | None) -> None:
    assert label_family(label, cfg.geometry) == family


def test_label_family_first_match_wins(cfg: GtConfig) -> None:
    # "box" precedes "bin" in the family order, "bin" precedes "shelf"
    assert label_family("bin box", cfg.geometry) == "box"
    assert label_family("tray rack", cfg.geometry) == "bin"


# ---------------------------------------------------------------------- entity observations
def test_observe_entities_masks_boxes_visibility() -> None:
    image = np.full((12, 20), -1, dtype=np.int32)
    image[2:6, 3:9] = 0  # 24 px, object
    image[8:10, 10:12] = 1  # 4 px, distractor (below the threshold)
    image[0:3, 15:20] = 2  # 15 px, table
    names = ("object_box", "distractor_1", "table_top", "robot")  # robot never appears
    obs = observe_entities(
        image, names, min_visible_px=5, family_of=lambda n: "box" if n.startswith("obj") else None
    )
    by = {o.name: o for o in obs}
    assert [o.name for o in obs] == list(names)
    assert by["object_box"].n_px == 24 and by["object_box"].visible
    assert by["object_box"].box == PixelBox(3.0, 2.0, 9.0, 6.0)
    assert by["object_box"].family == "box" and by["object_box"].kind == "object"
    assert by["distractor_1"].n_px == 4 and not by["distractor_1"].visible
    assert by["distractor_1"].box == PixelBox(10.0, 8.0, 12.0, 10.0)  # box kept, not visible
    assert by["table_top"].n_px == 15 and by["table_top"].visible
    assert by["robot"].n_px == 0 and by["robot"].box is None and not by["robot"].visible
    assert not by["robot"].mask.any()
    assert by["object_box"].mask.shape == (12, 20) and by["object_box"].mask.dtype == np.bool_


def test_observe_entities_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="2-D"):
        observe_entities(np.zeros((3,), dtype=np.int32), ("a",), min_visible_px=1, family_of=str)
    with pytest.raises(ValueError, match="min_visible_px"):
        observe_entities(
            np.zeros((3, 3), dtype=np.int32), ("a",), min_visible_px=0, family_of=lambda _: None
        )


def test_observe_entities_ignores_ids_outside_the_names() -> None:
    image = np.array([[0, 1, 7, -1]], dtype=np.int32)  # 7 is not an entity index
    obs = observe_entities(image, ("a", "b"), min_visible_px=1, family_of=lambda _: None)
    assert [o.n_px for o in obs] == [1, 1]


# ------------------------------------------------------------------------------- point hit
def test_point_hit_inside_and_pixel_floor() -> None:
    m = _mask(12, 12, (5, 6, 5, 6))  # single pixel row 5, col 5
    assert point_hit(m, 5.5, 5.5, 0.0)
    assert point_hit(m, 5.99, 5.01, 0.0)  # pixel centre rounding down: still (5, 5)
    assert not point_hit(m, 6.0, 5.5, 0.0)  # column 6
    assert not point_hit(m, 5.5, 4.99, 0.0)  # row 4


def test_point_hit_dilation_edge_cases() -> None:
    m = _mask(12, 12, (5, 6, 5, 6))
    # pixel (row 5, col 7): distance 2 from the mask pixel: inside a disk of radius 2 (<=)
    assert point_hit(m, 7.5, 5.5, 2.0)
    # pixel (row 5, col 8): distance 3: outside
    assert not point_hit(m, 8.5, 5.5, 2.0)
    # pixel (row 6, col 7): distance sqrt(1 + 4) = 2.236 > 2: a disk, not a square
    assert not point_hit(m, 7.5, 6.5, 2.0)
    # pixel (row 6, col 6): distance sqrt(2) <= 2
    assert point_hit(m, 6.5, 6.5, 2.0)
    # a fractional radius works (hit_dilation scales with W / 320)
    assert point_hit(m, 7.5, 5.5, 2.0 + 1e-9)
    assert not point_hit(m, 7.5, 5.5, 1.99)


def test_point_hit_on_the_far_edge_maps_to_the_last_pixel() -> None:
    """P7-RV2f: a normalized coordinate of 1000 gives u == W (v == H); it is the last pixel."""
    from robosearch.pipeline._er.geometry import normalized_to_pixel

    # args are (y, x, height, width): x = 1000 is the right edge, y = 1000 the bottom row
    u_edge, v_mid = normalized_to_pixel(450, 1000, 240, 320)
    u_mid, v_edge = normalized_to_pixel(1000, 500, 240, 320)
    assert (u_edge, v_mid) == (320.0, 108.0) and (u_mid, v_edge) == (160.0, 240.0)
    right = _mask(240, 320, (100, 110, 316, 320))  # last columns
    bottom = _mask(240, 320, (236, 240, 150, 170))  # last rows
    assert point_hit(right, u_edge, v_mid, 0.0)  # col 319 (was out of range)
    assert point_hit(bottom, u_mid, v_edge, 0.0)  # row 239
    # dilation works from the last pixel too
    far = _mask(240, 320, (100, 110, 317, 318))  # col 317: two columns left of the edge pixel
    assert not point_hit(far, u_edge, v_mid, 1.0)
    assert point_hit(far, u_edge, v_mid, 2.0)
    low = _mask(240, 320, (233, 234, 150, 170))  # row 233: six rows above the edge pixel
    assert point_hit(low, u_mid, v_edge, 6.0) and not point_hit(low, u_mid, v_edge, 5.0)
    # only the exact edge is mapped: beyond it, still outside the image
    assert not point_hit(right, 320.5, v_mid, 2.0)
    assert not point_hit(bottom, u_mid, 240.5, 2.0)
    # the nearest-mask distance follows the same rule
    assert distance_to_mask(right, u_edge, v_mid) == 0.0


def test_point_hit_guards() -> None:
    empty = np.zeros((6, 6), dtype=np.bool_)
    assert not point_hit(empty, 3.0, 3.0, 5.0)  # empty mask never hits
    m = _mask(6, 6, (0, 1, 0, 1))
    assert not point_hit(m, -0.5, 0.5, 2.0)  # outside the image
    assert not point_hit(m, 6.0, 3.0, 2.0)  # u == W is outside (pixel indices are floor(u))
    assert not point_hit(m, math.nan, 3.0, 2.0)
    # a point just outside the image can still be near a mask pixel at the border: not a hit
    assert not point_hit(m, -1.0, 0.5, 2.0)


def test_distance_to_mask() -> None:
    m = _mask(10, 10, (4, 6, 4, 6))
    assert distance_to_mask(m, 4.5, 4.5) == 0.0
    assert distance_to_mask(m, 8.5, 4.5) == pytest.approx(3.0)  # col 8 vs col 5
    assert distance_to_mask(np.zeros((4, 4), dtype=np.bool_), 1.0, 1.0) is None
    assert distance_to_mask(m, math.nan, 1.0) is None


def test_dilate_mask_disk() -> None:
    m = _mask(9, 9, (4, 5, 4, 5))
    d = dilate_mask(m, 2.0)
    assert d[4, 6] and d[2, 4] and d[5, 5] and not d[6, 6] and not d[2, 2]
    assert int(d.sum()) == 13  # discrete disk of radius 2
    assert np.array_equal(dilate_mask(m, 0.0), m)


# ----------------------------------------------------------------- Hungarian box matching
def test_assign_by_iou_beats_greedy() -> None:
    # r0 prefers t0 (0.9) but the best total sends r0 -> t1 (0.6) and r1 -> t0 (0.55)
    iou = np.array([[0.9, 0.6], [0.55, 0.0]])
    pairs = assign_by_iou(iou, 0.5)
    assert sorted((r, t) for r, t, _ in pairs) == [(0, 1), (1, 0)]


def test_assign_by_iou_threshold_and_shapes() -> None:
    assert assign_by_iou(np.zeros((0, 3)), 0.5) == []
    assert assign_by_iou(np.zeros((2, 0)), 0.5) == []
    low = np.array([[0.49]])
    assert assign_by_iou(low, 0.5) == []
    assert assign_by_iou(np.array([[0.5]]), 0.5) == [(0, 0, 0.5)]  # >= threshold counts
    wide = np.array([[0.8, 0.0, 0.0], [0.0, 0.7, 0.0]])  # more truth than returned
    assert len(assign_by_iou(wide, 0.5)) == 2


def _tb(u0: float, v0: float, u1: float, v1: float, family: str | None, name: str) -> TruthBox:
    return TruthBox(box=PixelBox(u0, v0, u1, v1), family=family, name=name)


def _rb(u0: float, v0: float, u1: float, v1: float, label: str) -> ReturnedBox:
    return ReturnedBox(box=PixelBox(u0, v0, u1, v1), label=label)


def test_match_boxes_perfect_and_metrics(cfg: GtConfig) -> None:
    truth = [_tb(0, 0, 10, 10, "box", "object_box"), _tb(20, 20, 40, 40, "bin", "bin")]
    returned = [_rb(0, 0, 10, 10, "red cube"), _rb(20, 20, 40, 30, "container")]
    res = match_boxes(returned, truth, cfg.geometry)
    assert res.matched == 2 and res.n_returned == 2 and res.n_truth == 2
    assert res.precision == 1.0 and res.recall == 1.0
    assert res.mean_iou == pytest.approx((1.0 + 0.5) / 2)
    assert {(p.returned, p.truth) for p in res.pairs} == {(0, 0), (1, 1)}


def test_match_boxes_duplicates_count_once(cfg: GtConfig) -> None:
    truth = [_tb(0, 0, 10, 10, "box", "object_box")]
    returned = [_rb(0, 0, 10, 10, "cube"), _rb(0, 0, 10, 10, "box")]
    res = match_boxes(returned, truth, cfg.geometry)
    assert res.matched == 1
    assert res.precision == pytest.approx(0.5)
    assert res.recall == 1.0


def test_match_boxes_label_family_must_agree(cfg: GtConfig) -> None:
    truth = [_tb(0, 0, 10, 10, "cylinder", "object_cylinder")]
    res = match_boxes([_rb(0, 0, 10, 10, "cube")], truth, cfg.geometry)  # perfect IoU, wrong family
    assert res.matched == 0 and res.precision == 0.0 and res.recall == 0.0
    assert res.mean_iou is None
    unknown = match_boxes([_rb(0, 0, 10, 10, "unicorn")], truth, cfg.geometry)
    assert unknown.matched == 0
    no_family_truth = [_tb(0, 0, 10, 10, None, "geom_9")]
    assert match_boxes([_rb(0, 0, 10, 10, "cube")], no_family_truth, cfg.geometry).matched == 0


def test_match_boxes_iou_threshold(cfg: GtConfig) -> None:
    truth = [_tb(0, 0, 10, 10, "box", "object_box")]
    below = match_boxes([_rb(0, 0, 10, 4.9, "box")], truth, cfg.geometry)  # IoU 0.49
    assert below.matched == 0
    exact = match_boxes([_rb(0, 0, 10, 5.0, "box")], truth, cfg.geometry)  # IoU 0.5
    assert exact.matched == 1


def test_match_boxes_empty_sides_are_undefined_not_nan(cfg: GtConfig) -> None:
    truth = [_tb(0, 0, 10, 10, "box", "object_box")]
    none_returned = match_boxes([], truth, cfg.geometry)
    assert none_returned.precision is None and none_returned.recall == 0.0
    none_truth = match_boxes([_rb(0, 0, 5, 5, "box")], [], cfg.geometry)
    assert none_truth.precision == 0.0 and none_truth.recall is None
    both = match_boxes([], [], cfg.geometry)
    assert both.precision is None and both.recall is None and both.mean_iou is None


# ------------------------------------------------------------------------- 3D lift / project
def _view(width: int = 320, height: int = 240) -> CameraView:
    # identity rotation: the camera looks along world -z from z = 1 m
    pose = CameraPose(position=np.array([0.0, 0.0, 1.0]), rotation=np.eye(3))
    return CameraView(
        "third_person_cam", CameraIntrinsics.from_fovy(45.0, width=width, height=height), pose
    )


def test_lift_pixel_roundtrips_a_projected_point() -> None:
    view = _view()
    world = np.array([0.12, -0.05, 0.30])
    u, v, d = view.project(world)
    depth = np.zeros((240, 320), dtype=np.uint16)
    depth[int(v), int(u)] = round(float(d) * 1000.0)
    lifted = lift_pixel(depth, float(u), float(v), view)
    assert lifted.shape == (3,)
    assert np.allclose(lifted, world, atol=2e-3)  # depth is stored in whole millimetres


@pytest.mark.parametrize("stored", [0, 65535])
def test_lift_pixel_no_measurement_is_nan(stored: int) -> None:
    depth = np.full((240, 320), stored, dtype=np.uint16)
    assert np.isnan(lift_pixel(depth, 100.5, 100.5, _view())).all()


def test_lift_pixel_outside_image_is_nan() -> None:
    depth = np.full((240, 320), 1000, dtype=np.uint16)
    assert np.isnan(lift_pixel(depth, -1.0, 10.0, _view())).all()
    assert np.isnan(lift_pixel(depth, 10.0, 240.0, _view())).all()
    assert np.isnan(lift_pixel(depth, math.nan, 10.0, _view())).all()


def test_project_point_in_front_behind_and_outside() -> None:
    view = _view()
    px = project_point(np.array([0.0, 0.0, 0.0]), view)
    assert px is not None
    assert px.u == pytest.approx(160.0) and px.v == pytest.approx(120.0) and px.in_image
    behind = project_point(np.array([0.0, 0.0, 2.0]), view)  # above the camera, behind it
    assert behind is None
    far = project_point(np.array([5.0, 0.0, 0.0]), view)
    assert far is not None and not far.in_image
    assert project_point(np.array([math.nan, 0.0, 0.0]), view) is None


# ---------------------------------------------------------------------------- trajectory 2D
def _traj(
    points: list[tuple[float, float]],
    start: BoolArr,
    end: BoolArr | None,
    block: BoolArr,
    cfg: GtConfig,
    dilation: float = 2.0,
):
    return check_trajectory_2d(
        np.asarray(points, dtype=np.float64),
        start_mask=start,
        end_mask=end,
        blocker_mask=block,
        dilation_px=dilation,
        sample_px=cfg.geometry.trajectory_sample_px,
    )


def test_trajectory_valid_case(cfg: GtConfig) -> None:
    start = _mask(30, 60, (10, 14, 5, 9))
    region = _mask(30, 60, (10, 20, 45, 58))
    block = _mask(30, 60, (0, 4, 25, 30))
    res = _traj([(7.0, 12.0), (30.0, 12.0), (50.0, 14.0)], start, region, block, cfg)
    assert res.start_on_object and res.end_in_region is True and res.clear_of_obstacles
    assert res.valid


def test_trajectory_start_off_object(cfg: GtConfig) -> None:
    start = _mask(30, 60, (10, 14, 5, 9))
    region = _mask(30, 60, (10, 20, 45, 58))
    block = np.zeros((30, 60), dtype=np.bool_)
    res = _traj([(20.0, 12.0), (50.0, 14.0)], start, region, block, cfg)
    assert not res.start_on_object and res.end_in_region is True and not res.valid
    near = _traj([(10.5, 12.0), (50.0, 14.0)], start, region, block, cfg)  # 2 px right of the mask
    assert near.start_on_object  # inside the 2 px dilation


def test_trajectory_end_outside_region(cfg: GtConfig) -> None:
    start = _mask(30, 60, (10, 14, 5, 9))
    region = _mask(30, 60, (10, 20, 45, 58))
    block = np.zeros((30, 60), dtype=np.bool_)
    res = _traj([(7.0, 12.0), (30.0, 12.0)], start, region, block, cfg)
    assert res.end_in_region is False and not res.valid


def test_trajectory_crossing_an_obstacle(cfg: GtConfig) -> None:
    start = _mask(30, 60, (10, 14, 5, 9))
    region = _mask(30, 60, (10, 20, 45, 58))
    wall = _mask(30, 60, (0, 30, 25, 28))  # 3 px thick wall across the whole height
    res = _traj([(7.0, 12.0), (50.0, 14.0)], start, region, wall, cfg)
    assert res.start_on_object and res.end_in_region is True
    assert not res.clear_of_obstacles and not res.valid


def test_trajectory_diagonal_segment_hits_a_thin_wall(cfg: GtConfig) -> None:
    start = _mask(40, 40, (0, 4, 0, 4))
    wall = _mask(40, 40, (0, 40, 19, 22))
    res = _traj([(2.0, 2.0), (38.0, 38.0)], start, None, wall, cfg)
    assert not res.clear_of_obstacles


def test_trajectory_without_end_region_has_no_end_test(cfg: GtConfig) -> None:
    start = _mask(30, 60, (10, 14, 5, 9))
    block = np.zeros((30, 60), dtype=np.bool_)
    res = _traj([(7.0, 12.0), (30.0, 25.0)], start, None, block, cfg)
    assert res.end_in_region is None and res.valid  # cluttered_pick: lift it, no end target


def test_trajectory_degenerate_inputs(cfg: GtConfig) -> None:
    start = _mask(30, 60, (10, 14, 5, 9))
    block = np.zeros((30, 60), dtype=np.bool_)
    empty = check_trajectory_2d(
        np.zeros((0, 2)),
        start_mask=start,
        end_mask=None,
        blocker_mask=block,
        dilation_px=2.0,
        sample_px=1.0,
    )
    assert not empty.valid and not empty.start_on_object and not empty.clear_of_obstacles
    one = _traj([(7.0, 12.0)], start, None, block, cfg)  # a single waypoint
    assert one.start_on_object and one.valid
    nan = _traj([(math.nan, 12.0), (30.0, 12.0)], start, None, block, cfg)
    assert not nan.valid
    no_target = _traj(
        [(7.0, 12.0), (9.0, 12.0)], np.zeros((30, 60), dtype=np.bool_), None, block, cfg
    )
    assert not no_target.start_on_object and not no_target.valid
