"""Pass 0 worker side: the t = 0 frame of a slot that has not been simulated yet (A-22).

L2 (``sim``). MuJoCo only through :func:`robosearch.sim.import_mujoco`; the ``Renderer`` lives in a
``with`` block (invariant 10) and :func:`render_slot` runs on the main thread of a spawned worker
(ADR-0007; never the caller, never a thread). The module itself opens no GL context at import.

For a slot of a corpus config the scene is built from the sampled parameters exactly as Pass 1
builds it (:func:`~robosearch.sim._pass1.episode.compile_job_scene`), the initial state is the home
keyframe of the descriptor (the state Pass 1 stores as row 0), ``mj_forward`` runs before the
render (invariant 5), and the frame is written as an ``er-keyframes-v1`` set at
``episodes/<id>/er_frames/<camera>_<W>x<H>/`` with ``frame_timestamps_sec = [0.0]`` and
``step_index = [0]``, plus the scene facts (:mod:`robosearch.sim._pass0.facts`).

Equality with the later Pass 2 ``render_t0`` of the same episode. The renderer, the encodings and
the helper functions are those of :mod:`robosearch.sim._pass2.keyframes` (same segmentation ids,
same depth millimetres, same PNG bytes), the model is compiled from the same text and the state is
rounded through ``float32`` first, because Pass 1 stores ``qpos``, ``qvel``, ``ctrl``, ``act`` and
the mocap arrays as ``float32`` and a replay restores them from there. The scripted episode and
the ER-planned episode of a slot start from the same state (the plan acts only after t = 0), so
their t = 0 frames agree; the evaluator compares them byte for byte.

Deterministic: the same slot, config and platform give the same bytes (no clock, no RNG).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.uri import uri_from_local_path
from robosearch.sim import import_mujoco
from robosearch.sim._pass0.facts import (
    FACTS_FILE,
    SET_SLOT_KEY_FIELD,
    CameraFact,
    EntityFact,
    PlaceFact,
    SceneFacts,
)
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim._pass1.episode import EpisodeJob, JobScene, compile_job_scene
from robosearch.sim._pass2.keyframes import (  # pyright: ignore[reportPrivateUsage]
    DEPTH_STORE,
    FORMAT,
    META_FILE,
    SEG_STORE,
    TIMESTAMPS_FILE,
    _depth_mm,  # pyright: ignore[reportPrivateUsage]
    _flush,  # pyright: ignore[reportPrivateUsage]
    _json_bytes,  # pyright: ignore[reportPrivateUsage]
    _rgb_name,  # pyright: ignore[reportPrivateUsage]
    _scratch_cwd,  # pyright: ignore[reportPrivateUsage]
    _segmentation_ids,  # pyright: ignore[reportPrivateUsage]
    encode_png_rgb8,
    er_frames_uri,
)
from robosearch.sim.camera import build_geom_entity_map, camera_intrinsics, camera_pose
from robosearch.sim.mjcf_builder import load_model
from robosearch.sim.pass2_render import SEG_BACKGROUND, SEG_OTHER_OBJECT
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import join, publish_tree, write_bytes
from robosearch.storage.video_io import DepthWriter, SegWriter
from robosearch.storage.zarr_store import sweep_temp_entries

__all__ = ["PreparedSlot", "prepare_slot", "render_slot"]

I32 = NDArray[np.int32]
U16 = NDArray[np.uint16]


@dataclass
class PreparedSlot:
    """A compiled, reset and forwarded slot: the model and data to render, and its facts."""

    model: Any
    data: Any
    facts: SceneFacts
    xml_text: str


def _float32_roundtrip(data: Any, model: Any) -> None:
    """Round the stored state fields through ``float32`` (what Pass 1 stores and a replay reads)."""
    data.qpos[:] = np.asarray(data.qpos, dtype=np.float32)
    data.qvel[:] = np.asarray(data.qvel, dtype=np.float32)
    if int(model.nu):
        data.ctrl[:] = np.asarray(data.ctrl, dtype=np.float32)
    if int(model.na):
        data.act[:] = np.asarray(data.act, dtype=np.float32)
    if int(model.nmocap):
        data.mocap_pos[:] = np.asarray(data.mocap_pos, dtype=np.float32)
        data.mocap_quat[:] = np.asarray(data.mocap_quat, dtype=np.float32)


def _entities(scene: JobScene, model: Any, data: Any) -> tuple[EntityFact, ...]:
    shape = scene.controller_params.target_object
    body = scene.desc.objects[shape].body
    pos = np.asarray(data.xpos[int(model.body(body).id)], dtype=np.float64)
    layout = None if scene.scenario is None else scene.scenario.layout
    size = None if layout is None else tuple(float(v) for v in layout.target.size_m)
    out = [
        EntityFact(
            name=body,
            kind="target",
            shape=shape,
            pos_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            size_m=size,
        )
    ]
    if layout is not None:
        for part in layout.parts:
            out.append(
                EntityFact(
                    name=part.name,
                    kind=part.kind,
                    shape=part.shape,
                    pos_m=(float(part.pos_m[0]), float(part.pos_m[1]), float(part.pos_m[2])),
                    size_m=tuple(float(v) for v in part.size_m),
                    yaw_rad=float(part.yaw_rad),
                )
            )
    return tuple(out)


def _place(scene: JobScene) -> PlaceFact:
    if scene.scenario is None:
        return PlaceFact(target="table")
    layout = scene.scenario.layout
    xy = layout.place_xy_m
    return PlaceFact(
        target=str(layout.place_target),
        xy_m=None if xy is None else (float(xy[0]), float(xy[1])),
        height_m=None if layout.place_height_m is None else float(layout.place_height_m),
    )


def prepare_slot(
    job: EpisodeJob,
    config: Pass1Config,
    *,
    camera: str,
    width: int,
    height: int,
    slot_key: str,
    menagerie_root: Path | None = None,
) -> PreparedSlot:
    """Build the scene of ``job``, set the initial state, ``mj_forward``, collect the facts.

    No renderer and no GL context: safe in any process (unit tests use it). The model is compiled
    from the text that Pass 1 stores as ``model.xml`` (same as Pass 2 replays).

    Raises:
        ValueError: invalid sampled parameters, unknown camera.
        LayoutError: a scenario row that admits no layout.
    """
    mj: Any = import_mujoco()
    scene = compile_job_scene(job, config)
    xml_text = scene.built.xml_text
    model: Any = load_model(xml_text, menagerie_root)
    if int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera)) < 0:
        raise ValueError(f"slot {job.episode_id}: camera {camera!r} is not defined in the scene")
    glob = model.vis.global_
    glob.offwidth = max(int(glob.offwidth), width)
    glob.offheight = max(int(glob.offheight), height)
    data: Any = mj.MjData(model)
    key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, scene.desc.home_keyframe))
    if key >= 0:
        mj.mj_resetDataKeyframe(model, data, key)
    else:
        mj.mj_resetData(model, data)
    _float32_roundtrip(data, model)
    data.time = 0.0
    mj.mj_forward(model, data)  # invariant 5

    intr = camera_intrinsics(model, camera, width=width, height=height)
    pose = camera_pose(model, data, camera)
    entity_map = build_geom_entity_map(model)
    geom_ids = {
        name: [int(g) for g in entity_map.geoms_of(name)] for name in entity_map.entity_names
    }
    facts = SceneFacts(
        episode_id=job.episode_id,
        slot_index=job.index,
        seed=job.seed,
        slot_key_sha256=slot_key,
        robot_model=str(job.params["robot_model"]),
        task_type=str(job.params["task_type"]),
        target_shape=scene.controller_params.target_object,
        mjcf_sha256=scene.built.mjcf_sha256,
        camera=CameraFact(
            name=camera,
            width=width,
            height=height,
            fovy_deg=float(intr.fovy_deg),
            position_m=(
                float(pose.position[0]),
                float(pose.position[1]),
                float(pose.position[2]),
            ),
            rotation_world_from_camera=tuple(float(v) for v in pose.rotation.reshape(9)),
        ),
        table_top_z_m=float(scene.desc.table_top_z_m),
        place=_place(scene),
        entities=_entities(scene, model, data),
        entity_geom_ids=geom_ids,
    )
    return PreparedSlot(model=model, data=data, facts=facts, xml_text=xml_text)


def render_slot(
    job: EpisodeJob,
    config: Pass1Config,
    lake_paths: LakePaths,
    *,
    camera: str,
    width: int,
    height: int,
    slot_key: str,
    menagerie_root: Path | None = None,
    mujoco_module: Any | None = None,
) -> str:
    """Render the t = 0 frame of ``job`` and publish the keyframe set and the scene facts.

    Returns the URI of the published set. Must run on the main thread of a render worker process.
    The set is published first (its ``meta.json`` is the commit marker and carries the slot key,
    so the key and the frame are one atomic publish) and the facts last, so a worker killed between
    the two leaves a set whose key the facts do not repeat: the slot is not done and is rendered
    again. A slot is done exactly when the set, the facts and the current slot key agree
    (:func:`robosearch.sim.pass0.pass0_done`).
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("render_slot must run on the main thread of a render worker")
    mj: Any = import_mujoco() if mujoco_module is None else mujoco_module
    prepared = prepare_slot(
        job,
        config,
        camera=camera,
        width=width,
        height=height,
        slot_key=slot_key,
        menagerie_root=menagerie_root,
    )
    model, data = prepared.model, prepared.data
    far = float(model.vis.map.zfar) * float(model.stat.extent)
    geom_type = int(mj.mjtObj.mjOBJ_GEOM)
    uri = er_frames_uri(lake_paths, job.episode_id, camera, width, height)

    sweep_temp_entries(lake_paths.episode_dir(job.episode_id))  # leftovers of a killed worker
    with tempfile.TemporaryDirectory(prefix="robosearch-pass0-") as scratch:
        stage = Path(scratch) / "set"
        stage.mkdir()
        with ExitStack() as stack:
            seg_writer = stack.enter_context(
                SegWriter(uri_from_local_path(stage / SEG_STORE), height=height, width=width)
            )
            depth_writer = stack.enter_context(
                DepthWriter(uri_from_local_path(stage / DEPTH_STORE), height=height, width=width)
            )
            seg_buf: list[I32] = []
            depth_buf: list[U16] = []
            with _scratch_cwd(), mj.Renderer(model, height=height, width=width) as renderer:
                renderer.update_scene(data, camera=camera)
                rgb = renderer.render()
                renderer.enable_depth_rendering()
                depth = renderer.render()
                renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering()
                seg2 = renderer.render()
                renderer.disable_segmentation_rendering()
            ids = _segmentation_ids(np.asarray(cast("NDArray[np.int32]", seg2)), geom_type)
            (stage / _rgb_name(0)).write_bytes(
                encode_png_rgb8(np.ascontiguousarray(rgb, dtype=np.uint8))
            )
            depth_buf.append(_depth_mm(np.asarray(cast("NDArray[np.float32]", depth)), ids, far))
            seg_buf.append(ids)
            _flush(depth_writer, seg_writer, depth_buf, seg_buf)
        (stage / TIMESTAMPS_FILE).write_bytes(
            _json_bytes({"frame_timestamps_sec": [0.0], "step_index": [0]})
        )
        meta: dict[str, Any] = {
            "format": FORMAT,
            "episode_id": job.episode_id,
            "camera": camera,
            "width": width,
            "height": height,
            "n_frames": 1,
            SET_SLOT_KEY_FIELD: slot_key,
            "rgb": {"container": "png", "dtype": "uint8", "files": "rgb_<j:04d>.png"},
            "segmentation": {
                "store": SEG_STORE,
                "dtype": "int32",
                "background": SEG_BACKGROUND,
                "other_object": SEG_OTHER_OBJECT,
            },
            "depth": {"store": DEPTH_STORE, "dtype": "uint16", "unit": "mm", "background": 0},
            "model_xml_sha256": hashlib.sha256(prepared.xml_text.encode("utf-8")).hexdigest(),
            "mujoco_version": str(getattr(mj, "__version__", "unknown")),
            "gl_backend": os.environ.get("MUJOCO_GL", ""),
        }
        (stage / META_FILE).write_bytes(_json_bytes(meta))  # the commit marker
        publish_tree(stage, uri, commit_marker=META_FILE)
    # after the set: a kill before this line leaves old (or no) facts next to the new set, which
    # ``pass0_done`` reads as "not fresh" (the facts must repeat the set's slot key)
    write_bytes(
        join(lake_paths.er_frames_dir(job.episode_id), FACTS_FILE),
        prepared.facts.canonical_bytes(),
    )
    return uri


# ------------------------------------------------------------------------------- worker process
@dataclass(frozen=True)
class SlotShard:
    """Everything a spawned worker needs (picklable; no parent state is assumed)."""

    lake_root: str
    config: Pass1Config
    jobs: tuple[EpisodeJob, ...]
    slot_keys: tuple[str, ...]  # parallel to ``jobs``
    camera: str
    width: int
    height: int
    menagerie_root: str | None
    parent_pid: int


def render_slot_shard(payload: SlotShard, send: Callable[[object], None]) -> None:
    """Worker target (spawned process, main thread): render the shard's slots one by one.

    Messages: ``("start", episode_id)``, ``("ok", episode_id)``, ``("error", episode_id, text)``.
    """
    paths = LakePaths(root=payload.lake_root)
    root = None if payload.menagerie_root is None else Path(payload.menagerie_root)
    for job, slot_key in zip(payload.jobs, payload.slot_keys, strict=True):
        if os.getppid() != payload.parent_pid:  # the parent died: stop instead of orphan-rendering
            return
        send(("start", job.episode_id))
        try:
            render_slot(
                job,
                payload.config,
                paths,
                camera=payload.camera,
                width=payload.width,
                height=payload.height,
                slot_key=slot_key,
                menagerie_root=root,
            )
        except Exception as exc:
            send(("error", job.episode_id, f"{type(exc).__name__}: {exc}"))
        else:
            send(("ok", job.episode_id))
