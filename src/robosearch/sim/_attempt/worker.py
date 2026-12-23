"""What the spawned attempt process does (imports ``mujoco``; runs on the child's main thread).

Order of effects, chosen so that a crash never leaves a state the client mistakes for a result:

1. roll out the whole scripted controller (:mod:`~robosearch.sim._attempt.rollout`);
2. write the sealed outcome (``storage.agent_store.write_sealed_outcome``): the ONLY place an
   outcome leaves this process, and a message to the parent never carries one;
3. ``attempt`` mode: render the four frames and publish them (the commit marker of the attempt, so
   the client treats the attempt as done only when the frames are committed).

``initial`` mode (the initial frame ``I0`` of a scene, A-21) does none of this: it builds the scene,
resets the engine to the home keyframe, renders the ``t = 0`` row once and publishes it under the
scene's own key; no rollout, no sealed outcome.

Messages to the parent: ``("start", key)``, ``("ok", key)``, ``("invalid", key, text)``. A crash is
reported by the shard runner (``ShardFailure``), not here.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from pydantic import JsonValue

from robosearch.schemas.episode import platform_token
from robosearch.sim import import_mujoco
from robosearch.sim._attempt.frames_io import StoredFrame, write_attempt_frames
from robosearch.sim._attempt.render import render_frames, render_initial_frame
from robosearch.sim._attempt.rollout import initial_scene, run_rollout
from robosearch.sim._attempt.spec import (
    AttemptInputError,
    AttemptPayload,
    AttemptScene,
    rgb_sha256,
)
from robosearch.sim.er_keyframes import encode_png_rgb8
from robosearch.storage.agent_store import write_sealed_outcome
from robosearch.storage.lake_paths import LakePaths

__all__ = ["run_worker"]

mj: Any = import_mujoco()


def _provenance(mjcf_sha256: str) -> dict[str, JsonValue]:
    return {
        "mujoco_version": str(mj.__version__),
        "platform": platform_token(),
        "gl_backend": os.environ.get("MUJOCO_GL", ""),
        "model_xml_sha256": mjcf_sha256,
    }


def _run_initial(payload: AttemptPayload, send: Callable[[object], None], lake: LakePaths) -> None:
    key = payload.attempt_key
    try:
        scene = AttemptScene.model_validate_json(payload.scene_json)
        initial = initial_scene(scene)
    except AttemptInputError as exc:
        send(("invalid", key, str(exc)))
        return
    rendered = render_initial_frame(
        initial.model,
        initial.state,
        camera=payload.camera,
        width=payload.width,
        height=payload.height,
    )
    frame = StoredFrame(encode_png_rgb8(rendered.image), rendered.t_sec, rgb_sha256(rendered.image))
    write_attempt_frames(
        lake,
        key,
        [frame],
        camera=payload.camera,
        width=payload.width,
        height=payload.height,
        provenance=_provenance(initial.mjcf_sha256),
        initial=True,
    )
    send(("ok", key))


def run_worker(payload: AttemptPayload, send: Callable[[object], None]) -> None:
    """Shard target: one attempt (``attempt`` mode) or one reference run (``reference`` mode)."""
    if os.getppid() != payload.parent_pid:  # the parent died: do not render for nobody
        return
    key = payload.attempt_key
    send(("start", key))
    lake = LakePaths(root=payload.lake_root)
    if payload.mode == "initial":
        _run_initial(payload, send, lake)
        return
    try:
        scene = AttemptScene.model_validate_json(payload.scene_json)
        rollout = run_rollout(scene, payload.knobs)
    except AttemptInputError as exc:
        send(("invalid", key, str(exc)))
        return
    write_sealed_outcome(lake, key, rollout.outcome)  # before the frames: frames are the marker
    if payload.mode == "attempt":
        rendered = render_frames(
            rollout.model,
            rollout.state,
            camera=payload.camera,
            width=payload.width,
            height=payload.height,
        )
        frames = [
            StoredFrame(encode_png_rgb8(f.image), f.t_sec, rgb_sha256(f.image)) for f in rendered
        ]
        write_attempt_frames(
            lake,
            key,
            frames,
            camera=payload.camera,
            width=payload.width,
            height=payload.height,
            provenance=_provenance(rollout.mjcf_sha256),
        )
    send(("ok", key))
