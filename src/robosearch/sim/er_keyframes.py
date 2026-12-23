"""Public entry of the selective keyframe renderer (Phase 7; code in ``_pass2.keyframes``).

Re-exports the API of :mod:`robosearch.sim._pass2.keyframes` (its module docstring documents the
flow, the invariants and the on-disk format ``er-keyframes-v1``) so that callers in higher layers
import a public module::

    from robosearch.sim.er_keyframes import render_keyframes, read_keyframes

Importing this module never imports ``mujoco`` or opens a GL context: rendering happens only in a
spawned worker process (invariant 10), and camera geometry without a renderer lives in
:mod:`robosearch.sim.camera`.
"""

from __future__ import annotations

from robosearch.sim._pass2.keyframes import (
    DEFAULT_CAMERA,
    DEPTH_STORE,
    ER_FRAMES_DIR,
    FORMAT,
    META_FILE,
    SEG_STORE,
    TIMESTAMPS_FILE,
    KeyframeBatch,
    KeyframeError,
    KeyframeRequest,
    KeyframeResult,
    KeyframeSet,
    decode_png_rgb8,
    encode_png_rgb8,
    er_frames_uri,
    read_keyframes,
    render_keyframe_set,
    render_keyframes,
    render_keyframes_batch,
    render_t0,
    resolve_steps,
)

__all__ = [
    "DEFAULT_CAMERA",
    "DEPTH_STORE",
    "ER_FRAMES_DIR",
    "FORMAT",
    "META_FILE",
    "SEG_STORE",
    "TIMESTAMPS_FILE",
    "KeyframeBatch",
    "KeyframeError",
    "KeyframeRequest",
    "KeyframeResult",
    "KeyframeSet",
    "decode_png_rgb8",
    "encode_png_rgb8",
    "er_frames_uri",
    "read_keyframes",
    "render_keyframe_set",
    "render_keyframes",
    "render_keyframes_batch",
    "render_t0",
    "resolve_steps",
]
