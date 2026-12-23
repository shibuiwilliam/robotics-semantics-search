"""Pass 0: the t = 0 frame of a corpus slot before it is simulated (ADR-0023 A-22; spec 4.8.12).

L2 (``sim``). E2 asks ER for a plan on the first frame of a scene; the plan decides whether the
slot is executed at all, so that frame must exist **before** Pass 1. For a slot of a corpus config
(:class:`~robosearch.sim.pass1_physics.Pass1Config`) Pass 0 builds the scene from the slot's
sampled parameters, sets the initial state, runs ``mj_forward`` and renders the t = 0 frame of
``third_person_cam`` at 320 x 240 into an ``er-keyframes-v1`` set (RGB PNG, uint16 mm depth, int32
segmentation, ``frame_timestamps_sec = [0.0]``) at ``episodes/<id>/er_frames/<camera>_<W>x<H>/``
(the derived entry ``er_frames``, never fingerprinted, A-9), and writes the scene facts the plan
stage needs next to it (:class:`~robosearch.sim._pass0.facts.SceneFacts`: camera pose and
intrinsics, the true target and entity positions, table height, place target, geom ids per entity).

Rendering happens only in spawned worker processes (``_pass2.shards``, ADR-0007: ``spawn``, a
deadline per shard, the parent kills and joins leftovers, one GL context on the worker's main
thread, ``Renderer`` in a ``with`` block): hold the heavy lock. A slot whose set and facts are
already published and fresh costs nothing (no process is started), so the stage is idempotent and
resumable per slot. Lazy by design: pass only the slot indices the plan stage reaches (it stops
as soon as enough plans are accepted); slots after that are never rendered.

After Pass 0 the episode directory holds only the derived entries ``er_frames`` (and later
``er``); Pass 1 treats such a directory as "not done" and publishes its own files next to them.

Importing this module never opens a GL context.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from robosearch.sim._pass0.facts import (
    FACTS_FILE,
    SET_SLOT_KEY_FIELD,
    SceneFacts,
    slot_key_sha256,
)
from robosearch.sim._pass0.render import (
    PreparedSlot,
    SlotShard,
    prepare_slot,
    render_slot,
    render_slot_shard,
)
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim._pass1.episode import EpisodeJob
from robosearch.sim._pass2.keyframes import (
    DEFAULT_CAMERA,
    META_FILE,
    KeyframeSet,
    er_frames_uri,
    read_keyframes,
)
from robosearch.sim._pass2.shards import ShardJob, ShardReport, run_shards
from robosearch.sim.pass1_physics import episode_jobs
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import join, read_bytes

__all__ = [
    "PASS0_HEIGHT",
    "PASS0_WIDTH",
    "Pass0Batch",
    "Pass0Result",
    "PreparedSlot",
    "SceneFacts",
    "pass0_done",
    "pass0_set_slot_key",
    "pass0_slots",
    "prepare_slot",
    "read_pass0_keyframes",
    "read_scene_facts",
    "render_slot",
    "run_pass0",
]

PASS0_WIDTH: Final[int] = 320
PASS0_HEIGHT: Final[int] = 240
"""The size at which the ``trajectory`` and pointing capabilities were calibrated (D-1 K0)."""


class Pass0Error(RuntimeError):
    """A Pass 0 request is invalid (unknown slot index)."""


@dataclass(frozen=True)
class Pass0Result:
    """One slot that now has its Pass 0 outputs."""

    episode_id: str
    slot_index: int
    keyframes_uri: str
    rendered: bool  # False: already published and fresh, nothing was spawned
    worker_pid: int | None


@dataclass(frozen=True)
class Pass0Batch:
    """Results (slot order) and per-slot failure reasons keyed by ``episode_id``."""

    results: tuple[Pass0Result, ...]
    failures: Mapping[str, str]
    reports: tuple[ShardReport, ...]


def pass0_slots(config: Pass1Config, indices: Sequence[int] | None = None) -> list[EpisodeJob]:
    """The jobs of the requested slot ``indices`` (default: every slot), in index order.

    Raises:
        Pass0Error: an index outside ``0 .. n_episodes - 1`` or a repeated index.
    """
    jobs = episode_jobs(config)
    if indices is None:
        return jobs
    wanted = [int(i) for i in indices]
    if len(set(wanted)) != len(wanted):
        raise Pass0Error("duplicate slot indices")
    bad = [i for i in wanted if not 0 <= i < len(jobs)]
    if bad:
        raise Pass0Error(f"slot index {bad[0]} is outside 0..{len(jobs) - 1}")
    return [jobs[i] for i in sorted(wanted)]


def read_scene_facts(lake_paths: LakePaths, episode_id: str) -> SceneFacts | None:
    """The Pass 0 scene facts of ``episode_id``; ``None`` if the slot has none.

    Raises:
        ValueError: the file exists but is torn or foreign.
    """
    try:
        data = read_bytes(join(lake_paths.er_frames_dir(episode_id), FACTS_FILE))
    except FileNotFoundError:
        return None
    return SceneFacts.from_bytes(data)


def _slot_key(config_identity: dict[str, Any], job: EpisodeJob) -> str:
    return slot_key_sha256(
        config_identity=config_identity,
        episode_id=job.episode_id,
        seed=job.seed,
        params=dict(job.params),
    )


def pass0_set_slot_key(keyframes_uri: str) -> str | None:
    """The slot key stored in the ``meta.json`` of the Pass 0 keyframe set at ``keyframes_uri``.

    ``None`` when the set is not a Pass 0 set (a ``render_t0`` set of Pass 2 carries no key).

    Raises:
        FileNotFoundError: no committed set at ``keyframes_uri``.
        ValueError: ``meta.json`` is torn or foreign.
    """
    meta: object = json.loads(read_bytes(join(keyframes_uri, META_FILE)))
    if not isinstance(meta, dict):
        raise ValueError("keyframe meta.json is not an object")
    value = cast("dict[str, object]", meta).get(SET_SLOT_KEY_FIELD)
    return value if isinstance(value, str) else None


def read_pass0_keyframes(
    lake_paths: LakePaths,
    job: EpisodeJob,
    *,
    slot_key: str,
    camera: str = DEFAULT_CAMERA,
    width: int = PASS0_WIDTH,
    height: int = PASS0_HEIGHT,
) -> KeyframeSet:
    """The Pass 0 keyframe set of ``job``, only if it was rendered for ``slot_key``.

    Raises:
        FileNotFoundError: no committed set.
        ValueError: the set carries no slot key or another one (stale: rendered for another
            configuration or scene), or is torn.
    """
    uri = er_frames_uri(lake_paths, job.episode_id, camera, width, height)
    found = pass0_set_slot_key(uri)
    if found != slot_key:
        raise ValueError(f"the Pass 0 keyframe set of {job.episode_id} is stale for this slot")
    return read_keyframes(uri)


def pass0_done(
    lake_paths: LakePaths,
    job: EpisodeJob,
    *,
    slot_key: str,
    camera: str = DEFAULT_CAMERA,
    width: int = PASS0_WIDTH,
    height: int = PASS0_HEIGHT,
) -> bool:
    """Whether ``job`` has a committed one-frame keyframe set at t = 0 and fresh scene facts.

    Fresh means: the set's ``meta.json`` slot key, the facts' slot key and ``slot_key`` (the
    current one) are all equal. The set is published before the facts, so a worker killed between
    the two leaves the old facts (or none) next to the new set and the slot is rendered again.
    """
    try:
        keyframes = read_pass0_keyframes(
            lake_paths, job, slot_key=slot_key, camera=camera, width=width, height=height
        )
        facts = read_scene_facts(lake_paths, job.episode_id)
    except (FileNotFoundError, ValueError, KeyError, OSError):
        return False
    return (
        facts is not None
        and facts.slot_key_sha256 == slot_key
        and keyframes.n_frames == 1
        and int(keyframes.step_index[0]) == 0
        and float(keyframes.frame_timestamps_sec[0]) == 0.0
        and (keyframes.episode_id, keyframes.camera, keyframes.width, keyframes.height)
        == (job.episode_id, camera, width, height)
    )


def run_pass0(
    config: Pass1Config,
    lake_paths: LakePaths,
    *,
    indices: Sequence[int] | None = None,
    camera: str = DEFAULT_CAMERA,
    width: int = PASS0_WIDTH,
    height: int = PASS0_HEIGHT,
    menagerie_root: Path | None = None,
    max_workers: int = 1,
    shard_slots: int = 40,
    deadline_base_sec: float = 120.0,
    per_slot_sec: float = 20.0,
    stall_sec: float | None = None,
) -> Pass0Batch:
    """Render the t = 0 frame and the scene facts of the requested slots (hold the heavy lock).

    Slots that are already done and fresh cost nothing. The rest run in shards of at most
    ``shard_slots`` slots in spawned render workers, at most ``max_workers`` at a time; a shard's
    deadline is ``deadline_base_sec + per_slot_sec * slots`` (the parent kills and joins it when
    exceeded). A failing slot is reported in ``failures`` and never blocks the others.

    Raises:
        Pass0Error: an unknown slot index.
        ValueError: invalid shard parameters.
    """
    if max_workers < 1 or shard_slots < 1:
        raise ValueError("max_workers and shard_slots must be >= 1")
    if deadline_base_sec <= 0.0 or per_slot_sec < 0.0 or not math.isfinite(per_slot_sec):
        raise ValueError("deadline_base_sec must be > 0 and per_slot_sec >= 0")
    jobs = pass0_slots(config, indices)
    identity = cast("dict[str, Any]", config.identity())
    keys = {job.episode_id: _slot_key(identity, job) for job in jobs}
    todo = [
        job
        for job in jobs
        if not pass0_done(
            lake_paths,
            job,
            slot_key=keys[job.episode_id],
            camera=camera,
            width=width,
            height=height,
        )
    ]
    shard_jobs: list[ShardJob] = []
    for start in range(0, len(todo), shard_slots):
        chunk = todo[start : start + shard_slots]
        payload = SlotShard(
            lake_root=str(lake_paths.root),
            config=config,
            jobs=tuple(chunk),
            slot_keys=tuple(keys[j.episode_id] for j in chunk),
            camera=camera,
            width=width,
            height=height,
            menagerie_root=None if menagerie_root is None else str(menagerie_root),
            parent_pid=os.getpid(),
        )
        shard_jobs.append(
            ShardJob(
                shard_id=f"pass0-{len(shard_jobs):04d}",
                payload=payload,
                deadline_sec=deadline_base_sec + per_slot_sec * len(chunk),
            )
        )

    done: set[str] = set()
    errors: dict[str, str] = {}

    def on_message(_shard_id: str, message: object) -> None:
        if not isinstance(message, tuple):
            return
        parts = cast("tuple[Any, ...]", message)
        if parts[0] == "ok":
            done.add(str(parts[1]))
        elif parts[0] == "error":
            errors[str(parts[1])] = str(parts[2])

    reports: list[ShardReport] = []
    if shard_jobs:
        reports = run_shards(
            shard_jobs,
            render_slot_shard,
            max_workers=max_workers,
            on_message=on_message,
            stall_sec=stall_sec,
        )
    by_shard = {r.shard_id: r for r in reports}
    pid_of: dict[str, int | None] = {}
    failures: dict[str, str] = {}
    for shard in shard_jobs:
        report = by_shard.get(shard.shard_id)
        for job in cast("SlotShard", shard.payload).jobs:
            pid_of[job.episode_id] = None if report is None else report.pid
            if job.episode_id in done:
                continue
            if job.episode_id in errors:
                failures[job.episode_id] = errors[job.episode_id]
            elif report is None:
                failures[job.episode_id] = "shard did not run"
            else:
                detail = report.error or "worker ended without a result"
                failures[job.episode_id] = f"{report.status.value}: {detail}"
    results: list[Pass0Result] = []
    for job in jobs:
        if job.episode_id in failures:
            continue
        results.append(
            Pass0Result(
                episode_id=job.episode_id,
                slot_index=job.index,
                keyframes_uri=er_frames_uri(lake_paths, job.episode_id, camera, width, height),
                rendered=job.episode_id in done,
                worker_pid=pid_of.get(job.episode_id),
            )
        )
    return Pass0Batch(results=tuple(results), failures=dict(failures), reports=tuple(reports))
