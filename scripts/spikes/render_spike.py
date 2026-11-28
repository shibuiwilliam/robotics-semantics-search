#!/usr/bin/env python3
"""P1-S1 spike: offscreen ``mujoco.Renderer`` on macOS in parallel worker processes.

Self-contained (inline MJCF), reproducible. Every mode that renders must be run under the
machine-wide heavy lock::

    uv run --no-sync python scripts/heavy_lock.py -- \\
        uv run --no-sync python scripts/spikes/render_spike.py sweep --workers 1 2 4 8 16

Modes (sub-commands)
    single   one renderer in the main process: RGB / depth / segmentation fps
    workers  N concurrently spawned worker processes (barrier-synchronised start)
    sweep    ``workers`` for several N, one JSON line each
    procs    multiprocessing.Process per shard of K episodes (recycled workers; recommended)
    pool     ProcessPoolExecutor(spawn), one episode per task: new MjModel + Renderer in a
             ``with`` per episode; reports eps/s and RSS growth (``--max-tasks`` HANGS, see ADR)
    fork     failure mode: fork after GL init (hard timeout, isolated child)
    thread   failure mode: render from a non-main thread (hard timeout, isolated child)
    nogui    failure mode: run ``single`` with a stripped environment (``env -i``)

``--gl glfw`` (default, the project's backend) or ``--gl cgl`` (MuJoCo's windowless Apple CGL
backend, available in this MuJoCo build on macOS; NOT wired into ``configure_mujoco_gl``).
All results are printed as JSON lines on stdout. MuJoCo is imported lazily so ``--help`` is cheap
and never touches OpenGL.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import multiprocessing as mp
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from types import ModuleType
from typing import Any

MJCF = """
<mujoco model="render_spike">
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".3 .4 .5"
             width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="4 4" reflectance=".1"/>
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1" diffuse=".8 .8 .8" castshadow="true"/>
    <light pos="1 -1 1.5" dir="-1 1 -1" diffuse=".4 .4 .4"/>
    <geom name="floor" type="plane" size="2 2 .1" material="grid"/>
    <body name="table" pos="0 0 0.3">
      <geom name="table_top" type="box" size=".4 .3 .02" rgba=".6 .4 .2 1"/>
      <geom name="leg1" type="cylinder" pos=".35 .25 -.15" size=".02 .15"/>
      <geom name="leg2" type="cylinder" pos="-.35 .25 -.15" size=".02 .15"/>
      <geom name="leg3" type="cylinder" pos=".35 -.25 -.15" size=".02 .15"/>
      <geom name="leg4" type="cylinder" pos="-.35 -.25 -.15" size=".02 .15"/>
    </body>
    <body name="cube" pos="0 0 .5">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size=".03 .03 .03" mass=".1" rgba=".9 .1 .1 1"/>
    </body>
    <body name="ball" pos=".15 0 .5">
      <freejoint name="ball_free"/>
      <geom name="ball_geom" type="sphere" size=".03" mass=".05" rgba=".1 .9 .1 1"/>
    </body>
    <camera name="cam" pos=".8 -.8 .9" xyaxes=".707 .707 0 -.35 .35 .87"/>
  </worldbody>
</mujoco>
"""

KINDS = ("rgb", "depth", "seg", "all3")
MB = 1024 * 1024


def load_mujoco(gl: str) -> ModuleType:
    """Import mujoco with the requested backend (glfw goes through the project entry point)."""
    if gl == "glfw":
        from robosearch.sim import import_mujoco

        return import_mujoco()
    os.environ["MUJOCO_GL"] = gl  # spike-only: cgl is rejected by configure_mujoco_gl on darwin
    return importlib.import_module("mujoco")


def rss_mb() -> float:
    """Peak resident set size of this process in MiB (``ru_maxrss`` is bytes on darwin)."""
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return peak / MB if sys.platform == "darwin" else peak / 1024.0


def render_loop(mj: Any, model: Any, data: Any, renderer: Any, kind: str, frames: int) -> float:
    """Render ``frames`` frames of ``kind``; returns elapsed seconds.

    Pass 2 order per frame: set state -> ``mj_forward`` -> ``update_scene`` -> render(s).
    """
    start = time.perf_counter()
    for i in range(frames):
        data.qpos[:3] = (0.02 * (i % 20) - 0.2, 0.0, 0.5)
        data.time = i / 30.0
        mj.mj_forward(model, data)
        renderer.update_scene(data, camera="cam")
        if kind in ("rgb", "all3"):
            renderer.disable_depth_rendering()
            renderer.disable_segmentation_rendering()
            renderer.render()
        if kind in ("depth", "all3"):
            renderer.disable_segmentation_rendering()
            renderer.enable_depth_rendering()
            renderer.render()
        if kind in ("seg", "all3"):
            renderer.enable_segmentation_rendering()
            renderer.render()
    renderer.disable_depth_rendering()
    renderer.disable_segmentation_rendering()
    return time.perf_counter() - start


def run_kinds(
    mj: Any, model: Any, data: Any, renderer: Any, frames: int, kinds: Sequence[str]
) -> dict[str, float]:
    """fps per kind (a short warm-up render is executed first and discarded)."""
    render_loop(mj, model, data, renderer, "all3", 3)
    out: dict[str, float] = {}
    for kind in kinds:
        n = max(1, frames // 3) if kind == "all3" else frames
        elapsed = render_loop(mj, model, data, renderer, kind, n)
        out[kind + "_fps"] = round(n / elapsed, 1)
    return out


def cmd_single(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    mj = load_mujoco(args.gl)
    t_import = time.perf_counter() - t0
    model = mj.MjModel.from_xml_string(MJCF)
    data = mj.MjData(model)
    result: dict[str, Any] = {"mode": "single", "gl": args.gl, "pid": os.getpid()}
    for w, h in args.sizes:
        t1 = time.perf_counter()
        with mj.Renderer(model, height=h, width=w) as renderer:
            t_ctx = time.perf_counter() - t1
            fps = run_kinds(mj, model, data, renderer, args.frames, KINDS)
        result[f"{w}x{h}"] = {"renderer_create_sec": round(t_ctx, 3), **fps}
    result["import_sec"] = round(t_import, 3)
    result["rss_mb"] = round(rss_mb(), 1)
    return result


# ------------------------------------------------------------------ worker pool experiment


def _worker(
    idx: int,
    gl: str,
    size: tuple[int, int],
    frames: int,
    spawn_wall: float,
    barrier: Any,
    queue: Any,
) -> None:
    """Spawned worker: renderer is created and used on this process's main thread."""
    try:
        t0 = time.perf_counter()
        mj = load_mujoco(gl)
        t_import = time.perf_counter() - t0
        model = mj.MjModel.from_xml_string(MJCF)
        data = mj.MjData(model)
        w, h = size
        with mj.Renderer(model, height=h, width=w) as renderer:
            t_ready_wall = time.time()
            render_loop(mj, model, data, renderer, "all3", 3)  # warm-up
            barrier.wait(timeout=120)
            t_start = time.time()
            elapsed = render_loop(mj, model, data, renderer, "all3", frames)
            t_end = time.time()
        queue.put(
            {
                "idx": idx,
                "pid": os.getpid(),
                "startup_sec": round(t_ready_wall - spawn_wall, 3),
                "import_sec": round(t_import, 3),
                "frames": frames,
                "fps_all3": round(frames / elapsed, 1),
                "t_start": t_start,
                "t_end": t_end,
                "rss_mb": round(rss_mb(), 1),
            }
        )
    except BaseException as exc:  # report, never hang the parent
        queue.put({"idx": idx, "pid": os.getpid(), "error": f"{type(exc).__name__}: {exc}"})
        with contextlib.suppress(Exception):
            barrier.abort()


def run_workers(
    gl: str, n: int, size: tuple[int, int], frames: int, timeout: float
) -> dict[str, Any]:
    """Run ``n`` spawned workers concurrently; hard timeout; children are always reaped."""
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(n)
    queue = ctx.Queue()
    spawn_wall = time.time()
    procs = [
        ctx.Process(target=_worker, args=(i, gl, size, frames, spawn_wall, barrier, queue))
        for i in range(n)
    ]
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for p in procs:
        p.start()
    deadline = time.monotonic() + timeout
    try:
        while len(results) < n and time.monotonic() < deadline:
            try:
                results.append(queue.get(timeout=1.0))
            except Exception:
                if not any(p.is_alive() for p in procs):
                    break
    finally:
        for p in procs:
            p.join(timeout=5)
        hung = [p.pid for p in procs if p.is_alive()]
        for p in procs:
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
    wall = time.perf_counter() - t0
    ok = [r for r in results if "error" not in r]
    out: dict[str, Any] = {
        "mode": "workers",
        "gl": gl,
        "workers": n,
        "size": f"{size[0]}x{size[1]}",
        "frames_per_worker_all3": frames,
        "ok": len(ok),
        "errors": [r["error"] for r in results if "error" in r],
        "missing": n - len(results),
        "hung_killed_pids": hung,
        "exitcodes": [p.exitcode for p in procs],
        "wall_sec": round(wall, 2),
    }
    if ok:
        span = max(r["t_end"] for r in ok) - min(r["t_start"] for r in ok)
        out.update(
            per_worker_fps_all3=round(sum(r["fps_all3"] for r in ok) / len(ok), 1),
            aggregate_fps_all3=round(sum(r["frames"] for r in ok) / span, 1),
            startup_sec_mean=round(sum(r["startup_sec"] for r in ok) / len(ok), 2),
            startup_sec_max=max(r["startup_sec"] for r in ok),
            rss_mb_mean=round(sum(r["rss_mb"] for r in ok) / len(ok), 1),
            rss_mb_max=max(r["rss_mb"] for r in ok),
        )
    return out


def cmd_workers(args: argparse.Namespace) -> dict[str, Any]:
    return run_workers(args.gl, args.n, args.sizes[0], args.frames, args.timeout)


# ---------------------------------------------------------------------- failure modes


def _spawn_isolated(
    argv: list[str], timeout: float, env: dict[str, str] | None = None
) -> dict[str, Any]:
    """Run this script as a child in its own session; kill the whole group on timeout."""
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        env=env,
    )
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
    code = proc.returncode
    return {
        "exit_code": code,
        "signal": -code if code < 0 else None,
        "timed_out": timed_out,
        "tail": out.strip().splitlines()[-8:],
    }


def _child_fork(gl: str, keep_renderer: bool) -> None:
    """Initialise GL in this (parent) process, fork, and try to render in the forked child."""
    mj = load_mujoco(gl)
    model = mj.MjModel.from_xml_string(MJCF)
    data = mj.MjData(model)
    renderer = mj.Renderer(model, height=240, width=320)
    render_loop(mj, model, data, renderer, "rgb", 2)
    if not keep_renderer:
        renderer.close()
    pid = os.fork()
    if pid == 0:
        signal.alarm(20)
        try:
            r = renderer if keep_renderer else mj.Renderer(model, height=240, width=320)
            render_loop(mj, model, data, r, "all3", 3)
            print("FORK_CHILD_RENDER_OK", flush=True)
            os._exit(0)
        except BaseException as exc:
            print(f"FORK_CHILD_PYERR {type(exc).__name__}: {exc}", flush=True)
            os._exit(3)
    _, status = os.waitpid(pid, 0)
    print(f"FORK_PARENT child_wait_status={status}", flush=True)


def _child_thread(gl: str, in_thread_only: bool) -> None:
    """Render from a non-main thread (renderer created in the thread, or created in main)."""
    mj = load_mujoco(gl)
    model = mj.MjModel.from_xml_string(MJCF)
    data = mj.MjData(model)
    outcome: dict[str, str] = {}

    def body(renderer: Any = None) -> None:
        try:
            if renderer is None:
                with mj.Renderer(model, height=240, width=320) as r:
                    render_loop(mj, model, data, r, "all3", 3)
            else:
                render_loop(mj, model, data, renderer, "all3", 3)
            outcome["result"] = "ok"
        except BaseException as exc:
            outcome["result"] = f"{type(exc).__name__}: {exc}"

    if in_thread_only:
        t = threading.Thread(target=body)
    else:
        main_renderer = mj.Renderer(model, height=240, width=320)
        t = threading.Thread(target=body, args=(main_renderer,))
    t.start()
    t.join(timeout=20)
    print(f"THREAD_RESULT alive={t.is_alive()} {outcome}", flush=True)
    os._exit(0)


def cmd_fork(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "mode": "fork",
        "gl": args.gl,
        "renderer_kept_alive_in_parent_used_in_child": _spawn_isolated(
            ["_fork_child", "--gl", args.gl, "--keep"], args.timeout
        ),
        "renderer_closed_new_renderer_in_child": _spawn_isolated(
            ["_fork_child", "--gl", args.gl], args.timeout
        ),
    }


def cmd_thread(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "mode": "thread",
        "gl": args.gl,
        "renderer_created_and_used_in_thread": _spawn_isolated(
            ["_thread_child", "--gl", args.gl, "--in-thread"], args.timeout
        ),
        "renderer_created_in_main_used_in_thread": _spawn_isolated(
            ["_thread_child", "--gl", args.gl], args.timeout
        ),
    }


def cmd_nogui(args: argparse.Namespace) -> dict[str, Any]:
    """``single`` with an empty environment (no HOME/DISPLAY/etc.); the Mach bootstrap port to
    the WindowServer is NOT removed by ``env -i``, so this only tests environment sensitivity."""
    py = sys.executable
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": os.pathsep.join(sys.path)}
    cmd = ["env", "-i", *(f"{k}={v}" for k, v in env.items())]
    proc = subprocess.Popen(
        [*cmd, py, os.path.abspath(__file__), "single", "--gl", args.gl, "--frames", "20"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
    return {
        "mode": "nogui_env_i",
        "gl": args.gl,
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "tail": out.strip().splitlines()[-6:],
    }


def _pool_episode(args: tuple[str, tuple[int, int], int, int]) -> dict[str, Any]:
    """One shard (= one episode) in a pool worker: fresh model + renderer in a ``with`` block."""
    gl, (w, h), frames, ep = args
    t0 = time.perf_counter()
    mj = load_mujoco(gl)  # cheap after the first call (module cache)
    model = mj.MjModel.from_xml_string(MJCF)
    data = mj.MjData(model)
    with mj.Renderer(model, height=h, width=w) as renderer:
        t_create = time.perf_counter() - t0
        elapsed = render_loop(mj, model, data, renderer, "all3", frames)
    return {
        "ep": ep,
        "pid": os.getpid(),
        "main_thread": threading.current_thread() is threading.main_thread(),
        "create_sec": t_create,
        "fps": frames / elapsed,
        "rss_mb": rss_mb(),
    }


def cmd_pool(args: argparse.Namespace) -> dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor

    ctx = mp.get_context("spawn")
    jobs = [(args.gl, args.sizes[0], args.frames, i) for i in range(args.episodes)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=args.n, mp_context=ctx, max_tasks_per_child=args.max_tasks or None
    ) as pool:
        res = list(pool.map(_pool_episode, jobs, timeout=args.timeout))
    wall = time.perf_counter() - t0
    by_pid: dict[int, list[dict[str, Any]]] = {}
    for r in res:
        by_pid.setdefault(int(r["pid"]), []).append(r)
    growth = [max(x["rss_mb"] for x in v) - v[0]["rss_mb"] for v in by_pid.values()]
    return {
        "mode": "pool",
        "gl": args.gl,
        "workers": args.n,
        "episodes": args.episodes,
        "frames_per_episode_all3": args.frames,
        "max_tasks_per_child": args.max_tasks,
        "distinct_worker_pids": len(by_pid),
        "wall_sec": round(wall, 2),
        "episodes_per_sec": round(args.episodes / wall, 2),
        "aggregate_fps_all3": round(args.episodes * args.frames / wall, 1),
        "all_on_main_thread": all(r["main_thread"] for r in res),
        "renderer_create_sec_mean": round(sum(r["create_sec"] for r in res) / len(res), 4),
        "rss_mb_final_max": round(max(r["rss_mb"] for r in res), 1),
        "rss_growth_mb_max_per_worker": round(max(growth), 1),
    }


def _shard_proc(jobs: list[tuple[str, tuple[int, int], int, int]], queue: Any) -> None:
    """Worker process body: render a shard of episodes sequentially, report, exit."""
    try:
        queue.put({"pid": os.getpid(), "results": [_pool_episode(j) for j in jobs]})
    except BaseException as exc:
        queue.put({"pid": os.getpid(), "error": f"{type(exc).__name__}: {exc}"})


def cmd_procs(args: argparse.Namespace) -> dict[str, Any]:
    """At most ``n`` concurrent spawned Processes, each owning a shard of ``--shard`` episodes."""
    ctx = mp.get_context("spawn")
    jobs = [(args.gl, args.sizes[0], args.frames, i) for i in range(args.episodes)]
    shards = [jobs[i : i + args.shard] for i in range(0, len(jobs), args.shard)]
    queue = ctx.Queue()
    running: list[Any] = []
    pending = list(shards)
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    t0 = time.perf_counter()
    deadline = time.monotonic() + args.timeout
    try:
        while (pending or running) and time.monotonic() < deadline:
            while pending and len(running) < args.n:
                p = ctx.Process(target=_shard_proc, args=(pending.pop(0), queue))
                p.start()
                running.append(p)
            try:
                msg = queue.get(timeout=0.5)
                if "error" in msg:
                    errors.append(msg["error"])
                else:
                    results.extend(msg["results"])
            except Exception:
                pass
            for p in [q for q in running if not q.is_alive()]:
                p.join()
                running.remove(p)
    finally:
        for p in running:
            p.kill()
            p.join(timeout=5)
    wall = time.perf_counter() - t0
    return {
        "mode": "procs",
        "gl": args.gl,
        "workers": args.n,
        "shard_episodes": args.shard,
        "episodes_done": len(results),
        "errors": errors,
        "timed_out": bool(pending or running),
        "wall_sec": round(wall, 2),
        "episodes_per_sec": round(len(results) / wall, 2),
        "aggregate_fps_all3": round(len(results) * args.frames / wall, 1),
        "rss_mb_final_max": round(max((r["rss_mb"] for r in results), default=0.0), 1),
    }


def cmd_sweep(args: argparse.Namespace) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for n in args.workers:
        row = run_workers(args.gl, n, args.sizes[0], args.frames, args.timeout)
        print(json.dumps(row), flush=True)
        rows.append(row)
        time.sleep(1.0)
    return {"mode": "sweep", "gl": args.gl, "rows": len(rows)}


# ------------------------------------------------------------------------------- CLI


def parse_size(text: str) -> tuple[int, int]:
    w, _, h = text.lower().partition("x")
    return int(w), int(h)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--gl", choices=("glfw", "cgl"), default="glfw")
        sp.add_argument("--frames", type=int, default=300, help="frames per kind / per worker")
        sp.add_argument(
            "--size", dest="sizes", type=parse_size, nargs="+", default=[(320, 240)], metavar="WxH"
        )
        sp.add_argument("--timeout", type=float, default=240.0, help="hard timeout (sec)")

    common(sub.add_parser("single", help="main-process renderer fps"))
    sp = sub.add_parser("workers", help="N concurrent spawned workers")
    common(sp)
    sp.add_argument("-n", type=int, default=4)
    sp = sub.add_parser("pool", help="ProcessPoolExecutor(spawn), one episode per task")
    common(sp)
    sp.add_argument("-n", type=int, default=4)
    sp.add_argument("--episodes", type=int, default=64)
    sp.add_argument(
        "--max-tasks", type=int, default=0, help="recycle workers after K episodes (0 = never)"
    )
    sp.set_defaults(frames=60)
    sp = sub.add_parser("procs", help="Process per shard of K episodes (recycled workers)")
    common(sp)
    sp.add_argument("-n", type=int, default=4)
    sp.add_argument("--episodes", type=int, default=64)
    sp.add_argument("--shard", type=int, default=25, help="episodes per worker process")
    sp.set_defaults(frames=60)
    sp = sub.add_parser("sweep", help="workers for several N")
    common(sp)
    sp.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    for name in ("fork", "thread", "nogui"):
        sp = sub.add_parser(name, help=f"failure mode: {name}")
        common(sp)
        sp.set_defaults(timeout=45.0)
    sp = sub.add_parser("_fork_child")
    sp.add_argument("--gl", default="glfw")
    sp.add_argument("--keep", action="store_true")
    sp = sub.add_parser("_thread_child")
    sp.add_argument("--gl", default="glfw")
    sp.add_argument("--in-thread", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "_fork_child":
        _child_fork(args.gl, args.keep)
        return 0
    if args.cmd == "_thread_child":
        _child_thread(args.gl, args.in_thread)
        return 0
    handlers = {
        "single": cmd_single,
        "workers": cmd_workers,
        "sweep": cmd_sweep,
        "pool": cmd_pool,
        "procs": cmd_procs,
        "fork": cmd_fork,
        "thread": cmd_thread,
        "nogui": cmd_nogui,
    }
    print(json.dumps(handlers[args.cmd](args)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
